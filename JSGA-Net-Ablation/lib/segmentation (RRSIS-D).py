import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.hub
import os
import types
import sys  
try:
    from mmcv import ConfigDict
except ImportError:
    from mmengine import ConfigDict
import math
import torchvision.ops as ops

from dcnv4_path import segmentation_path

dcnv4_seg_path = str(segmentation_path())
if dcnv4_seg_path not in sys.path:
    sys.path.append(dcnv4_seg_path)

from mmseg.models.builder import build_backbone, build_head
import mmseg_custom.models.backbones.flash_intern_image
import mmseg_custom.models.decode_heads.mask2former_head


def coord_to_sine_embed(coord, dim=256, device='cpu'):
    dim_t = torch.arange(dim // 2, dtype=torch.float32, device=device)
    dim_t = 10000 ** (2 * (dim_t // 2) / (dim // 2))
    
    pos_h = (coord[:, 0:1] * 2 * math.pi) / dim_t
    pos_w = (coord[:, 1:2] * 2 * math.pi) / dim_t
    
    pos_h = torch.stack((pos_h[:, 0::2].sin(), pos_h[:, 1::2].cos()), dim=2).flatten(1)
    pos_w = torch.stack((pos_w[:, 0::2].sin(), pos_w[:, 1::2].cos()), dim=2).flatten(1)
    
    return torch.cat((pos_h, pos_w), dim=1)

class CachedSinePositionalEncoding(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.dim = dim
        self.cache = {}

    def forward(self, h, w, device):
        key = f"{h}_{w}"
        if key not in self.cache or self.cache[key].device != device:
            mask = torch.zeros((1, h, w), device=device, dtype=torch.bool)
            not_mask = ~mask
            y_embed = not_mask.cumsum(1, dtype=torch.float32)
            x_embed = not_mask.cumsum(2, dtype=torch.float32)

            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * 2 * math.pi
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * 2 * math.pi

            dim_t = torch.arange(self.dim // 2, dtype=torch.float32, device=device)
            dim_t = 10000 ** (2 * (dim_t // 2) / (self.dim // 2))

            pos_x = x_embed[:, :, :, None] / dim_t
            pos_y = y_embed[:, :, :, None] / dim_t
            
            pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
            pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
            pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
            self.cache[key] = pos
            
        return self.cache[key]


class SemanticGuidedDeformFusion(nn.Module):
    def __init__(self, channels, mid_channels=64):
        super().__init__()
        self.squeeze = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.GroupNorm(mid_channels // 4 if mid_channels % 32 != 0 else 32, mid_channels),
            nn.ReLU(inplace=True)
        )

        self.text_to_offset_mod = nn.Conv2d(channels, mid_channels, kernel_size=1)

        self.offset_mask_net = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=5, padding=2, groups=mid_channels, bias=False),
            nn.GELU(),
            nn.Conv2d(mid_channels, 27, kernel_size=1) 
        )

        self.value_weight = nn.Parameter(torch.empty(mid_channels, mid_channels, 3, 3))
        nn.init.kaiming_uniform_(self.value_weight, a=math.sqrt(5))

        self.expand = nn.Sequential(
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(channels // 4 if channels % 32 != 0 else 32, channels)
        )

        nn.init.constant_(self.offset_mask_net[-1].weight, 0.)
        nn.init.constant_(self.offset_mask_net[-1].bias, 0.)
        nn.init.zeros_(self.expand[-1].weight)
        nn.init.zeros_(self.expand[-1].bias)

    def forward(self, v_query_raw, lang_context, spatial_scale):
        v_mid = self.squeeze(v_query_raw)
        v_mid_gated = v_mid * spatial_scale 
        
        text_mod = self.text_to_offset_mod(lang_context)
        fused_for_offset = v_mid_gated + text_mod
        
        offset_mask_preds = self.offset_mask_net(fused_for_offset)
        offsets = offset_mask_preds[:, :18, :, :]
        masks = torch.sigmoid(offset_mask_preds[:, 18:, :, :]) 
        
        dcn_out = ops.deform_conv2d(
            input=v_mid, offset=offsets, weight=self.value_weight, bias=None,
            stride=(1, 1), padding=(1, 1), dilation=(1, 1), mask=masks
        )
        
        out = self.expand(dcn_out)
        return out


class EfficientSyncWindowCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=0.0
        )
        self.fusion_modulator = nn.Conv2d(dim, dim * 2, kernel_size=1)
        nn.init.zeros_(self.fusion_modulator.weight)
        nn.init.zeros_(self.fusion_modulator.bias)

    def forward(self, shallow_feat, deep_feat_k, deep_feat_v):
        B, C, H_s, W_s = shallow_feat.shape
        _, _, H_d, W_d = deep_feat_k.shape 
        
        stride_s = H_s // H_d  
        win_d = 3  
        pad_d = 1  
        
        Q = shallow_feat.view(B, C, H_d, stride_s, W_d, stride_s)
        Q = Q.permute(0, 2, 4, 3, 5, 1).reshape(-1, stride_s * stride_s, C)
        
        K_unfold = F.unfold(deep_feat_k, kernel_size=win_d, stride=1, padding=pad_d)
        V_unfold = F.unfold(deep_feat_v, kernel_size=win_d, stride=1, padding=pad_d)
        
        num_windows = K_unfold.shape[-1]
        
        K = K_unfold.view(B, C, win_d * win_d, num_windows).permute(0, 3, 2, 1).reshape(-1, win_d * win_d, C)
        V = V_unfold.view(B, C, win_d * win_d, num_windows).permute(0, 3, 2, 1).reshape(-1, win_d * win_d, C)
        
        attn_out, _ = self.cross_attn(query=Q, key=K, value=V)
        
        attn_out = attn_out.view(B, H_d, W_d, stride_s, stride_s, C).permute(0, 5, 1, 3, 2, 4).contiguous()
        fused_feat = attn_out.view(B, C, H_s, W_s)
        
        mod_params = self.fusion_modulator(fused_feat)
        scale, shift = mod_params.chunk(2, dim=1)
        return shallow_feat * (1.0 + torch.tanh(scale)) + shift

class PeakNormSpatialSemanticFiLM(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.dim = dim
        
        self.pos_proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GroupNorm(32, dim),
            nn.ReLU(inplace=True)
        )
        
        self.fusion_mix = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=1, bias=False),
            nn.GroupNorm(32, dim),
            nn.GELU()
        )
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        
        self.modern_spatial_gate = nn.Sequential(
            nn.Conv2d(dim, dim // 4, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim // 4, 1, kernel_size=7, padding=3) 
        )
        self.pos_bias = nn.Conv2d(dim, 1, kernel_size=1, bias=True)
        
        self.proj_v = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.channel_scale_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, dim, kernel_size=1), nn.Sigmoid()
        )
        self.shift_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.proj_out = nn.Sequential(
            nn.GroupNorm(32, dim), nn.ReLU(inplace=True), nn.Conv2d(dim, dim, kernel_size=1)
        )
        
        nn.init.zeros_(self.pos_bias.weight)
        nn.init.zeros_(self.pos_bias.bias)
        nn.init.zeros_(self.shift_proj.weight)
        nn.init.zeros_(self.proj_out[-1].weight)
        nn.init.zeros_(self.proj_out[-1].bias)

    def forward(self, v_feat, lang_context, cached_pos_embed, t_feat, word_mask=None):
        B, C, H, W = v_feat.shape
        if word_mask is not None:
            mask = word_mask.squeeze(-1).unsqueeze(-1)  
            t_pooled = (t_feat * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-3)
        else:
            t_pooled = t_feat.mean(dim=1)  
        t_pooled = t_pooled.unsqueeze(-1).unsqueeze(-1).expand(B, C, H, W)  
    
        pos_embed = self.pos_proj(cached_pos_embed.expand(B, -1, -1, -1))
        concat = torch.cat([lang_context, t_pooled, pos_embed], dim=1)  
        fused = self.fusion_mix(concat)  
        detail = F.gelu(self.dwconv(fused))
        spatial_logits = self.modern_spatial_gate(detail) + self.pos_bias(pos_embed)
        
        logits_scaled = spatial_logits.view(B, 1, H, W)
        logits_safe = torch.clamp(logits_scaled, min=-30.0, max=30.0) 
        spatial_scale = torch.sigmoid(logits_safe)
        
        v_proj = self.proj_v(v_feat)
        channel_scale = self.channel_scale_proj(lang_context)
        scale = spatial_scale * channel_scale
        shift = self.shift_proj(lang_context)
        interaction = (v_proj * scale) + shift
        joint_feat = v_feat + self.proj_out(interaction)
        return joint_feat, spatial_scale

class RelationalCrossAttention(nn.Module):
    def __init__(self, dim=256, num_heads=4):
        super().__init__()
        self.pos_proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GroupNorm(32, dim),
            nn.ReLU(inplace=True)
        )
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=0.0
        )
        self.norm = nn.LayerNorm(dim)
        self.fusion = PeakNormSpatialSemanticFiLM(dim=dim)

    def forward(self, v_feat, t_feat, word_mask=None, cached_pos_embed=None):
        B, C, H, W = v_feat.shape
        pos_embed = cached_pos_embed.expand(B, -1, -1, -1)
        pos_embed = self.pos_proj(pos_embed)
        v_feat_with_pos = v_feat + pos_embed
        Q = self.q_proj(v_feat_with_pos).view(B, C, -1).permute(0, 2, 1)
        key_padding_mask = (word_mask.squeeze(-1) == 0) if word_mask is not None else None
        lang_context_flat, _ = self.cross_attn(
            query=Q, key=t_feat, value=t_feat, key_padding_mask=key_padding_mask
        )
        lang_context_flat = self.norm(lang_context_flat)
        lang_context = lang_context_flat.permute(0, 2, 1).view(B, C, H, W)
        joint_feat, spatial_scale = self.fusion(v_feat, lang_context, cached_pos_embed, t_feat, word_mask)
        return joint_feat, lang_context, spatial_scale

class StackedRelationalCrossAttention(nn.Module):
    def __init__(self, dim=256, depth=1):
        super().__init__()
        self.depth = int(depth) 
        self.layers = nn.ModuleList([RelationalCrossAttention(dim=dim) for _ in range(self.depth)])
        self.spatial_mixers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim), 
                nn.GroupNorm(32, dim),
                nn.GELU(),
                nn.Conv2d(dim, dim, kernel_size=1)
            ) for _ in range(self.depth - 1)
        ])
        
    def forward(self, v_feat, t_feat, word_mask=None, cached_pos_embed=None):
        out_feat = v_feat
        last_lang_context = None
        last_spatial_scale = None
        for i, layer in enumerate(self.layers):
            joint_feat, lang_context, spatial_scale = layer(out_feat, t_feat, word_mask, cached_pos_embed)
            out_feat = joint_feat if i == 0 else out_feat + joint_feat
            if i < self.depth - 1:
                out_feat = out_feat + self.spatial_mixers[i](out_feat)
            last_lang_context = lang_context 
            last_spatial_scale = spatial_scale
        return out_feat, last_lang_context, last_spatial_scale


class EdgeGuidedPixelShuffleOmega(nn.Module):
    def __init__(self, c1_channels=112, text_dim=256, up_scale=4):
        super().__init__()
        self.up_scale = up_scale
        self.use_coarse_residual = True
        self.use_text_gate = True
        self.use_mask_gate = True
        self.c1_compress = nn.Sequential(
            nn.Conv2d(c1_channels, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32)
        )
        self.text_gate = nn.Sequential(nn.Linear(text_dim, 32), nn.Sigmoid())
        self.fusion = nn.Sequential(
            nn.Conv2d(33, 64, 3, padding=1, bias=False),
            nn.GroupNorm(16, 64), nn.ReLU(inplace=True),
            nn.Conv2d(64, up_scale ** 2, 3, padding=1)
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)
        self.pixel_shuffle = nn.PixelShuffle(up_scale)

    def forward(self, mask_pred, c1_feat, text_feat, target_size):
        c1 = self.c1_compress(c1_feat)
        if self.use_text_gate:
            gate = self.text_gate(text_feat).unsqueeze(-1).unsqueeze(-1)
            c1 = c1 * gate
        if self.use_mask_gate:
            c1 = c1 * torch.sigmoid(mask_pred)
        fused = torch.cat([mask_pred, c1], dim=1)
        delta_feat = self.fusion(fused)
        hr_mask_features = delta_feat
        if self.use_coarse_residual:
            base_feat = mask_pred.repeat(1, self.up_scale ** 2, 1, 1)
            hr_mask_features = base_feat + delta_feat
        hr_mask = self.pixel_shuffle(hr_mask_features)
        if hr_mask.shape[-2:] != target_size:
            hr_mask = F.interpolate(hr_mask, size=target_size, mode='bilinear', align_corners=True)
        return hr_mask

class CLADecoderEngine(nn.Module):
    def __init__(self, dim=256, c1_channels=112):
        super().__init__()
        self.edge_upsampler = EdgeGuidedPixelShuffleOmega(c1_channels=c1_channels, text_dim=dim, up_scale=4)


class LanguageGuidedModulator(nn.Module):
    def __init__(self, in_channels_list=[112, 224, 448, 896], text_dim=256, cross_attn_depth=1):
        super().__init__()
        self.use_pwam = False
        self.adapters = nn.ModuleList()
        for c in in_channels_list: 
            self.adapters.append(nn.Sequential(
                nn.Conv2d(c, text_dim, kernel_size=1, bias=False), nn.GroupNorm(32, text_dim), nn.ReLU(inplace=True)
            ))
        self.text_proj = nn.Sequential(nn.Linear(768, text_dim), nn.GELU(), nn.Linear(text_dim, text_dim))
        
        self.restore_convs = nn.ModuleList()
        for c in in_channels_list:
            conv = nn.Conv2d(text_dim, c, 1)
            nn.init.zeros_(conv.weight); nn.init.zeros_(conv.bias)
            self.restore_convs.append(conv)

        self.sync_win_attns = nn.ModuleList([
            EfficientSyncWindowCrossAttention(dim=text_dim, num_heads=4) for _ in range(3)
        ])
        self.cross_attns = nn.ModuleList([
            StackedRelationalCrossAttention(dim=text_dim, depth=cross_attn_depth) 
            for i in range(len(in_channels_list))
        ])
        self.deform_fusions = nn.ModuleList([
            SemanticGuidedDeformFusion(channels=text_dim), SemanticGuidedDeformFusion(channels=text_dim)
        ])

    def forward(self, features, text_features, word_mask, global_text, cached_pes):
        text_feats_256 = self.text_proj(text_features) 
        modulated_features = [None] * len(features) 
        spatial_maps = [None] * len(features)
        top_down_semantic = None
        top_down_visual = None
        for i in range(len(features) - 1, -1, -1):
            feat = features[i]
            v_query_raw = self.adapters[i](feat)
            if top_down_semantic is not None and top_down_visual is not None:
                v_query_raw = self.sync_win_attns[i](v_query_raw, top_down_visual, top_down_semantic)
            joint_feat, lang_context, spatial_scale = self.cross_attns[i](v_query_raw, text_feats_256, word_mask, cached_pes[i])
            if i <= 1:
                fusion = self.deform_fusions[i]
                if self.use_pwam:
                    residual = fusion(v_query_raw, text_feats_256, word_mask, spatial_scale)
                else:
                    residual = fusion(v_query_raw, lang_context, spatial_scale)
                main_feat = joint_feat + residual
            else:
                main_feat = joint_feat
            top_down_visual = v_query_raw 
            top_down_semantic = main_feat 
            spatial_maps[i] = spatial_scale 
            fused_feat = self.restore_convs[i](main_feat)
            modulated_features[i] = feat + fused_feat
        return modulated_features, spatial_maps, lang_context


def custom_mask2former_forward(self, feats, img_metas, q_feat_input, q_embed_input, 
                               text_features_mha=None, text_cross_attns=None, query_film_generators=None,
                               cla_engine=None, spatial_maps=None, spatial_prompt_projs=None, spatial_prompt_scales=None,
                               word_mask=None, query_key_padding_mask=None, syntax_mask=None): 
    batch_size = len(img_metas)
    mask_features, multi_scale_memorys = self.pixel_decoder(feats)
    decoder_inputs, decoder_positional_encodings = [], []
    for i in range(self.num_transformer_feat_level):
        decoder_input = self.decoder_input_projs[i](multi_scale_memorys[i])
        if spatial_maps is not None and spatial_prompt_projs is not None and spatial_prompt_scales is not None:
            map_idx = len(spatial_maps) - 1 - i 
            matched_spatial_map = spatial_maps[map_idx] 
            spatial_bias_raw = F.interpolate(matched_spatial_map, size=decoder_input.shape[-2:], mode='bilinear', align_corners=False)
            spatial_bias = spatial_prompt_projs[i](spatial_bias_raw) 
            decoder_input = decoder_input + spatial_bias
        decoder_input = decoder_input.flatten(2).permute(2, 0, 1)
        level_embed = self.level_embed.weight[i].view(1, 1, -1)
        decoder_input = decoder_input + level_embed
        mask = decoder_input.new_zeros((batch_size, ) + multi_scale_memorys[i].shape[-2:], dtype=torch.bool)
        decoder_positional_encoding = self.decoder_positional_encoding(mask)
        decoder_positional_encoding = decoder_positional_encoding.flatten(2).permute(2, 0, 1)
        decoder_inputs.append(decoder_input)
        decoder_positional_encodings.append(decoder_positional_encoding)

    query_feat = q_feat_input.permute(1, 0, 2)
    query_embed = q_embed_input.permute(1, 0, 2)
    cls_pred_list, mask_pred_list = [], []
    intermediate_queries = [] 
    cls_pred, mask_pred, attn_mask = self.forward_head(
        query_feat, mask_features, multi_scale_memorys[0].shape[-2:])
    cls_pred_list.append(cls_pred[:, 0:1])
    mask_pred_list.append(mask_pred[:, 0:1])
    intermediate_queries.append(query_feat.clone())

    for i in range(self.num_transformer_decoder_layers):
        level_idx = i % self.num_transformer_feat_level
        attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
        layer = self.transformer_decoder.layers[i]
        query_feat = layer(
            query=query_feat, 
            key=decoder_inputs[level_idx], 
            value=decoder_inputs[level_idx],
            query_pos=query_embed, 
            key_pos=decoder_positional_encodings[level_idx],
            attn_masks=[attn_mask, syntax_mask], 
            query_key_padding_mask=query_key_padding_mask, 
            key_padding_mask=None
        )
        intermediate_queries.append(query_feat.clone())
        cls_pred, mask_pred, attn_mask = self.forward_head(
            query_feat, mask_features, multi_scale_memorys[(i + 1) % self.num_transformer_feat_level].shape[-2:]
        )
        confidence = cls_pred[..., 0:1].sigmoid() 
        confidence_t = confidence.transpose(0, 1) 
        query_feat = query_feat * (1.0 + confidence_t)
        cls_pred_list.append(cls_pred[:, 0:1]) 
        mask_pred_list.append(mask_pred[:, 0:1]) 

    return cls_pred_list, mask_pred_list, intermediate_queries


class ReferMask2FormerInternImage(nn.Module):
    def __init__(self, args, text_dim=768, query_dim=256):
        super().__init__()
        self.args = args
        self.num_queries = 1 
        
        self.model_type = getattr(args, 'backbone', 'large')
        if self.model_type == 'large':
            print("🚀 Initializing LARGE-scale InternImage backbone...")
            backbone_params = dict(channels=160, depths=[5, 5, 22, 5], groups=[10, 20, 40, 80], drop_path_rate=0.5, offset_scale=2.0)
            in_channels_list = [160, 320, 640, 1280]
            hf_url = "pretrained/mask2former_flash_internimage_l_640_160k_ade20k_ss.pth"
        else:
            print("🚅 Initializing BASE-scale InternImage backbone...")
            backbone_params = dict(channels=112, depths=[4, 4, 21, 4], groups=[7, 14, 28, 56], drop_path_rate=0.4, offset_scale=0.5)
            in_channels_list = [112, 224, 448, 896]
            hf_url = "pretrained/mask2former_flash_internimage_b_640_160k_ade20k_ss.pth"

        backbone_cfg = dict(
            type='FlashInternImage', core_op='DCNv4', mlp_ratio=4., norm_layer='LN', layer_scale=1.0,
            post_norm=True, with_cp=True, dw_kernel_size=3, out_indices=(0, 1, 2, 3), init_cfg=None, **backbone_params)
        
        decode_head_cfg = ConfigDict(dict(
            type='Mask2FormerHead',
            in_channels=in_channels_list, in_index=[0, 1, 2, 3], feat_channels=256, out_channels=256,
            num_classes=2, num_queries=1, 
            pixel_decoder=dict(
                type='MSDeformAttnPixelDecoder', num_outs=3, norm_cfg=dict(type='GN', num_groups=32), act_cfg=dict(type='ReLU'),
                encoder=dict(
                    type='DetrTransformerEncoder', num_layers=6,
                    transformerlayers=dict(
                        type='BaseTransformerLayer',
                        attn_cfgs=dict(type='MultiScaleDeformableAttention', embed_dims=256, num_heads=8, num_levels=3, num_points=4, im2col_step=64, dropout=0.0, batch_first=False, norm_cfg=None, init_cfg=None),
                        ffn_cfgs=dict(type='FFN', embed_dims=256, feedforward_channels=2048, num_fcs=2, ffn_drop=0.0, 
                                      with_cp=True, act_cfg=dict(type='ReLU', inplace=True)),
                        operation_order=('self_attn', 'norm', 'ffn', 'norm')),
                    init_cfg=None),
                positional_encoding=dict(type='SinePositionalEncoding', num_feats=128, normalize=True), init_cfg=None),
            positional_encoding=dict(type='SinePositionalEncoding', num_feats=128, normalize=True),
            transformer_decoder=dict(
                type='DetrTransformerDecoder', return_intermediate=True, num_layers=9,
                transformerlayers=dict(
                    type='DetrTransformerDecoderLayer',
                    attn_cfgs=dict(type='MultiheadAttention', embed_dims=256, num_heads=8, attn_drop=0.0, proj_drop=0.0, dropout_layer=None, batch_first=False),
                    ffn_cfgs=dict(embed_dims=256, feedforward_channels=2048, num_fcs=2, act_cfg=dict(type='ReLU', inplace=True), ffn_drop=0.0, dropout_layer=None, 
                                  with_cp=True, add_identity=True),
                    feedforward_channels=2048, operation_order=('cross_attn', 'norm', 'self_attn', 'norm', 'ffn', 'norm')),
                init_cfg=None),
            loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=2.0, class_weight=[1.0, 1.0, 0.1]),
            loss_mask=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=5.0),
            loss_dice=dict(type='DiceLoss', loss_weight=5.0)
        ))

        self.backbone = build_backbone(backbone_cfg)
        self.decoder = build_head(decode_head_cfg)
        self.decoder.forward = types.MethodType(custom_mask2former_forward, self.decoder)

        self.text_to_query_feat = nn.Sequential(
            nn.Linear(text_dim, text_dim // 2), nn.GELU(), nn.Linear(text_dim // 2, query_dim)) 
        
        self.ln_feat = nn.LayerNorm(query_dim)
        self.query_embed_base = nn.Embedding(256, query_dim)
        self.pe_cache = CachedSinePositionalEncoding(dim=query_dim)
        
        self.language_modulator = LanguageGuidedModulator(
            in_channels_list=in_channels_list, text_dim=query_dim, cross_attn_depth=args.cross_attn_depth)
        self.cla_engine = CLADecoderEngine(dim=query_dim, c1_channels=in_channels_list[0])

        self.spatial_prompt_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv22d(1, 64, kernel_size=3, padding=1) if hasattr(nn, 'Conv22d') else nn.Conv2d(1, 64, 3, 1, 1),
                nn.GELU(), nn.Conv2d(64, query_dim, 3, 1, 1)
            ) for _ in range(3)])
        
        self.spatial_prompt_scales = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(3)])
        self.text_cross_attns = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=query_dim, num_heads=4, dropout=0.0, kdim=text_dim, vdim=text_dim) for _ in range(9)])
        
        self.query_film_generators = nn.ModuleList([
            nn.Sequential(nn.Linear(query_dim, query_dim), nn.GELU(), nn.Linear(query_dim, query_dim * 2)) for _ in range(9)])
        
        for generator in self.query_film_generators:
            nn.init.zeros_(generator[-1].weight)
            nn.init.zeros_(generator[-1].bias)

        self._load_pretrained_weights(hf_url)

    def _load_pretrained_weights(self, url_or_path):
        print(f"Loading pretrained weights from: {url_or_path} ...")
        try:
            if url_or_path.startswith('http'):
                checkpoint = torch.hub.load_state_dict_from_url(url_or_path, map_location='cpu', progress=True)
            else:
                checkpoint = torch.load(url_or_path, map_location='cpu')
        except Exception as e:
            print(f"Failed to load weights: {e}")
            return
            
        state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
        backbone_dict, decoder_dict = {}, {}
        for k, v in state_dict.items():
            if k.startswith('backbone.'): backbone_dict[k.replace('backbone.', '')] = v
            elif k.startswith('decode_head.'):
                if any(x in k for x in ['query_embed', 'query_feat', 'level_embed', 'class_embed', 'cls_embed']):
                    continue
                decoder_dict[k.replace('decode_head.', '')] = v

        if self.backbone: self.backbone.load_state_dict(backbone_dict, strict=False)
        if self.decoder: self.decoder.load_state_dict(decoder_dict, strict=False)

    def forward(self, image, text_features, l_mask=None, bert_attentions=None, **kwargs):
        text_features = text_features.permute(0, 2, 1) 
        B, L, C = text_features.shape
        _, _, H, W = image.shape
        target_size = (H, W)
        word_mask_for_modulator = None
        if l_mask is not None:
            l_mask_float = l_mask.float() 
            word_mask = l_mask_float.clone()
            word_mask[:, 0] = 0.0 
            last_token_indices = l_mask_float.sum(dim=1).long() - 1
            batch_indices = torch.arange(B, device=word_mask.device)
            word_mask[batch_indices, last_token_indices] = 0.0 
            word_mask_for_modulator = word_mask.unsqueeze(-1) if word_mask.dim() == 2 else word_mask 
            valid_word_lens = word_mask.sum(dim=1, keepdim=True).clamp(min=1e-3)
            mean_words = (text_features * word_mask.unsqueeze(-1)).sum(dim=1) / valid_word_lens
        else:
            word_mask_for_modulator = None
            word_mask = None 
            mean_words = text_features[:, 1:-1, :].mean(dim=1)
            
        chief_feat = text_features[:, 0:1, :] 
        scout_feats = text_features[:, 1:, :] 
        base_q_feat = self.ln_feat(self.text_to_query_feat(chief_feat)) 
        seq_q_feat = self.ln_feat(self.text_to_query_feat(scout_feats)) 
        q_feat_input = torch.cat([base_q_feat, seq_q_feat], dim=1) 
        
        query_padding_mask = None
        if l_mask is not None:
            query_padding_mask = (l_mask == 0) 
            
        syntax_mask = None
        if bert_attentions is not None:
            last_layer_attn = bert_attentions[-1].detach() 
            avg_attn = last_layer_attn.mean(dim=1) 
            gamma = 10.0 
            soft_syntax_bias = (1.0 - avg_attn) * (-gamma) 
            idx = torch.arange(L, device=soft_syntax_bias.device)
            soft_syntax_bias[:, idx, idx] = 0.0
            soft_syntax_bias[:, 0, :] = 0.0 
            soft_syntax_bias[:, :, 0] = 0.0 
            decoder_num_heads = 8 
            syntax_mask = soft_syntax_bias.repeat_interleave(decoder_num_heads, dim=0)
            syntax_mask = syntax_mask.to(dtype=q_feat_input.dtype)

        features = list(self.backbone(image))
        cached_pes = []
        for feat in features:
            _, _, h_f, w_f = feat.shape
            cached_pes.append(self.pe_cache(h_f, w_f, feat.device))
            
        features, spatial_maps, lang_context = self.language_modulator(features, text_features, word_mask_for_modulator, base_q_feat.squeeze(1), cached_pes)
        seq_indices = torch.arange(L, device=image.device)
        q_embed_input = self.query_embed_base(seq_indices).unsqueeze(0).expand(B, -1, -1)
        img_metas = [{'ori_shape': target_size, 'img_shape': target_size, 'pad_shape': target_size} for _ in range(B)]
        text_features_mha = text_features.permute(1, 0, 2)
        
        cls_pred_list, mask_pred_list, intermediate_queries = self.decoder(
            features, img_metas, q_feat_input, q_embed_input, 
            text_features_mha=text_features_mha,
            text_cross_attns=self.text_cross_attns,
            query_film_generators=self.query_film_generators,
            cla_engine=self.cla_engine, 
            spatial_maps=spatial_maps, 
            spatial_prompt_projs=self.spatial_prompt_projs, 
            spatial_prompt_scales=self.spatial_prompt_scales,
            word_mask=word_mask,
            query_key_padding_mask=query_padding_mask, 
            syntax_mask=syntax_mask
        )
        
        multi_masks_up = []
        c1_feat = features[0] 
        for mask_pred in mask_pred_list:
            coarse_mask = mask_pred[:, 0:1, :, :]
            up_mask = self.cla_engine.edge_upsampler(coarse_mask, c1_feat, base_q_feat.squeeze(1), target_size)
            multi_masks_up.append(up_mask)
            
        final_mask = multi_masks_up[-1] 
        multiplier = torch.tensor([-1.0, 1.0], device=final_mask.device).view(1, 2, 1, 1)
        output = final_mask * multiplier
        aux_dict = {
            'masks': multi_masks_up,
            'intermediate_queries': intermediate_queries, 
            'word_mask': word_mask, 
            'chief_text': base_q_feat.squeeze(1), 
            'scout_texts': seq_q_feat,
            'lang_context':lang_context,
            'spatial_maps': spatial_maps,
            'cls_preds': cls_pred_list,
        }
        return output, aux_dict

def build_jsga_net(pretrained='', args=None):
    return ReferMask2FormerInternImage(args)

__all__ = ['build_jsga_net']
