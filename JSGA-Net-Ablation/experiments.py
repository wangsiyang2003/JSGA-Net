from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


HEAD_EXPERIMENTS = ('full', 'bilinear', 'pixelshuffle', 'deconv', 'baseline')
EPSO_NO_RESIDUAL = 'epso_no_residual'
EPSO_GATE_ABLATIONS = {
    'epso_no_text_gate': 'use_text_gate',
    'epso_no_mask_gate': 'use_mask_gate',
}
SDCN_PWAM = 'sdcn_pwam'
SRCA_PWAM = 'srca_pwam'
JSAE_PWAM = 'jsae_pwam'
LOSS_ABLATIONS = {
    'loss_no_global': {'chief_weight': 0.0},
    'loss_no_local': {'match_weight': 0.0},
    'loss_no_cls': {'cls_weight': 0.0},
    'loss_lambda2_low': {'chief_weight': 1.0, 'match_weight': 1.0},
    'loss_lambda2_high': {'chief_weight': 4.0, 'match_weight': 4.0},
    'loss_lambda3_low': {'cls_weight': 1.0},
    'loss_lambda3_high': {'cls_weight': 4.0},
    'loss_tau_low': {'temperature': 0.05},
    'loss_tau_high': {'temperature': 0.10},
    'loss_mask_ratio_equal': {'bce_weight': 5.0, 'dice_weight': 5.0},
    'loss_pixel_weights_equal': {'foreground_weight': 1.0, 'background_weight': 1.0},
    'loss_no_mask_dice': {'dice_weight': 0.0},
    'loss_no_mask_bce': {'bce_weight': 0.0},
}


@dataclass(frozen=True)
class ModuleAblation:
    srca: bool = True
    sdcn: bool = True
    sdcn_text: bool = True
    epso: bool = True
    prior: bool = True
    esw_ca: bool = True


MODULE_ABLATIONS = {
    'module_var1': ModuleAblation(srca=False, sdcn=False, sdcn_text=False, prior=False),
    'module_var2': ModuleAblation(srca=False, sdcn_text=False, prior=False),
    'module_var3': ModuleAblation(sdcn=False, sdcn_text=False),
    'module_var4': ModuleAblation(prior=False),
    'module_var5': ModuleAblation(epso=False, prior=False),
    'module_var6': ModuleAblation(sdcn_text=False),
    'jsae_no_esw': ModuleAblation(esw_ca=False),
}
INTERNAL_ABLATIONS = (EPSO_NO_RESIDUAL, *EPSO_GATE_ABLATIONS, SDCN_PWAM, SRCA_PWAM, JSAE_PWAM,
                      *LOSS_ABLATIONS)
EXPERIMENTS = HEAD_EXPERIMENTS + tuple(MODULE_ABLATIONS) + INTERNAL_ABLATIONS


def prior_loss_weight(variant):
    ablation = MODULE_ABLATIONS.get(variant)
    prior_disabled = variant in ('baseline', JSAE_PWAM) or (ablation is not None and not ablation.prior)
    return 0.0 if prior_disabled else 2.0


class BilinearHead(nn.Module):
    def forward(self, mask_pred, c1_feat, text_feat, target_size):
        return F.interpolate(mask_pred, size=target_size, mode='bilinear', align_corners=True)


class VisualUpsamplingHead(nn.Module):


    def __init__(self, c1_channels, up_scale=4, operator='pixelshuffle'):
        super().__init__()
        if operator not in ('pixelshuffle', 'deconv'):
            raise ValueError(operator)
        self.up_scale = up_scale
        self.c1_compress = nn.Sequential(
            nn.Conv2d(c1_channels, 32, 1, bias=False), nn.GroupNorm(8, 32))
        self.fusion = nn.Sequential(
            nn.Conv2d(33, 64, 3, padding=1, bias=False),
            nn.GroupNorm(16, 64), nn.ReLU(inplace=True))
        if operator == 'pixelshuffle':
            projection = nn.Conv2d(64, up_scale ** 2, 3, padding=1)
            self.residual = nn.Sequential(projection, nn.PixelShuffle(up_scale))
        else:
            projection = nn.ConvTranspose2d(64, 1, kernel_size=up_scale, stride=up_scale)
            self.residual = projection
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)

    def forward(self, mask_pred, c1_feat, text_feat, target_size):
        if mask_pred.shape[-2:] != c1_feat.shape[-2:]:
            raise ValueError('Expected C1 and coarse mask at the same resolution, as in original EPSO.')
        fused = self.fusion(torch.cat((mask_pred, self.c1_compress(c1_feat)), dim=1))
        base = F.interpolate(mask_pred, scale_factor=self.up_scale, mode='nearest')
        result = base + self.residual(fused)
        if result.shape[-2:] != tuple(target_size):
            result = F.interpolate(result, size=target_size, mode='bilinear', align_corners=True)
        return result


class IdentityVisualModulator(nn.Module):


    def forward(self, features, text_features, word_mask, global_text, cached_pes):
        return features, None, None


class NoDirectOffsetText(nn.Module):


    def forward(self, lang_context):
        return 0.0


class PWAMFusion(nn.Module):


    def __init__(self, native):
        super().__init__()
        from transfer_models.vendor.rmsin.pwam import PWAM

        self.squeeze = native.squeeze
        self.expand = native.expand
        in_channels = self.squeeze[0].in_channels
        width = self.squeeze[0].out_channels
        self.fusion = PWAM(width, width, in_channels, width, width, num_heads=1, dropout=0.0)

    def forward(self, visual, text_tokens, word_mask, spatial_scale):
        visual = self.squeeze(visual) * spatial_scale
        height, width = visual.shape[-2:]
        if word_mask is None:
            word_mask = visual.new_ones((*text_tokens.shape[:2], 1))
        elif word_mask.ndim == 2:
            word_mask = word_mask.unsqueeze(-1)
        residual = self.fusion(visual.flatten(2).transpose(1, 2), text_tokens.transpose(1, 2),
                               word_mask.to(dtype=visual.dtype))
        return self.expand(residual.transpose(1, 2).unflatten(-1, (height, width)))


class PWAMAttention(nn.Module):


    def __init__(self, dim):
        super().__init__()
        from transfer_models.vendor.rmsin.pwam import PWAM

        self.fusion = PWAM(dim, dim, dim, dim, dim, num_heads=1, dropout=0.0)

    def forward(self, query, key, value, key_padding_mask=None):
        if key_padding_mask is None:
            word_mask = query.new_ones((*key.shape[:2], 1))
        else:
            word_mask = (~key_padding_mask).unsqueeze(-1).to(dtype=query.dtype)
        fused = self.fusion(query, key.transpose(1, 2), word_mask)
        return fused, None


class PWAMFeaturePyramid(nn.Module):


    def __init__(self, native):
        super().__init__()
        self.adapters = native.adapters
        self.text_proj = native.text_proj
        self.restore_convs = native.restore_convs
        self.fusions = nn.ModuleList(PWAMAttention(restore.in_channels) for restore in self.restore_convs)

    def forward(self, features, text_features, word_mask, global_text, cached_pes):
        text = self.text_proj(text_features)
        padding = None if word_mask is None else (word_mask.reshape(text.shape[:2]) == 0)
        outputs = []
        for feature, adapter, fusion, restore in zip(features, self.adapters, self.fusions, self.restore_convs):
            visual = adapter(feature)
            visual_tokens = visual.flatten(2).transpose(1, 2)
            fused, _ = fusion(visual_tokens, text, text, key_padding_mask=padding)
            fused = fused.transpose(1, 2).reshape_as(visual)
            outputs.append(feature + restore(fused))
        return outputs, None, None


class AblatedVisualModulator(nn.Module):


    def __init__(self, native, ablation):
        super().__init__()
        self.adapters = native.adapters
        self.restore_convs = native.restore_convs
        self.sync_win_attns = native.sync_win_attns if ablation.esw_ca else None
        self.text_proj = native.text_proj if ablation.srca else None
        self.cross_attns = native.cross_attns if ablation.srca else None
        self.deform_fusions = native.deform_fusions if ablation.sdcn else None

    def forward(self, features, text_features, word_mask, global_text, cached_pes):
        modulated_features = list(features)
        spatial_maps = None
        if self.cross_attns is not None:
            projected_text = self.text_proj(text_features)
            spatial_maps = [None] * len(features)
        deep_visual = deep_semantic = lang_context = None

        for i in reversed(range(len(features))):
            feat = features[i]
            visual = self.adapters[i](feat)
            if deep_visual is not None and self.sync_win_attns is not None:
                visual = self.sync_win_attns[i](visual, deep_visual, deep_semantic)
            elif deep_visual is None and self.cross_attns is None:
                deep_visual = deep_semantic = visual
                continue

            aligned, spatial_scale = visual, None
            if self.cross_attns is not None:
                aligned, lang_context, spatial_scale = self.cross_attns[i](
                    visual, projected_text, word_mask, cached_pes[i])
                spatial_maps[i] = spatial_scale
            if self.deform_fusions is not None and i < len(self.deform_fusions):
                spatial_gate = spatial_scale if spatial_scale is not None else 1.0
                aligned = aligned + self.deform_fusions[i](visual, lang_context, spatial_gate)

            deep_visual, deep_semantic = visual, aligned
            modulated_features[i] = feat + self.restore_convs[i](aligned)
        return modulated_features, spatial_maps, lang_context


def configure_experiment(model, args):
    variant = getattr(args, 'experiment', 'full')
    if variant not in EXPERIMENTS:
        raise ValueError(f'Unknown experiment: {variant}')
    if variant == 'full' or variant in LOSS_ABLATIONS:
        return model
    if variant == EPSO_NO_RESIDUAL or variant in EPSO_GATE_ABLATIONS:
        upsampler = model.cla_engine.edge_upsampler
        switch = EPSO_GATE_ABLATIONS.get(variant, 'use_coarse_residual')
        if not hasattr(upsampler, switch):
            raise ValueError(f'{variant} is available for RefSegRS and RRSIS-D.')
        setattr(upsampler, switch, False)
        return model
    if variant == SDCN_PWAM:
        modulator = model.language_modulator
        if not hasattr(modulator, 'use_pwam'):
            raise ValueError(f'{variant} is available for RefSegRS and RRSIS-D.')
        modulator.deform_fusions = nn.ModuleList(PWAMFusion(native) for native in modulator.deform_fusions)
        modulator.use_pwam = True
        return model
    if variant == SRCA_PWAM:
        for stage in model.language_modulator.cross_attns:
            for layer in stage.layers:
                layer.cross_attn = PWAMAttention(layer.cross_attn.embed_dim)
        return model
    if variant == JSAE_PWAM:
        model.language_modulator = PWAMFeaturePyramid(model.language_modulator)
        model.spatial_prompt_projs = None
        model.spatial_prompt_scales = None
        return model
    ablation = MODULE_ABLATIONS.get(variant)
    if ablation is not None:
        if not (ablation.srca and ablation.sdcn and ablation.esw_ca):
            model.language_modulator = AblatedVisualModulator(model.language_modulator, ablation)
        if not ablation.srca:
            model.spatial_prompt_projs = None
            model.spatial_prompt_scales = None
        if ablation.sdcn and not ablation.sdcn_text:
            for fusion in model.language_modulator.deform_fusions:
                fusion.text_to_offset_mod = NoDirectOffsetText()
        if not ablation.epso:
            model.cla_engine.edge_upsampler = BilinearHead()
        return model

    original = model.cla_engine.edge_upsampler
    if variant in ('bilinear', 'baseline'):
        replacement = BilinearHead()
    else:
        replacement = VisualUpsamplingHead(
            original.c1_compress[0].in_channels, original.up_scale, variant)
    model.cla_engine.edge_upsampler = replacement
    if variant == 'baseline':
        model.language_modulator = IdentityVisualModulator()
        model.spatial_prompt_projs = None
        model.spatial_prompt_scales = None
    return model


def describe_experiment(model, args, bert_model=None):
    variant = getattr(args, 'experiment', 'full')
    counts = lambda module: sum(p.numel() for p in module.parameters()) if module is not None else 0
    from transfer_models import TRANSFER_EXPERIMENTS
    if variant in TRANSFER_EXPERIMENTS:
        return {
            'experiment': variant, 'dataset': args.dataset, 'seed': getattr(args, 'seed', 2401),
            'image_size': model.image_size,
            'cross_attn_depth': args.cross_attn_depth,
            'cross_attn_depth_note': 'recorded CLI compatibility value; JSGA SRCA is absent in these adaptations',
            'backbone': 'FlashInternImage-L/DCNv4', 'backbone_channels': [160, 320, 640, 1280],
            'stage_feedback': 'native language gate output enters the next visual stage before downsampling',
            'decoder': 'native FreqLAVTHead/GLF/CARAFE' if variant == 'lscf_dcnv4' else 'native ARC decoder + CIM',
            'pretraining': getattr(model, 'pretrained_report', {}),
            'decoder_initialization': 'random; Full Mask2Former ADE20K decoder weights are not compatible',
            'precision': 'CUDA AMP float16 for training/validation/test; FP32 master weights, EMA and loss accumulation',
            'loss': 'native RMSINLoss selected by both official methods: .9 weighted CE(.9,1.1) + .1 batch/class-sum Dice',
            'jsga_auxiliary_losses': False, 'ema_scope': 'segmentation_only_current_bert',
            'segmentation_parameters': counts(model), 'bert_parameters': counts(bert_model),
            'total_parameters': counts(model) + counts(bert_model),
            'comparison_scope': 'same visual backbone, adapted native fusion/decoder; not a same-decoder ablation',
        }
    upsampler = getattr(getattr(model, 'cla_engine', None), 'edge_upsampler', None)
    ablation = MODULE_ABLATIONS.get(variant)
    epso = variant == 'full' or variant in INTERNAL_ABLATIONS or (ablation is not None and ablation.epso)
    jsae = variant not in ('baseline', JSAE_PWAM)
    spatial_prompt = jsae and (ablation is None or ablation.srca)
    prior_weight = prior_loss_weight(variant)
    manifest = {
        'experiment': variant,
        'cross_attn_depth': args.cross_attn_depth,
        'seed': getattr(args, 'seed', 2401),
        'jsae_enabled': jsae,
        'spatial_prompt_and_prior_loss_enabled': spatial_prompt and prior_weight > 0,
        'spatial_prompt_enabled': spatial_prompt,
        'epso_enabled': epso,
        'upsampler': type(upsampler).__name__ if upsampler is not None else None,
        'upsampler_inputs': ('coarse_mask,C1,projected_CLS' if epso else
                             'coarse_mask,C1' if variant in ('pixelshuffle', 'deconv') else 'coarse_mask'),
        'upsampler_parameters': counts(upsampler),
        'segmentation_parameters': counts(model),
        'bert_parameters': counts(bert_model),
        'total_parameters': counts(model) + counts(bert_model),
        'baseline_scope': ('same backbone, BERT, decoder, text-query initialization, syntax bias, '
                           'chief/scout matching and classification losses; no JSAE/spatial prompts/prior/EPSO'),
        'comparison_scope': 'whole upsampling head replacement; parameter counts are measured, not matched',
        'loss_weights': {'bce': 7, 'dice': 3, 'chief': 2, 'match': 2,
                         'prior': prior_weight, 'cls': 2},
        'ema_scope': 'segmentation_only_current_bert',
    }
    if variant == EPSO_NO_RESIDUAL:
        manifest.update(epso_coarse_mask_residual_enabled=upsampler.use_coarse_residual,
                        comparison_scope='native EPSO with only the coarse-mask residual addition disabled')
    if variant in EPSO_GATE_ABLATIONS:
        manifest.update(epso_text_gate_enabled=upsampler.use_text_gate,
                        epso_mask_gate_enabled=upsampler.use_mask_gate,
                        comparison_scope='native EPSO with one gate disabled')
    if variant == SDCN_PWAM:
        manifest.update(sdcn_enabled=False, sdcn_replacement='LAVT-style PWAM reused from RMSIN',
                        fusion_stage_parameters=counts(model.language_modulator.deform_fusions),
                        comparison_scope='PWAM replaces SDCN at C1/C2; same backbone, decoder, EPSO and losses')
    if variant == SRCA_PWAM:
        manifest.update(srca_attention='LAVT-style PWAM reused from RMSIN',
                        srca_spatial_response_enabled=True, sdcn_enabled=True,
                        fusion_stage_parameters=counts(model.language_modulator.cross_attns),
                        comparison_scope='PWAM replaces SRCA attention; same depth, spatial response head, SDCN, decoder, EPSO and losses')
    if variant == JSAE_PWAM:
        manifest.update(esw_ca_enabled=False, srca_enabled=False, sdcn_enabled=False,
                        jsae_replacement='one LAVT-style PWAM per backbone scale, reused from RMSIN',
                        cross_attn_depth_note='CLI compatibility value; the SRCA stack is absent',
                        fusion_stage_parameters=counts(model.language_modulator),
                        comparison_scope='same backbone, decoder core and EPSO; independent PWAM fusion replaces JSAE and has no spatial prompts or spatial prior loss')
    if variant in LOSS_ABLATIONS:
        loss_config = LOSS_ABLATIONS[variant]
        for name in ('bce', 'dice', 'chief', 'match', 'cls'):
            manifest['loss_weights'][name] = loss_config.get(f'{name}_weight', manifest['loss_weights'][name])
        manifest.update(contrastive_temperature=loss_config.get('temperature', 0.07),
                        comparison_scope='same Full architecture; only the recorded loss setting changes')
        if variant == 'loss_pixel_weights_equal':
            manifest['pixel_weights'] = {
                'foreground': loss_config['foreground_weight'],
                'background': loss_config['background_weight'],
                'applies_to': ['mask BCE', 'spatial prior BCE'],
            }
    if ablation is not None:
        manifest.update(esw_ca_enabled=ablation.esw_ca,
                        srca_enabled=ablation.srca,
                        sdcn_enabled=ablation.sdcn,
                        sdcn_direct_text_enabled=ablation.sdcn_text,
                        sdcn_offset_condition=(
                            'disabled' if not ablation.sdcn else
                            'visual + SRCA spatial gate + explicit language context' if ablation.sdcn_text else
                            'visual + SRCA spatial gate' if ablation.srca else
                            'visual only; neutral SRCA gate and no SRCA context'),
                        comparison_scope=('module switches following Table V' if ablation.esw_ca
                                          else 'same Full architecture with ESW-CA removed'))
    return manifest
