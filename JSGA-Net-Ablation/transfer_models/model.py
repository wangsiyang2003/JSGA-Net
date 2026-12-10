from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

from dcnv4_path import segmentation_path


CHANNELS = (160, 320, 640, 1280)
TRANSFER_IMAGE_SIZES = {'refsegrs': 480, 'rrsisd': 800}


def visual_stage(level, tokens, shape, index):


    for block_index, block in enumerate(level.blocks):
        tokens = block(tokens, shape=shape, level_idx=index)
        ids = level.post_norm_block_ids
        if ids is not None and block_index in ids:
            tokens = level.post_norms[ids.index(block_index)](tokens)
    if not level.post_norm or level.center_feature_scale:
        tokens = level.norm(tokens)
    return tokens


class RMSINStage(nn.Module):

    def __init__(self, dim):
        super().__init__()
        from .vendor.rmsin.pwam import PWAM
        from .vendor.rmsin.various_receptive import VariousReceptive
        self.fusion = PWAM(dim, dim, 768, dim, dim, num_heads=1, dropout=0.)
        self.visual_residual = VariousReceptive(dim)
        def gate():
            return nn.Sequential(nn.Linear(dim, dim, bias=False), nn.ReLU(),
                                 nn.Linear(dim, dim, bias=False), nn.Tanh())
        self.res_gate = gate()
        self.visual_gate = gate()

    def forward(self, x, language, mask):
        visual = self.visual_residual(x)
        fused = self.fusion(x, language, mask)
        feedback = x + self.res_gate(fused) * fused + self.visual_gate(visual) * visual
        return feedback, fused


class StageInteractions(nn.Module):
    def __init__(self, method, channels, image_size):
        super().__init__()
        self.method = method
        self.output_norms = nn.ModuleList([nn.LayerNorm(c) for c in channels])
        if method == 'lscf_dcnv4':
            from .vendor.lscf.fusion import MSCFNet_fusion
            self.stage_fusions = nn.ModuleList([
                MSCFNet_fusion(c, 768, num_heads=8, dropout=0., size=image_size // (2 ** (i + 2)))
                for i, c in enumerate(channels)])
            self.cim = None
        elif method == 'rmsin_dcnv4':
            from .vendor.rmsin.cim import CIM
            self.stage_fusions = nn.ModuleList([RMSINStage(c) for c in channels])
            self.cim = CIM(sum(channels), channels=list(channels), reference_size=image_size // 32)
        else:
            raise ValueError(method)


class TransferSegmentation(nn.Module):
    def __init__(self, method, backbone, channels=CHANNELS, image_size=480, lscf_decoder_dim=512):
        super().__init__()
        self.method = method
        self.image_size = image_size
        self.channels = tuple(channels)
        self.backbone = backbone
        self.language_modulator = StageInteractions(method, channels, image_size)
        if method == 'lscf_dcnv4':
            from .vendor.lscf.decoder import FreqLAVTHead
            self.decoder = FreqLAVTHead(in_channels=list(channels), embedding_dim=lscf_decoder_dim)
        else:
            from .vendor.rmsin.decoder import SimpleDecoding
            self.decoder = SimpleDecoding(channels[-1])

    def forward_features(self, image, language, mask):
        x = self.backbone.patch_embed(image)
        if x.ndim != 4 or x.shape[-1] != self.channels[0]:
            raise RuntimeError('Unsupported FlashInternImage stem layout; expected B,H,W,C.')
        b, h, w, c = x.shape
        tokens = self.backbone.pos_drop(x.reshape(b, h * w, c))
        features = []
        for i, level in enumerate(self.backbone.levels):
            tokens = visual_stage(level, tokens, (h, w), i)
            tokens, out = self.language_modulator.stage_fusions[i](tokens, language, mask)
            out = self.language_modulator.output_norms[i](out)
            features.append(out.transpose(1, 2).reshape(b, self.channels[i], h, w))
            if level.downsample is not None:
                tokens, (h, w) = level.downsample(tokens, shape=(h, w))
        if self.language_modulator.cim is not None:
            features = self.language_modulator.cim(features)
        return features

    def forward(self, image, embedding, l_mask=None, bert_attentions=None, **kwargs):
        if tuple(image.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(f'This controlled adaptation expects {self.image_size}x{self.image_size} input.')
        if l_mask is None:
            l_mask = torch.ones(embedding.shape[0], embedding.shape[-1], device=embedding.device)
        mask = l_mask.unsqueeze(-1) if l_mask.ndim == 2 else l_mask
        features = self.forward_features(image, embedding, mask)
        if self.method == 'lscf_dcnv4':
            logits = self.decoder(features, embedding, mask)
        else:
            logits = self.decoder(*reversed(features))
        logits = F.interpolate(logits, size=image.shape[-2:], mode='bilinear',
                               align_corners=self.method == 'rmsin_dcnv4')
        return logits, {'transfer_method': self.method}


def load_common_backbone(backbone, filename):
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f'Common InternImage-L pretrained checkpoint missing: {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if 'bert_model' in checkpoint:
        raise ValueError('Use the common ADE20K visual pretraining file, not a downstream Full/ablation checkpoint.')
    state = checkpoint.get('state_dict', checkpoint.get('model_ema', checkpoint.get('model', checkpoint)))
    expected = backbone.state_dict()
    clean = {}
    for key, value in state.items():
        key = key.removeprefix('module.')
        if key.startswith('backbone.'):
            key = key[len('backbone.'):]
        if key in expected:
            clean[key] = value
    backbone.load_state_dict(clean, strict=True)
    del checkpoint, state, clean
    return {'path': str(path.resolve()), 'loaded_tensors': len(expected), 'strict': True}


def build_transfer(args):
    if TRANSFER_IMAGE_SIZES.get(args.dataset) != args.img_size:
        raise ValueError('Transfer controls expect RefSegRS at 480x480 or RRSIS-D at 800x800.')
    extension = segmentation_path()
    if not extension.is_dir():
        raise FileNotFoundError(f'Set JSGA_DCNV4_ROOT to your DCNv4 checkout or place DCNv4-main beside train.py: {extension}')
    sys.path.insert(0, str(extension))
    import mmseg_custom.models.backbones.flash_intern_image
    from mmseg.models.builder import build_backbone
    config = dict(type='FlashInternImage', core_op='DCNv4', channels=160, depths=[5, 5, 22, 5],
                  groups=[10, 20, 40, 80], mlp_ratio=4., norm_layer='LN', layer_scale=1.,
                  post_norm=True, with_cp=True, dw_kernel_size=3, out_indices=(0, 1, 2, 3),
                  offset_scale=2., drop_path_rate=.5, init_cfg=None)
    backbone = build_backbone(config)
    if getattr(args, 'resume', ''):
        report = {'source': 'strict full-model restore by train/test entry point', 'checkpoint': args.resume}
    else:
        report = load_common_backbone(backbone, args.transfer_pretrained)
    model = TransferSegmentation(args.experiment, backbone, image_size=args.img_size)
    model.pretrained_report = report
    return model


def transfer_mask_loss(logits, target):


    weights = logits.new_tensor([.9, 1.1], dtype=torch.float32)
    ce = F.cross_entropy(logits.float(), target.long(), weight=weights)
    pred = logits.float().softmax(1)
    truth = F.one_hot(target.long(), 2).permute(0, 3, 1, 2).to(pred.dtype)
    intersection = (pred * truth).sum((2, 3))
    union = (pred + truth).sum((2, 3))
    dice = (1 - (2 * intersection + 1e-6) / (union + 1e-6)).sum()
    return .9 * ce + .1 * dice
