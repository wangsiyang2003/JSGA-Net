import copy

import torch


class ModelEMA:
    def __init__(self, model, decay=0.999, *, floating_only=False):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must satisfy 0 <= decay < 1.")
        self.decay = float(decay)
        self.num_updates = 0
        self.floating_only = floating_only
        self.module = copy.deepcopy(getattr(model, "module", model)).eval()
        self.module.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        source = getattr(model, "module", model).state_dict()
        for name, averaged in self.module.state_dict().items():
            current = source[name].detach().to(device=averaged.device, dtype=averaged.dtype)
            if self.floating_only:
                if averaged.is_floating_point():
                    averaged.copy_(averaged * self.decay + current * (1.0 - self.decay))
            elif averaged.is_floating_point() or averaged.is_complex():
                averaged.mul_(self.decay).add_(current, alpha=1.0 - self.decay)
            else:
                averaged.copy_(current)
        self.num_updates += 1

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, state_dict):
        self.module.load_state_dict(state_dict, strict=True)


def optimizer_step_with_ema(scaler, optimizer, lr_scheduler, model, model_ema, *, step_on_overflow=False):

    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    step_succeeded = scaler.get_scale() >= scale_before
    if step_succeeded or step_on_overflow:
        lr_scheduler.step()
        model_ema.update(model)
    return step_succeeded


def add_ema_arguments(parser, eval_batch_size=8):
    from experiments import EXPERIMENTS
    from transfer_models import TRANSFER_EXPERIMENTS
    parser.add_argument('--experiment', default='full', choices=EXPERIMENTS + TRANSFER_EXPERIMENTS,
                        help='full or an explicit training ablation; must match checkpoint at test time')
    parser.add_argument('--seed', default=2401, type=int, help='training random seed')
    parser.add_argument('--transfer-pretrained', default='pretrained/mask2former_flash_internimage_l_640_160k_ade20k_ss.pth',
                        help='common pretrained backbone for the LSCF/RMSIN DCNv4 adaptations')
    parser.add_argument('--ema-decay', default=0.999, type=float,
                        help='segmentation EMA decay (BERT is not averaged)')
    parser.add_argument('--eval-weights', default='auto', choices=['auto', 'raw', 'ema', 'both'],
                        help='test weights; auto recognizes the two-key EMA weight format')
    parser.add_argument('--eval-batch-size', default=eval_batch_size, type=int,
                        help='test batch size per GPU (default: 8; RRSIS-D: 4)')
    parser.add_argument('--boundary-ratio', default=0.02, type=float, help='Boundary IoU band / image diagonal')
    parser.add_argument('--bf-ratio', default=0.008, type=float, help='DAVIS boundary F tolerance / image diagonal')
    parser.add_argument('--bf-pixels', default=None, type=int, help='optional fixed BF pixel tolerance instead of ratio')
    parser.add_argument('--save-masks', default='both', choices=['both', 'pred', 'none'])
    parser.add_argument('--run-name', default='', help='optional unique evaluation folder name')
    parser.add_argument('--rrsisd-expressions', default='first', choices=['first', 'all'],
                        help='fixed first sentence per ref (default) or every sentence as a separate sample')
    parser.add_argument('--eval-seed', default=2401, type=int)
    parser.add_argument('--metric-threads', default=1, type=int, help='OpenCV metric threads per process')
    return parser
