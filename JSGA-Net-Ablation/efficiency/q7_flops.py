from collections import Counter
from contextlib import contextmanager, nullcontext
from math import prod

import torch
from torch.utils.flop_counter import flop_registry
from torch.utils._python_dispatch import TorchDispatchMode


SDPA = frozenset({
    'aten::scaled_dot_product_attention',
    'aten::_scaled_dot_product_attention_math',
    'aten::_scaled_dot_product_flash_attention',
    'aten::_scaled_dot_product_flash_attention_for_cpu',
    'aten::_scaled_dot_product_efficient_attention',
    'aten::_scaled_dot_product_cudnn_attention',
    'aten::_scaled_dot_product_fused_attention_overrideable',
})
DENSE_OP_MARKERS = ('matmul', 'addmm', 'addmv', 'einsum', 'linear', 'conv', 'attn',
                    'attention', 'transformer', 'carafe', '_mm', 'bmm', 'gemm')
INTERPOLATION_PREFIXES = ('aten::upsample_', 'aten::_upsample_')


def einsum_flops(equation, operands, output):
    inputs, arrow, out_axes = equation.replace(' ', '').partition('->')
    axes = inputs.split(',')
    if not arrow or len(axes) != 2 or len(operands) != 2:
        return None
    if any(not labels.isalpha() or len(labels) != len(set(labels)) or len(labels) != operand.ndim
           for labels, operand in zip(axes, operands)) or '.' in out_axes:
        return None
    left, right = (dict(zip(labels, operand.shape)) for labels, operand in zip(axes, operands))
    reduction = (left.keys() | right.keys()) - set(out_axes)
    if not reduction or not reduction <= (left.keys() & right.keys()):
        return None
    if any(left[axis] != right[axis] for axis in reduction):
        return None
    reduction_size = prod(left[axis] for axis in reduction)
    return 2 * output.numel() * reduction_size


def dense_flops(name, packet, args, kwargs, output):
    if name in SDPA:
        q, k, v = args[:3]
        return 2 * prod(q.shape[:-2]) * q.shape[-2] * k.shape[-2] * (q.shape[-1] + v.shape[-1])
    if name == 'aten::_native_multi_head_attention':
        q, k, v, embed_dim = args[:4]
        projections = 2 * embed_dim * (2 * q.numel() + k.numel() + v.numel())
        return projections + 4 * q.shape[0] * q.shape[1] * k.shape[1] * embed_dim
    if name == 'aten::_transformer_encoder_layer_fwd':
        x, embed_dim = args[:2]
        tokens = x.numel() // embed_dim
        projections = 8 * x.numel() * embed_dim
        attention = 4 * x.numel() * x.shape[-2]
        ffn_weight_1, ffn_weight_2 = args[14], args[16]
        ffn = 2 * tokens * (ffn_weight_1.numel() + ffn_weight_2.numel())
        return projections + attention + ffn
    if name in ('aten::conv1d', 'aten::conv2d', 'aten::conv3d', 'aten::_convolution_mode'):
        return 2 * output.numel() * prod(args[1].shape[1:])
    if name in ('aten::conv_transpose1d', 'aten::conv_transpose2d', 'aten::conv_transpose3d'):
        x, weight = args[:2]
        return 2 * x.shape[0] * prod(x.shape[2:]) * weight.numel()
    if name == 'aten::einsum':
        return einsum_flops(args[0], args[1], output)
    if packet in flop_registry:
        return flop_registry[packet](*args, **kwargs, out_val=output)
    if name in ('aten::linear', 'aten::matmul', 'aten::mv', 'aten::dot'):
        return 2 * output.numel() * args[0].shape[-1]
    if name == 'aten::addmv':
        return 2 * output.numel() * args[1].shape[-1]
    return None


class DenseFlopCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = Counter()
        self.calls = Counter()
        self.excluded = Counter()
        self.unresolved = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        name = func._schema.name
        count = dense_flops(name, func._overloadpacket, args, kwargs, output)
        if count is not None:
            self.add(name, count)
        elif name.startswith(INTERPOLATION_PREFIXES):
            self.excluded[name] += 1
        elif not name.startswith('aten::') or any(marker in name for marker in DENSE_OP_MARKERS):
            self.unresolved[name] += 1
        else:
            self.excluded[name] += 1
        return output

    def add(self, name, count):
        self.calls[name] += 1
        self.counts[name] += int(count)


@contextmanager
def count_carafe(model, counter):
    namespaces = {}
    for layer in model.modules():
        if type(layer).__name__ == 'FreqFusion':
            scope = layer.forward.__func__.__globals__
            if 'carafe' in scope:
                namespaces[id(scope)] = scope
    if len(namespaces) != 1:
        raise RuntimeError('Expected exactly one active LSCF FreqFusion CARAFE implementation')
    scope = next(iter(namespaces.values()))
    carafe = scope['carafe']

    def counted(features, masks, kernel_size, group_size, scale_factor):
        output = carafe(features, masks, kernel_size, group_size, scale_factor)
        counter.add('mmcv::carafe', 2 * output.numel() * kernel_size ** 2)
        return output

    scope['carafe'] = counted
    try:
        yield
    finally:
        scope['carafe'] = carafe
    if not counter.calls['mmcv::carafe']:
        raise RuntimeError('CARAFE did not execute in the LSCF profiling forward')


def profile_forward(predict, dtype, *, lscf_model=None, device_type='cuda'):
    counter = DenseFlopCounter()
    custom_kernel = count_carafe(lscf_model, counter) if lscf_model is not None else nullcontext()
    with torch.inference_mode(), torch.autocast(device_type, dtype=dtype, enabled=dtype != torch.float32):
        predict()
        with custom_kernel, counter:
            result = predict()
        if device_type == 'cuda':
            torch.cuda.synchronize()
    total = sum(counter.counts.values()) / 1e9
    return {
        'GFLOPs_total': total if not counter.unresolved else None,
        'GMACs_total': total / 2 if not counter.unresolved else None,
        'GFLOPs_counted': total,
        'GFLOPs_by_operator': {op: count / 1e9 for op, count in counter.counts.most_common()},
        'flops_counted_calls': dict(counter.calls),
        'flops_unresolved_ops': dict(counter.unresolved),
        'flops_excluded_ops': dict(counter.excluded),
        'flops_convention': 'Two FLOPs per MAC. Dense convolutions, matrix products, attention projections and products, and CARAFE. Bias, normalization, elementwise ops, indexing, interpolation and other postprocessing are excluded.',
        'flops_scope': 'One model forward on the recorded image-expression pair, after one warm-up',
        'output_shape': list(result.shape),
    }
