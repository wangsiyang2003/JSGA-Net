import argparse
from contextlib import ExitStack, contextmanager
import gc
import json
from math import prod
from pathlib import Path
import re
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from q7_flops import DenseFlopCounter


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('refsegrs', 'rrsisd', 'risbench')
TEXT = 'the small building on the left side of the image'
DEFORM_CONV = 'torchvision::deform_conv2d'


def variant_source(source, variant):
    pattern = r"(?m)^(\s*self\.model_type\s*=\s*)[^\n]+"
    code, count = re.subn(pattern, lambda match: f"{match[1]}{variant!r}", source)
    if count != 1:
        raise ValueError('Expected one Base/Large selector in the dataset-specific model file.')
    return code


@contextmanager
def native_variant(segmentation, dataset, variant):

    source_file = ROOT / 'lib' / segmentation.MODEL_FILES[dataset]
    code = variant_source(source_file.read_text(encoding='utf-8-sig'), variant)
    module_name = f'lib._q7_profile_{dataset}_{variant}'
    isolated = ModuleType(module_name)
    isolated.__file__ = str(source_file)
    isolated.__package__ = 'lib'
    sys.modules[module_name] = isolated
    try:
        exec(compile(code, str(source_file), 'exec'), isolated.__dict__)
        with patch.object(segmentation, 'build_jsga_net', isolated.build_jsga_net), patch.object(
            isolated.ReferMask2FormerInternImage, '_load_pretrained_weights', return_value=None
        ):
            yield
    finally:
        del sys.modules[module_name]


def random_bert(bert_path, *, output_attentions=True):
    from bert.modeling_bert import BertConfig, BertModel

    config = BertConfig.from_pretrained(bert_path, local_files_only=True,
                                       output_attentions=output_attentions)
    return BertModel(config)


def load_model(args, checkpoint_path, variant):
    from args import get_parser
    from checkpoint_utils import load_checkpoint, select_ema_weights, validate_architecture
    from lib import segmentation
    from test_boundary import load_models, select_raw_weights

    argv = ['--dataset', args.dataset]
    model_args = get_parser(argv).parse_args(argv)
    model_args.dataset, model_args.cross_attn_depth = args.dataset, args.depth
    model_args.experiment, model_args.img_size = 'full', args.size
    if args.bert_path:
        model_args.ck_bert = args.bert_path

    with native_variant(segmentation, args.dataset, variant):
        if checkpoint_path is None:
            model = segmentation.build_jsga_net(args=model_args).cuda().eval()
            bert = random_bert(model_args.ck_bert)
            bert.pooler = None
            bert = bert.cuda().eval()
            weight_info = {'weights': 'random', 'state_key': None,
                           'source': 'Random initialization of the segmentation model and BERT'}
        else:
            checkpoint = load_checkpoint(checkpoint_path)
            validate_architecture(checkpoint, model_args)
            selector = select_ema_weights if args.weights == 'ema' else select_raw_weights
            weights, key, source = selector(checkpoint)
            model, bert = load_models(model_args, checkpoint, weights, torch.device('cuda'))
            weight_info = {'weights': args.weights, 'state_key': key, 'source': source,
                           'checkpoint_epoch': checkpoint.get('epoch')}
    return model, bert, model_args.ck_bert, weight_info


class FullForward(torch.nn.Module):
    def __init__(self, model, bert, image, tokens):
        super().__init__()
        self.segmentation = model
        self.bert = bert
        self.image = image
        self.ids, self.mask = tokens.input_ids.cuda(), tokens.attention_mask.cuda()

    def forward(self):
        text = self.bert(self.ids, attention_mask=self.mask, output_attentions=True)
        logits, _ = self.segmentation(self.image, text[0].permute(0, 2, 1),
                                      l_mask=self.mask, bert_attentions=text[-1])
        return logits.argmax(dim=1)


class JSGAFlopCounter(DenseFlopCounter):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = super().__torch_dispatch__(func, types, args, kwargs)
        if func._schema.name == DEFORM_CONV and self.unresolved[DEFORM_CONV]:
            weight = args[1] if len(args) > 1 else kwargs['weight']
            self.add(DEFORM_CONV, 2 * output.numel() * prod(weight.shape[1:]))
            self.unresolved[DEFORM_CONV] -= 1
        return output


def register_sampling_counters(graph, counter, stack):
    def count_dcnv4(layer, _, output):
        points = layer.kernel_size ** 2 - layer.remove_center
        counter.add('DCNv4 weighted sampling', 2 * output.numel() * points)

    def count_ms_deform(layer, _, output):
        points = layer.num_levels * layer.num_points
        counter.add('MMCV deformable attention sampling', 2 * output.numel() * points)

    for layer in graph.modules():
        if type(layer).__name__ == 'DCNv4':
            stack.callback(layer.register_forward_hook(count_dcnv4).remove)
        elif type(layer).__name__ == 'MultiScaleDeformableAttention':
            stack.callback(layer.register_forward_hook(count_ms_deform).remove)


def count_flops(graph):
    counter = JSGAFlopCounter()
    with ExitStack() as stack:
        register_sampling_counters(graph, counter, stack)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16), counter:
            graph()
        torch.cuda.synchronize()
    known = ('DCNv4 weighted sampling', 'MMCV deformable attention sampling', DEFORM_CONV)
    unresolved = {op: calls for op, calls in counter.unresolved.items() if calls}
    missing = [op for op in known if not counter.calls[op]]
    flops = sum(counter.counts.values()) / 1e9
    return {
        'GFLOPs_total': None if unresolved or missing else flops,
        'GFLOPs_counted': flops,
        'GFLOPs_by_operator': {op: value / 1e9 for op, value in counter.counts.most_common()},
        'flops_unresolved_ops': unresolved,
        'flops_missing_expected_ops': missing,
        'flops_convention': 'Two FLOPs per MAC. Counts dense products and weighted sampling in DCNv4, '
                            'deformable attention and deformable convolution. Excludes interpolation '
                            'arithmetic, normalization, indexing, elementwise ops and postprocessing.',
    }


def benchmark(args, rgb, variant, checkpoint):
    from benchmark_inference import image_tensor, measure
    from transformers import BertTokenizer

    model, bert, bert_path, weight_info = load_model(args, checkpoint, variant)
    tokenizer = BertTokenizer.from_pretrained(bert_path)
    tokens = tokenizer(args.text, return_tensors='pt', padding='max_length',
                       truncation=True, max_length=args.tokens)
    graph = FullForward(model, bert, image_tensor(rgb, args.size), tokens).eval()
    segmentation_params = sum(p.numel() for p in model.parameters())
    text_params = sum(p.numel() for p in bert.parameters())
    timing = measure(graph, args.warmup, args.repeats, profile=False)
    timing.pop('GFLOPs_total', None)
    timing.pop('flops_note', None)
    return {
        'model': f'JSGA-Net ({variant.title()})', 'checkpoint': str(checkpoint) if checkpoint else None,
        'dataset': args.dataset, 'cross_attn_depth': args.depth,
        'gpu': torch.cuda.get_device_name(0), 'torch_version': str(torch.__version__),
        'precision': 'CUDA FP16 AMP', 'batch_size': 1, 'size': args.size,
        'text': args.text, 'text_sequence_length': args.tokens, 'valid_tokens': int(tokens.attention_mask.sum()),
        'warmup': args.warmup, 'repeats': args.repeats,
        'timing_scope': 'BERT + full segmentation forward + argmax. Tokenization and image preprocessing excluded.',
        'parameters_segmentation': segmentation_params, 'parameters_text_encoder': text_params,
        'parameters_total': segmentation_params + text_params,
        'peak_allocated_gib': timing['peak_allocated_bytes'] / 2**30,
        **weight_info, **timing, **count_flops(graph),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = parser.add_mutually_exclusive_group()
    base.add_argument('--base-checkpoint', type=Path)
    base.add_argument('--base-random-init', action='store_true',
                      help='Profile a randomly initialized Base model and BERT without loading weights.')
    parser.add_argument('--large-checkpoint', type=Path)
    parser.add_argument('--dataset', choices=DATASETS, default='risbench')
    parser.add_argument('--bert-path')
    parser.add_argument('--weights', choices=('raw', 'ema'), default='ema')
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--tokens', type=int, default=20)
    parser.add_argument('--text', default=TEXT)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/jsga_profile'))
    args = parser.parse_args()
    if min(args.size, args.depth, args.tokens, args.warmup, args.repeats) < 1:
        parser.error('Sizes, depth and iteration counts must be positive.')
    checkpoints = [path for path in (args.base_checkpoint, args.large_checkpoint) if path is not None]
    if not checkpoints and not args.base_random_init:
        parser.error('Pass --base-random-init, --base-checkpoint, or --large-checkpoint.')
    for path in checkpoints:
        if not path.is_file():
            parser.error(f'Checkpoint not found: {path}')
    if len(checkpoints) == 2 and checkpoints[0].resolve() == checkpoints[1].resolve():
        parser.error('Base and Large require different checkpoints.')
    if not torch.cuda.is_available():
        parser.error('Run this benchmark in the training environment on one CUDA GPU.')
    if Path.cwd().resolve() != ROOT:
        parser.error(f'Run from the training directory: {ROOT}')
    sys.path.insert(0, str(ROOT))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2401)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(2401)
    rgb = Image.fromarray(rng.integers(0, 256, (args.size, args.size, 3), dtype=np.uint8))
    jobs = []
    if args.base_random_init or args.base_checkpoint:
        jobs.append(('base', args.base_checkpoint))
    if args.large_checkpoint:
        jobs.append(('large', args.large_checkpoint))
    reports = []
    for variant, checkpoint in jobs:
        print(f'Measuring JSGA-Net ({variant.title()})', flush=True)
        report = benchmark(args, rgb, variant, checkpoint.resolve() if checkpoint else None)
        reports.append(report)
        name = variant if checkpoint else f'{variant}_random'
        output = args.output_dir / f'{name}.json'
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'{report["model"]}: {report["parameters_total"] / 1e6:.2f} M, '
              f'{report["GFLOPs_total"]} GFLOPs, {report["peak_allocated_gib"]:.2f} GiB, '
              f'{report["latency_wall_ms"]["mean"]:.2f} ms', flush=True)
        print(f'Saved: {output}', flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    if len(reports) == 2:
        output = args.output_dir / 'base_large.json'
        output.write_text(json.dumps(reports, indent=2), encoding='utf-8')
        print(f'Saved: {output}')


if __name__ == '__main__':
    main()
