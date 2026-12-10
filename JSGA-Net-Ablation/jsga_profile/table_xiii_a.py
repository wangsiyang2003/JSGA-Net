import argparse
import csv
from contextlib import ExitStack
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
from PIL import Image
import torch

from benchmark import (
    DEFORM_CONV, ROOT, TEXT, FullForward, JSGAFlopCounter, native_variant,
    register_sampling_counters,
)


STAGES = {
    'baseline': ('Baseline (Large)', False, False, False, False),
    'esw': ('+ ESW-CA', True, False, False, False),
    'srca': ('+ ESW-CA + SRCA', True, True, False, False),
    'jsae': ('+ JSAE', True, True, True, False),
    'full': ('JSGA-Net (Large)', True, True, True, True),
}


def apply_stage(model, stage):
    from experiments import AblatedVisualModulator, BilinearHead, ModuleAblation

    _, esw, srca, sdcn, epso = STAGES[stage]
    if not sdcn:
        model.language_modulator = AblatedVisualModulator(
            model.language_modulator,
            ModuleAblation(esw_ca=esw, srca=srca, sdcn=False, sdcn_text=False,
                           epso=False, prior=srca),
        )
    if not srca:
        model.spatial_prompt_projs = None
        model.spatial_prompt_scales = None
    if not epso:
        model.cla_engine.edge_upsampler = BilinearHead()
    return dict(esw_ca=esw, srca=srca, sdcn=sdcn, epso=epso, spatial_prompt=srca)


def profile_forward_flops(graph, *, sdcn_enabled):
    counter = JSGAFlopCounter()
    bert_flops = 0

    def record_bert_cost(_module, _args, _output):
        nonlocal bert_flops
        bert_flops = sum(counter.counts.values())

    with ExitStack() as stack:
        register_sampling_counters(graph, counter, stack)
        stack.callback(graph.bert.register_forward_hook(record_bert_cost).remove)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16), counter:
            graph()
        torch.cuda.synchronize()

    expected = ['DCNv4 weighted sampling', 'MMCV deformable attention sampling']
    if sdcn_enabled:
        expected.append(DEFORM_CONV)
    missing = [name for name in expected if not counter.calls[name]]
    unresolved = {name: count for name, count in counter.unresolved.items() if count}
    if not sdcn_enabled and counter.calls[DEFORM_CONV]:
        raise RuntimeError('SDCN executed in a configuration where it is disabled.')
    counted = sum(counter.counts.values()) / 1e9
    complete = not missing and not unresolved and bert_flops > 0
    return {
        'GFLOPs_including_BERT': counted if complete else None,
        'GFLOPs_segmentation': counted - bert_flops / 1e9 if complete else None,
        'GFLOPs_BERT_counted': bert_flops / 1e9,
        'GFLOPs_counted': counted,
        'GFLOPs_by_operator': {name: count / 1e9 for name, count in counter.counts.most_common()},
        'flops_missing_expected_ops': missing,
        'flops_unresolved_ops': unresolved,
        'flops_scope': ('One inference. Two FLOPs per MAC for dense products and the '
                        'counted deformable sampling operators. Excludes normalization, '
                        'elementwise ops, indexing, interpolation, and postprocessing.'),
    }


def write_summary(directory, reports):
    fields = (
        'configuration', 'seg_params_M', 'total_params_M', 'GFLOPs_including_BERT',
        'GFLOPs_segmentation', 'latency_mean_ms',
        'latency_median_ms', 'latency_p95_ms', 'peak_inference_VRAM_GiB',
    )
    with (directory / 'table_xiii_a.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Full RISBench Large checkpoint')
    parser.add_argument('--bert-path', help='Local BERT directory (defaults to the RISBench config)')
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--stages', nargs='+', choices=tuple(STAGES), default=tuple(STAGES))
    parser.add_argument('--cpu-threads', type=int, help='Set PyTorch intra-op threads for repeatable CPU launch time')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/table_xiii_a'))
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error(f'Run from the training directory: {ROOT}')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    if min(args.warmup, args.repeats, args.cpu_threads if args.cpu_threads is not None else 1) < 1:
        parser.error('Warm-up, repeats and CPU threads must be positive.')
    if not torch.cuda.is_available():
        parser.error('Run in the JSGA-Net training environment on one CUDA GPU.')
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)

    sys.path.insert(0, str(ROOT))
    from args import get_parser
    from benchmark_inference import image_tensor, measure
    from checkpoint_utils import load_checkpoint, select_ema_weights, validate_architecture
    from lib import segmentation
    from test_boundary import load_models
    from transformers import BertTokenizer

    model_argv = ['--dataset', 'risbench']
    model_args = get_parser(model_argv).parse_args(model_argv)
    model_args.experiment, model_args.cross_attn_depth, model_args.img_size = 'full', 3, 512
    if args.bert_path:
        model_args.ck_bert = args.bert_path
    checkpoint = load_checkpoint(args.checkpoint)
    validate_architecture(checkpoint, model_args)
    state, state_key, source = select_ema_weights(checkpoint)
    tokenizer = BertTokenizer.from_pretrained(model_args.ck_bert, local_files_only=True)
    tokens = tokenizer(TEXT, return_tensors='pt', padding='max_length', truncation=True, max_length=20)
    rng = np.random.default_rng(2401)
    image = image_tensor(Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)), 512)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    metadata = {
        'checkpoint': str(args.checkpoint.resolve()), 'state_key': state_key, 'weights': source,
        'gpu': torch.cuda.get_device_name(0), 'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'cpu_threads': torch.get_num_threads(), 'cpu_interop_threads': torch.get_num_interop_threads(),
        'cpu_affinity_count': len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        'image_size': 512, 'batch_size': 1, 'srca_depth': 3,
        'text': TEXT, 'text_sequence_length': 20, 'valid_tokens': int(tokens.attention_mask.sum()),
        'precision': 'CUDA FP16 AMP', 'warmup': args.warmup, 'repeats': args.repeats,
        'timing_scope': 'BERT + full segmentation forward + argmax on prepared inputs.',
    }
    directory = args.output_dir / f'{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    directory.mkdir(parents=True)
    reports = []
    for stage in STAGES:
        if stage not in args.stages:
            continue
        name = STAGES[stage][0]
        print(f'Measuring {name}', flush=True)
        torch.manual_seed(2401)
        with native_variant(segmentation, 'risbench', 'large'):
            model, bert = load_models(model_args, checkpoint, state, torch.device('cpu'))
        enabled = apply_stage(model, stage)
        graph = FullForward(model.cuda(), bert.cuda(), image, tokens).eval()
        seg_params = sum(p.numel() for p in model.parameters())
        total_params = seg_params + sum(p.numel() for p in bert.parameters())
        timing = measure(graph, args.warmup, args.repeats, profile=False)
        timing.pop('GFLOPs_total', None)
        timing.pop('flops_note', None)
        flops = profile_forward_flops(graph, sdcn_enabled=enabled['sdcn'])
        report = {
            'configuration': name, 'stage': stage, 'components': enabled, **metadata,
            'seg_params_M': seg_params / 1e6, 'total_params_M': total_params / 1e6,
            'latency_mean_ms': timing['latency_wall_ms']['mean'],
            'latency_median_ms': timing['latency_wall_ms']['median'],
            'latency_p95_ms': timing['latency_wall_ms']['p95'],
            'peak_inference_VRAM_GiB': timing['peak_allocated_bytes'] / 2**30,
            **timing, **flops,
        }
        (directory / f'{stage}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        reports.append(report)
        write_summary(directory, reports)
        print(f'  {total_params / 1e6:.2f} M total | {flops["GFLOPs_including_BERT"]} GFLOPs | '
              f'{report["latency_mean_ms"]:.2f} ms', flush=True)
        if flops['GFLOPs_including_BERT'] is None:
            print(f'  Review FLOP coverage in {directory / f"{stage}.json"}', flush=True)
        del graph, model, bert
        gc.collect()
        torch.cuda.empty_cache()
    print(f'Saved: {directory / "table_xiii_a.csv"}', flush=True)


if __name__ == '__main__':
    main()
