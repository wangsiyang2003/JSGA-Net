import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from benchmark_sam import ROOT, TEXT
from q7_flops import profile_forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--repo', type=Path)
    parser.add_argument('--bert-path', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--text', default=TEXT)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results' / 'lscf_flops')
    args = parser.parse_args()
    args.project = args.project.expanduser().resolve()
    if not (args.project / 'benchmark_inference.py').is_file():
        parser.error('--project must point to the experiment package root with the working LSCF benchmark')
    args.repo = args.repo or args.project / 'external_models' / 'LSCF'
    args.bert_path = args.bert_path or args.project / 'bert-base-uncased'
    args.checkpoint = args.checkpoint or ''
    args.image = args.image or ''
    args.method = 'lscf'
    args.config = 'configs/refsegrs.yaml'
    args.version = args.overrides = ''
    args.size, args.native_size, args.tokens, args.seed = 512, 1024, 20, 2401
    args.warmup, args.repeats, args.profile_flops = 1, 0, True
    sys.path.insert(0, str(args.project))
    import benchmark_inference

    def measure_flops(model, warmup, repeats, profile):
        print('Counting dense forward FLOPs, including MMCV CARAFE', flush=True)
        return profile_forward(model, torch.float16, lscf_model=model)

    with patch.object(benchmark_inference, 'measure', measure_flops):
        benchmark_inference.main(args)


if __name__ == '__main__':
    main()
