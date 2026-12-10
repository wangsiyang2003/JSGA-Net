import argparse
from collections import Counter
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
TEXT = 'the small building on the left side of the image'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('rsrefseg2', 'rs2sam2'))
    parser.add_argument('--precision', choices=('fp16', 'bf16', 'fp32'), default='fp16')
    parser.add_argument('--sam-checkpoint', type=Path, help='Local SAM2.1 Hiera Large .pt for RSRefSeg 2')
    parser.add_argument('--siglip-dir', type=Path, help='Local SigLIP2 SO400M patch16/512 snapshot for RSRefSeg 2')
    parser.add_argument('--checkpoint', type=Path, help='Full RSRefSeg 2 task checkpoint. Can be loaded directly using the included model config.')
    parser.add_argument('--model-dir', type=Path, help='Local official RS2-SAM2 merged HF folder')
    parser.add_argument('--architecture-only', action='store_true', help='Build the official architecture without task checkpoint weights')
    parser.add_argument('--image', type=Path, help='Source RGB image. Omit to use a deterministic 512×512 synthetic image.')
    parser.add_argument('--text', default=TEXT)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--profile-flops', action='store_true', help='Count dense FLOPs in a separate forward after timing')
    parser.add_argument('--flops-only', action='store_true', help='Count dense FLOPs and skip latency measurement')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results')
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.repeats < 1:
        parser.error('--warmup and --repeats must both be positive')
    if not args.text.strip():
        parser.error('--text must be nonempty')
    for name in ('sam_checkpoint', 'siglip_dir', 'checkpoint', 'model_dir', 'image', 'output_dir'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    for name in ('image', 'checkpoint'):
        value = getattr(args, name)
        if value is not None and not value.is_file():
            parser.error(f'--{name}: file does not exist: {value}')
    if args.method == 'rsrefseg2':
        if args.model_dir:
            parser.error('--model-dir is an RS2-SAM2 option')
        if args.architecture_only and args.checkpoint:
            parser.error('choose --architecture-only or --checkpoint')
        args.from_config = args.architecture_only or (args.checkpoint is not None and args.siglip_dir is None)
        if not args.from_config and args.sam_checkpoint is None:
            parser.error('--sam-checkpoint must point to your sam2.1_hiera_large.pt')
        if args.sam_checkpoint and not args.sam_checkpoint.is_file():
            parser.error(f'SAM checkpoint missing: {args.sam_checkpoint}')
        if args.from_config and args.siglip_dir is None:
            args.siglip_dir = ROOT / 'assets' / 'siglip2_metadata'
        if args.siglip_dir is None or not (args.siglip_dir / 'config.json').is_file():
            parser.error('--siglip-dir must point to a local SigLIP2 snapshot directory')
        siglip_config = json.loads((args.siglip_dir / 'config.json').read_text(encoding='utf-8'))
        vision_config = siglip_config.get('vision_config', {})
        geometry = tuple(vision_config.get(key) for key in ('image_size', 'hidden_size', 'num_hidden_layers'))
        if geometry != (512, 1152, 27):
            parser.error('RSRefSeg 2 uses SigLIP2 SO400M patch16-512; use the matching snapshot or the included config')
        has_siglip_weights = any(args.siglip_dir.glob('*.safetensors')) or any(args.siglip_dir.glob('pytorch_model*.bin'))
        if not args.from_config and not has_siglip_weights:
            parser.error('--siglip-dir is missing the model weights')
    else:
        if args.sam_checkpoint or args.siglip_dir or args.checkpoint:
            parser.error('--sam-checkpoint, --siglip-dir and --checkpoint are RSRefSeg 2 options')
        if args.model_dir is None:
            if not args.architecture_only:
                parser.error('pass --model-dir for a trained run or --architecture-only for an untrained timing run')
            args.model_dir = ROOT / 'assets' / 'rs2sam2_refseg_metadata'
        required = ['config.json', 'sentencepiece.bpe.model', 'tokenizer_config.json']
        if not args.architecture_only:
            required.append('model.safetensors')
        for name in required:
            file = args.model_dir / name
            if not file.is_file() or file.stat().st_size < 200:
                parser.error(f'missing or incomplete model file: {file}')
        if not args.architecture_only and (args.model_dir / 'model.safetensors').stat().st_size < 1_000_000_000:
            parser.error('RS2-SAM2 merged weights appear incomplete')
    return args


def rgb_tensor(image, size, *, normalize, bicubic=False):
    import numpy as np
    from PIL import Image
    import torch

    interpolation = Image.Resampling.BICUBIC if bicubic else Image.Resampling.BILINEAR
    pixels = np.array(image.resize((size, size), interpolation), copy=True)
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float()[None] / 255
    if normalize:
        mean = tensor.new_tensor([.485, .456, .406])[None, :, None, None]
        std = tensor.new_tensor([.229, .224, .225])[None, :, None, None]
        tensor = (tensor - mean) / std
    return tensor.cuda()


def rsrefseg2(args, image):
    from unittest.mock import patch

    import torch
    from sam2 import build_sam as sam_builder
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmseg.registry import MODELS
    from mmseg.structures import SegDataSample
    from mmseg.utils import register_all_modules
    from transformers import AutoConfig, AutoModel
    import refseg

    def local_sam(model_id, cache_dir=None):
        if model_id != 'facebook/sam2.1-hiera-large':
            raise ValueError(f'Wrong SAM family for this checkpoint: {model_id}')
        config, _ = sam_builder.HF_MODEL_ID_TO_FILENAMES[model_id]
        return config, str(args.sam_checkpoint) if args.sam_checkpoint else None

    sam_builder._hf_download = local_sam
    cfg = Config.fromfile('configs_RSRefSeg2/refsegrs_infer.py')
    cfg.model.backbone.cache_dir = None
    for encoder in (cfg.model.clip_vision_encoder, cfg.model.clip_text_encoder):
        encoder.model_name_or_path = str(args.siglip_dir)
        encoder.cache_dir = None
    register_all_modules(init_default_scope=False)
    init_default_scope(cfg.get('default_scope', 'mmseg'))
    if args.from_config:
        siglip = AutoModel.from_config(AutoConfig.from_pretrained(args.siglip_dir, local_files_only=True))
        with patch.object(AutoModel, 'from_pretrained', return_value=siglip):
            model = MODELS.build(cfg.model)
        del siglip
        weights_label = 'random SigLIP2 and task weights; ' + ('pretrained SAM2.1' if args.sam_checkpoint else 'random SAM2.1')
    else:
        model = MODELS.build(cfg.model)
        weights_label = 'pretrained SAM2.1 and SigLIP2; random task-specific weights'
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        weights = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
        model.load_state_dict({key.removeprefix('module.'): value for key, value in weights.items()}, strict=True)
        del checkpoint, weights
        weights_label = 'supplied full checkpoint'
    model = model.cuda().eval()
    pixels = rgb_tensor(image, 1024, normalize=False)
    sample = SegDataSample(metainfo=dict(text=args.text, ori_shape=(image.height, image.width),
                                      img_shape=(1024, 1024), pad_shape=(1024, 1024),
                                      padding_size=[0, 0, 0, 0]))

    def predict(check=False):
        result = model(pixels, [sample.clone()], mode='predict')[0]
        if check and not torch.isfinite(result.seg_logits.data).all().item():
            raise RuntimeError('RSRefSeg 2 produced nonfinite scores in the requested precision')
        return result.pred_sem_seg.data

    return model, predict, dict(
        native_input_shapes=[list(pixels.shape)],
        siglip_internal_size=dict(model.clip_vision_encoder.processor.size),
        weights=weights_label,
        task_checkpoint=str(args.checkpoint) if args.checkpoint else None,
        task_checkpoint_verified=args.checkpoint is not None,
        timing_scope='Native tokenization, SigLIP2/SAM2/prompt/decoder and prediction postprocessing; image resize to SAM grid and GPU transfer excluded')


def rs2sam2(args, image):
    from unittest.mock import patch

    import torch
    from args import get_parser
    from lib.referformer import ReferFormer, build, EvfConfig, EvfSamModel, AutoTokenizer

    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    if args.architecture_only:
        config = EvfConfig.from_pretrained(str(args.model_dir), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), use_fast=False,
                                                  padding_side='right', local_files_only=True)
        tokenizer.pad_token = tokenizer.unk_token
        tokenizer.add_tokens('[SEG]')
        model = ReferFormer(EvfSamModel(config), tokenizer, inference=True, precision='fp32')
    else:
        native_args = get_parser().parse_args([])
        native_args.inference = True
        native_args.get_pretrain = False
        native_args.version = str(args.model_dir)
        native_args.precision = 'fp32'
        load_pretrained = EvfSamModel.from_pretrained

        def load_checked(*positional, **kwargs):
            evf_model, loading = load_pretrained(*positional, **kwargs, local_files_only=True,
                                                 use_safetensors=True, output_loading_info=True)
            problems = {key: loading[key] for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')
                        if loading.get(key)}
            if problems:
                counts = ', '.join(f'{key}={len(entries)}' for key, entries in problems.items())
                examples = {key: entries[:4] for key, entries in problems.items()}
                raise RuntimeError(f'RS2-SAM2 checkpoint did not match the official model ({counts}): {examples}')
            return evf_model

        with patch.object(EvfSamModel, 'from_pretrained', side_effect=load_checked):
            model = build(native_args)
    model = model.cuda().eval()
    sam_image = rgb_tensor(image, 1024, normalize=True)
    beit_image = rgb_tensor(image, 224, normalize=True, bicubic=True)

    def predict(check=False):
        scores, _ = model(sam_image, beit_image, None, [args.text])
        if check and not torch.isfinite(scores).all().item():
            raise RuntimeError('RS2-SAM2 produced nonfinite scores in the requested precision')
        return scores.argmax(1)

    return model, predict, dict(
        native_input_shapes=[list(sam_image.shape), list(beit_image.shape)],
        weights='random initialization of official architecture' if args.architecture_only else 'official merged Hugging Face checkpoint',
        task_checkpoint=None if args.architecture_only else str(args.model_dir / 'model.safetensors'),
        task_checkpoint_verified=not args.architecture_only,
        timing_scope='Native tokenization, BEiT3/SAM2/prompt/decoder and argmax; image resize and GPU transfer excluded')


def measure(torch, predict, dtype, warmup, repeats):
    import numpy as np

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        for iteration in range(warmup):
            with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                result = predict(check=iteration == 0)
            if not isinstance(result, torch.Tensor) or result.ndim < 2 or not result.numel():
                raise RuntimeError('The official model did not produce a final segmentation mask')
            shape = list(result.shape)
            del result
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        wall_ms, cuda_ms = [], []
        for _ in range(repeats):
            begin = perf_counter()
            start.record()
            with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                result = predict()
            end.record()
            end.synchronize()
            wall_ms.append(1000 * (perf_counter() - begin))
            cuda_ms.append(start.elapsed_time(end))
            del result
    return dict(latency_wall_ms=dict(mean=float(np.mean(wall_ms)), median=float(np.median(wall_ms)),
                                     p95=float(np.percentile(wall_ms, 95)), std=float(np.std(wall_ms))),
                gpu_event_ms_mean=float(np.mean(cuda_ms)), latency_wall_ms_samples=wall_ms,
                output_shape=shape, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def main(args):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_LAUNCH_BLOCKING='0')
    import numpy as np
    from PIL import Image
    import torch
    from sam_native_imports import sam_import_scope

    if not torch.cuda.is_available():
        raise RuntimeError('Run this benchmark in a CUDA-enabled Python environment on the GPU server')
    if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('This CUDA environment does not support BF16')
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[args.precision]
    torch.manual_seed(2401)
    repo = ROOT / 'official' / ('RSRefSeg2' if args.method == 'rsrefseg2' else 'RS2-SAM2')
    provenance = json.loads((repo / 'SOURCE_PROVENANCE.json').read_text(encoding='utf-8'))
    if args.image:
        with Image.open(args.image) as source:
            image = source.convert('RGB')
    else:
        rng = np.random.default_rng(2401)
        image = Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8))
    os.chdir(repo)
    sys.argv = [sys.argv[0]]
    torch.backends.cudnn.benchmark = False
    print(f'Loading {args.method} with {args.precision.upper()} inference', flush=True)
    with sam_import_scope(repo, args.method):
        builder = rsrefseg2 if args.method == 'rsrefseg2' else rs2sam2
        try:
            model, predict, metadata = builder(args, image)
        except ModuleNotFoundError as error:
            install = ROOT / 'install_env.py'
            python = ROOT / '.venvs' / args.method / 'bin' / 'python'
            raise SystemExit(
                f'Missing module {error.name!r} in {sys.executable}.\n'
                f'Install the isolated environment: python "{install}" {args.method} '
                '--wheels /path/to/offline_sam_assets/wheels\n'
                f'Then rerun the benchmark with "{python}".'
            ) from error
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        parameter_dtypes = Counter()
        for parameter in model.parameters():
            parameter_dtypes[str(parameter.dtype)] += parameter.numel()
        report = dict(method=args.method, commit=provenance['commit'], repository=provenance['repository'],
                      precision=args.precision, autocast=args.precision != 'fp32',
                      parameter_storage_dtype_counts=dict(parameter_dtypes),
                      parameters_total=sum(parameter_dtypes.values()),
                      batch_size=1, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                      cuda_build=torch.version.cuda, input_image=str(args.image) if args.image else 'fixed synthetic image',
                      source_hw=[image.height, image.width], text=args.text,
                      warmup=1 if args.flops_only else args.warmup,
                      repeats=0 if args.flops_only else args.repeats, **metadata)
        report['package_versions'] = {}
        for package in ('torchvision', 'transformers', 'mmcv', 'mmengine', 'torchscale'):
            try:
                report['package_versions'][package] = version(package)
            except PackageNotFoundError:
                pass
        if not args.flops_only:
            print(f'Warming up {args.warmup} calls and timing {args.repeats} calls', flush=True)
            report.update(measure(torch, predict, dtype, args.warmup, args.repeats))
        report['GFLOPs_total'] = None
        if args.profile_flops or args.flops_only:
            from q7_flops import profile_forward

            print('Counting dense forward FLOPs', flush=True)
            try:
                report.update(profile_forward(predict, dtype))
            except RuntimeError as error:
                if args.flops_only:
                    raise
                report['flops_profile_error'] = str(error)
    mode = '_flops' if args.flops_only else ''
    directory = args.output_dir / f'{args.method}_{args.precision}{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    directory.mkdir(parents=True)
    path = directory / 'benchmark.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key not in ('latency_wall_ms_samples', 'flops_excluded_ops')},
                     ensure_ascii=False, indent=2))
    print(f'Saved: {path}')


if __name__ == '__main__':
    main(parse_args())
