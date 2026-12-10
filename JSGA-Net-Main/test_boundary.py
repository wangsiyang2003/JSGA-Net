import datetime
import hashlib
import os
from pathlib import Path
import random
import re
import time
import uuid

import cv2
import numpy as np
import torch
import torch.distributed as dist

from boundary_metrics import mask_metrics, boundary_width, bf_tolerance
from checkpoint_utils import load_checkpoint, select_ema_weights, validate_architecture
from eval_sampler import DistributedEvalSampler
from evaluation_data import EvaluationDataset, collate_evaluation
from evaluation_output import MetricTotals, SampleWriter, merge_sample_files, write_summary


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def prediction_masks(logits):
    return logits.detach().argmax(dim=1).to(torch.uint8).cpu().numpy()


def get_dataset(args):
    from test import get_dataset as original_get_dataset, get_transform
    return original_get_dataset(args.split, get_transform(args), args)[0]


def load_models(args, checkpoint, state, device):
    from bert.modeling_bert import BertModel
    from lib import segmentation
    model = segmentation.build_jsga_net(pretrained='', args=args)
    model.load_state_dict(state, strict=True)
    bert = BertModel.from_pretrained(args.ck_bert, output_attentions=True)
    bert.pooler = None
    bert_state = checkpoint['bert_model']
    if all(name.startswith('module.') for name in bert_state):
        bert_state = {name[len('module.'):]: value for name, value in bert_state.items()}
    bert.load_state_dict(bert_state, strict=True)
    return model.to(device).eval(), bert.to(device).eval()


def describe_experiment(model, args, bert):
    upsampler = model.cla_engine.edge_upsampler
    segmentation_parameters = sum(p.numel() for p in model.parameters())
    bert_parameters = sum(p.numel() for p in bert.parameters())
    weights = {'bce': 7, 'dice': 3, 'chief': 2, 'match': 2, 'prior': 2, 'cls': 2}
    if args.dataset == 'risbench':
        weights.update(bce=8, dice=2, chief=1)
    return {
        'experiment': 'full',
        'cross_attn_depth': args.cross_attn_depth,
        'seed': args.seed,
        'jsae_enabled': True,
        'spatial_prompt_and_prior_loss_enabled': True,
        'spatial_prompt_enabled': True,
        'epso_enabled': True,
        'upsampler': type(upsampler).__name__,
        'upsampler_inputs': 'coarse_mask,C1,projected_CLS',
        'upsampler_parameters': sum(p.numel() for p in upsampler.parameters()),
        'segmentation_parameters': segmentation_parameters,
        'bert_parameters': bert_parameters,
        'total_parameters': segmentation_parameters + bert_parameters,
        'loss_weights': weights,
        'ema_scope': 'segmentation_only_current_bert',
    }


def select_raw_weights(checkpoint):
    state = checkpoint.get('model')
    if not isinstance(state, dict) or not state:
        raise ValueError('Raw evaluation requires a nonempty model state_dict in the checkpoint.')
    if checkpoint.get('selection_weights') == 'ema' and all(
            checkpoint.get(key) is None for key in ('ema_model', 'model_ema', 'state_dict_ema')):
        raise ValueError('Checkpoint is marked EMA and has no separate Raw state.')
    if all(name.startswith('module.') for name in state):
        state = {name[len('module.'):]: value for name, value in state.items()}
    return state, 'model', 'explicit_raw_selection_model_key'


def create_run_directory(args, rank, weights_label='EMA'):
    status = [None, None]
    if rank == 0:
        name = args.run_name or datetime.datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]
        try:
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in ('.', '..'):
                raise ValueError('--run-name may contain only letters, digits, underscore, hyphen and period.')
            directory = Path(args.output_dir).resolve() / f'{args.dataset}_{args.split}_{weights_label}' / name
            directory.mkdir(parents=True, exist_ok=False)
            status[0] = str(directory)
        except Exception as error:
            status[1] = f'{type(error).__name__}: {error}'
    if dist.is_initialized():
        dist.broadcast_object_list(status, src=0)
    if status[1]:
        raise RuntimeError(status[1])
    return Path(status[0])


def evaluate_and_export(model, bert, loader, device, args, directory, weights_label='EMA'):
    rank = dist.get_rank() if dist.is_initialized() else 0
    totals = MetricTotals()
    writer = SampleWriter(directory, rank, args.save_masks)
    model.eval()
    bert.eval()
    start = time.perf_counter()
    try:
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                image, target, sentences, attention, metadata = batch
                image, sentences, attention = [tensor.to(device, non_blocking=True)
                                               for tensor in (image, sentences, attention)]
                if sentences.ndim == 3:
                    sentences, attention = sentences.squeeze(1), attention.squeeze(1)
                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                    text_outputs = bert(sentences, attention_mask=attention, output_attentions=True)
                    output, auxiliary = model(image, text_outputs[0].permute(0, 2, 1),
                                              l_mask=attention, bert_attentions=text_outputs[-1])
                predictions = prediction_masks(output)
                targets = target.detach().cpu().numpy()
                del output, auxiliary, text_outputs
                for pred, gt, sample in zip(predictions, targets, metadata):
                    result = mask_metrics(pred, gt, args.boundary_ratio, args.bf_ratio, args.bf_pixels)
                    totals.update(result)
                    writer.write(sample, result, pred, gt)
                if rank == 0 and (batch_index % args.print_freq == 0 or batch_index + 1 == len(loader)):
                    print(f'{weights_label} evaluation [{batch_index + 1}/{len(loader)} batches on rank 0]')
    finally:
        writer.close()
    values = torch.tensor(totals.values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    totals.values = values.cpu().numpy()
    return totals.summary(), time.perf_counter() - start


def metric_protocol(args):
    return {
        'input_and_gt_size': [args.img_size, args.img_size],
        'image_resize': 'original transforms.Resize; GT nearest-neighbor',
        'prediction': 'two-class argmax on model device, uint8 CPU transfer; no postprocessing or mask resizing',
        'region_empty_union_iou': 0.0,
        'Pr_comparison': 'sample IoU >= threshold (same as original code)',
        'BoundaryIoU': {
            'definition': 'intersection/union of inner boundary bands; no min with region IoU',
            'band': '3x3 square erosion, zero padded image frame',
            'ratio_of_image_diagonal': args.boundary_ratio,
            'width_pixels': boundary_width((args.img_size, args.img_size), args.boundary_ratio),
            'rounding': 'max(1, round(ratio * hypot(H, W)))', 'empty_union_value': 1.0,
            'source': 'https://github.com/bowenc0221/boundary-iou-api',
        },
        'BoundaryF': {
            'contour': 'DAVIS seg2bmap E/S/SE transitions; excludes outer image frame',
            'matching': 'exact Euclidean distance <= tolerance (disk matching)',
            'tolerance_ratio': args.bf_ratio if args.bf_pixels is None else None,
            'tolerance_pixels': bf_tolerance((args.img_size, args.img_size), args.bf_ratio, args.bf_pixels),
            'rounding': 'ceil(ratio * hypot(H, W)) unless --bf-pixels is supplied',
            'empty_contours': 'DAVIS: both empty F=1; only one empty F=0',
            'source': 'https://github.com/fperazzi/davis/blob/main/python/lib/davis/measures/f_boundary.py',
        },
        'averaging': 'mIoU/BoundaryIoU/BoundaryF are sample means; oIoU sums intersections/unions',
        'per_sample_units': 'fractions [0,1]; areas in evaluated-image pixels',
        'summary_units': 'percent [0,100]',
        'rrsisd_expressions': args.rrsisd_expressions,
        'seed': args.eval_seed, 'sampler': 'sequential or distributed strided without padding',
        'precision': 'CUDA AMP float16; CPU float32',
        'mask_png': '0 background, 255 foreground; evaluation resolution; lossless PNG compression level 1',
    }


def main(args):
    if args.eval_weights not in ('auto', 'ema', 'raw'):
        raise ValueError('Pass --eval-weights raw or ema for one evaluation; auto uses EMA.')
    weights_label = 'RAW' if args.eval_weights == 'raw' else 'EMA'
    if args.split not in ('val', 'test'):
        raise ValueError('Boundary evidence export supports --split val or test.')
    if args.eval_batch_size < 1 or args.print_freq < 1 or args.metric_threads < 1 or args.workers < 0:
        raise ValueError('Batch size, print frequency and metric threads must be positive; workers >= 0.')
    if not args.resume:
        raise ValueError('Pass the existing checkpoint with --resume PATH.')
    protocol = metric_protocol(args)
    checkpoint = load_checkpoint(args.resume)
    select_weights = select_raw_weights if weights_label == 'RAW' else select_ema_weights
    state, weight_key, provenance = select_weights(checkpoint)
    if 'bert_model' not in checkpoint:
        raise ValueError('Checkpoint must include its paired fine-tuned bert_model weights.')
    validate_architecture(checkpoint, args)

    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if world_size > 1 or 'LOCAL_RANK' in os.environ:
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        device = torch.device(args.device)
    owns_group = world_size > 1 and not dist.is_initialized()
    if owns_group:
        dist.init_process_group(backend='nccl')
    rank = dist.get_rank() if dist.is_initialized() else 0
    actual_world_size = dist.get_world_size() if dist.is_initialized() else 1
    try:
        random.seed(args.eval_seed)
        np.random.seed(args.eval_seed)
        torch.manual_seed(args.eval_seed)
        torch.backends.cudnn.benchmark = False
        cv2.setNumThreads(args.metric_threads)
        dataset = EvaluationDataset(get_dataset(args), args.dataset, args.rrsisd_expressions)
        if not len(dataset):
            raise ValueError(f'{args.dataset}/{args.split} contains no samples.')
        sampler = (DistributedEvalSampler(dataset) if dist.is_initialized()
                   else torch.utils.data.SequentialSampler(dataset))
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.eval_batch_size, sampler=sampler,
                                            num_workers=args.workers, pin_memory=device.type == 'cuda',
                                            collate_fn=collate_evaluation, worker_init_fn=seed_worker,
                                            generator=torch.Generator().manual_seed(args.eval_seed))
        model, bert = load_models(args, checkpoint, state, device)
        metadata = {
            'experiment_config': describe_experiment(model, args, bert),
            'dataset': args.dataset, 'split': args.split, 'weights': weights_label,
            'checkpoint_path': str(Path(args.resume).resolve()),
            'checkpoint_weight_key': weight_key, 'checkpoint_epoch': checkpoint.get('epoch'),
            'bert_weight_key': 'bert_model', 'cross_attn_depth': args.cross_attn_depth,
            'data_root': str(Path(args.refer_data_root).resolve()), 'protocol': protocol,
            'base_dataset_count': len(dataset.dataset), 'evaluation_count': len(dataset),
            'refs_with_multiple_expressions': dataset.multi_expression_refs,
            'world_size': actual_world_size, 'batch_size_per_gpu': args.eval_batch_size,
            'torch_version': str(torch.__version__), 'opencv_version': cv2.__version__,
            'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ('boundary_metrics.py', 'evaluation_data.py', 'evaluation_output.py', 'test_boundary.py')},
        }
        if weights_label == 'EMA':
            metadata.update(ema_provenance=provenance, ema_decay=checkpoint.get('ema_decay'))
        else:
            metadata['raw_provenance'] = provenance
        del checkpoint, state
        directory = create_run_directory(args, rank, weights_label)
        if rank == 0:
            print(f'{weights_label} weights: {weight_key}; dataset={args.dataset}; samples={len(dataset)}')
            print(f'Input/GT size: {args.img_size}; BoundaryIoU width={protocol["BoundaryIoU"]["width_pixels"]} px; '
                  f'BF tolerance={protocol["BoundaryF"]["tolerance_pixels"]} px')
            print(f'Output directory: {directory}')
        summary, elapsed = evaluate_and_export(model, bert, loader, device, args, directory, weights_label)
        status = [None]
        if rank == 0:
            try:
                if summary['counts']['samples'] != len(dataset):
                    raise ValueError('Reduced sample count does not match evaluation dataset length.')
                merge_sample_files(directory, actual_world_size, len(dataset))
                summary.update(metadata, export_wall_seconds=elapsed,
                               timing_note='includes inference, CPU metrics and mask/CSV writes; not inference latency',
                               completed_at=datetime.datetime.now().astimezone().isoformat())
                write_summary(directory, summary)
                print((directory / 'summary.txt').read_text(encoding='utf-8'))
                print(f'Saved: {directory / "per_sample.csv"}')
            except Exception as error:
                status[0] = f'{type(error).__name__}: {error}'
        if dist.is_initialized():
            dist.broadcast_object_list(status, src=0)
        if status[0]:
            raise RuntimeError(status[0])
        return directory
    finally:
        if owns_group:
            dist.destroy_process_group()


if __name__ == '__main__':
    from args import get_parser
    parser = get_parser()
    parser.set_defaults(eval_weights='ema')
    main(parser.parse_args())
