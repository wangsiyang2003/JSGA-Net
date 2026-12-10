import datetime
from pathlib import Path
import os
import time
import torch
import torch.utils.data
import random
import transforms as T
import utils
import numpy as np
from bert.modeling_bert import BertModel
from lib import segmentation
from loss.loss import Loss
from ema import ModelEMA, optimizer_step_with_ema
from checkpoint_utils import (load_checkpoint, restore_training, save_ema_checkpoint,
                              validate_architecture)
from eval_sampler import DistributedEvalSampler

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def seed_everything(seed=2401):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_dataset(image_set, transform, args):
    if args.dataset == "rrsisd":
        from data.rrsisd_refer_bert import ReferDataset
    elif args.dataset == "refsegrs":
        from data.refsegrs_refer_bert import ReferDataset
    else:
        from data.risbench_refer_bert import ReferDataset
    ds = ReferDataset(args, split=image_set, image_transforms=transform, target_transforms=None)
    return ds, 2


def IoU(pred, gt):
    pred = pred.argmax(1)
    intersection = torch.sum(torch.mul(pred, gt))
    union = torch.sum(torch.add(pred, gt)) - intersection
    iou = float(intersection) / float(union) if intersection != 0 and union != 0 else 0
    return iou, intersection, union


def get_transform(args):
    return T.Compose([
        T.Resize(args.img_size, args.img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def build_segmentation_loss(args, *, prior_weight=2.0, overrides=None):
    options = {}
    if args.dataset == 'risbench':
        options.update(bce_weight=8.0, dice_weight=2.0, chief_weight=1.0)
    if overrides is not None:
        options.update(overrides)
    if args.query_contrast_weight is not None:
        options.update(chief_weight=args.query_contrast_weight, match_weight=args.query_contrast_weight)
    if args.query_class_weight is not None:
        options['cls_weight'] = args.query_class_weight
    if args.prior_weight is not None:
        prior_weight = args.prior_weight
    return Loss(prior_weight=prior_weight, **options)


def build_ablation_loss(args):
    from experiments import LOSS_ABLATIONS, prior_loss_weight
    from transfer_models import TRANSFER_EXPERIMENTS

    if args.experiment in TRANSFER_EXPERIMENTS:
        from transfer_models.model import transfer_mask_loss

        def criterion(output, target, _auxiliary):
            return transfer_mask_loss(output, target)

        return criterion

    return build_segmentation_loss(args, prior_weight=prior_loss_weight(args.experiment),
                                   overrides=LOSS_ABLATIONS.get(args.experiment))


def evaluate(model, data_loader, bert_model, local_rank, *, fp16=True):
    model.eval()
    bert_model.eval()

    is_distributed = dist.is_initialized()

    if local_rank == 0:
        metric_logger = utils.MetricLogger(delimiter="  ")
        header = "Test: "
        data_iterator = metric_logger.log_every(data_loader, 100, header)
    else:
        data_iterator = data_loader

    total_its, cum_I, cum_U = 0, 0, 0
    eval_seg_iou_list = [.5, .6, .7, .8, .9]
    seg_correct = np.zeros(len(eval_seg_iou_list), dtype=np.int32)
    seg_total = 0
    sum_IoU = 0.0

    with torch.no_grad():
        for data in data_iterator:
            total_its += 1
            image, target, sentences, attentions, _ = data
            image, target, sentences, attentions = [x.cuda(non_blocking=True) for x in
                                                    [image, target, sentences, attentions]]
            sentences, attentions = sentences.squeeze(1), attentions.squeeze(1)

            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=fp16):
                outputs = bert_model(sentences, attention_mask=attentions, output_attentions=True)
                last_hidden_states = outputs[0]
                embedding = last_hidden_states.permute(0, 2, 1)
                bert_attentions = outputs[-1]
                output, _ = model(image, embedding, l_mask=attentions, bert_attentions=bert_attentions)

            iou, I, U = IoU(output, target)

            sum_IoU += iou
            cum_I += I
            cum_U += U

            for n_eval_iou, eval_seg_iou in enumerate(eval_seg_iou_list):
                seg_correct[n_eval_iou] += (iou >= eval_seg_iou)
            seg_total += 1

    local_stats = torch.tensor(
        [cum_I, cum_U, seg_total, sum_IoU] + list(seg_correct),
        dtype=torch.float64,
        device='cuda'
    )

    if is_distributed:
        dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)

    global_cum_I = local_stats[0].item()
    global_cum_U = local_stats[1].item()
    global_seg_total = local_stats[2].item()
    global_sum_IoU = local_stats[3].item()
    global_seg_correct = local_stats[4:].cpu().numpy()

    if local_rank == 0:
        mIoU = global_sum_IoU / global_seg_total if global_seg_total > 0 else 0.0
        overallIoU = global_cum_I * 1.0 / global_cum_U if global_cum_U > 0 else 0.0

        results_str = f'Final results:\nMean IoU: {mIoU * 100:.2f}\nOverall IoU: {overallIoU * 100:.2f}\n'
        for n_eval_iou, eval_seg_iou in enumerate(eval_seg_iou_list):
            precision = global_seg_correct[n_eval_iou] * 100. / global_seg_total if global_seg_total else 0.0
            results_str += f'Prec@{eval_seg_iou}: {precision:.2f}  '

        print(results_str + '\n')

        return 100 * mIoU, 100 * overallIoU, results_str
    else:
        return 0.0, 0.0, ""


def train_one_epoch(model, criterion, optimizer, data_loader, lr_scheduler, epoch, print_freq, bert_model, scaler,
                    local_rank, model_ema, *, step_on_overflow=False):
    model.train()
    bert_model.train()

    metric_logger = None
    if local_rank == 0:
        metric_logger = utils.MetricLogger(delimiter="  ")
        metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value}'))
        header = f'Epoch: [{epoch}]'
        data_iterator = metric_logger.log_every(data_loader, print_freq, header)
    else:
        data_iterator = data_loader

    for data in data_iterator:
        image, target, sentences, attentions, _ = data
        image, target, sentences, attentions = [x.cuda(non_blocking=True) for x in
                                                [image, target, sentences, attentions]]
        sentences, attentions = sentences.squeeze(1), attentions.squeeze(1)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda', dtype=torch.float16):
            outputs = bert_model(sentences, attention_mask=attentions, output_attentions=True)
            last_hidden_states = outputs[0]
            embedding = last_hidden_states.permute(0, 2, 1)
            bert_attentions = outputs[-1]

            output, multi_masks_up = model(image, embedding, l_mask=attentions, bert_attentions=bert_attentions)
            loss = criterion(output, target, multi_masks_up)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
        torch.nn.utils.clip_grad_norm_(bert_model.parameters(), max_norm=0.1)

        optimizer_step_with_ema(scaler, optimizer, lr_scheduler, model, model_ema,
                                step_on_overflow=step_on_overflow)

        if local_rank == 0:
            metric_logger.update(loss=loss.item(), lr=optimizer.param_groups[0]["lr"])


def build_optimizer(model, bert_model, args):
    if (args.dataset == 'risbench'):
        backbone, remaining = [], []
        for name, param in model.named_parameters():
            if param.requires_grad:
                (backbone if 'backbone' in name else remaining).append(param)
        bert = [param for param in bert_model.parameters() if param.requires_grad]
        groups = [
            {'params': backbone + bert, 'lr': args.lr * 0.1},
            {'params': remaining, 'lr': args.lr},
        ]
        return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay, amsgrad=args.amsgrad)

    backbone_params = []
    decoder_params = []
    modulator_params = []
    scratch_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(p)
        elif "decoder" in name:
            decoder_params.append(p)
        elif any(key in name for key in [
            "language_modulator", "cla_engine", "text_proj",
            "ln_text", "spatial_prompt_projs", "spatial_prompt_scales",
            "query_exciter"
        ]):
            modulator_params.append(p)
        else:
            scratch_params.append(p)

    bert_params = [p for p in bert_model.parameters() if p.requires_grad]

    base_lr = args.lr
    params_to_optimize = [
        {'params': backbone_params, 'lr': base_lr * 0.4},
        {'params': bert_params, 'lr': base_lr * 0.2},
        {'params': decoder_params, 'lr': base_lr * 1.0},
        {'params': modulator_params, 'lr': base_lr * 2.0},
        {'params': scratch_params, 'lr': base_lr * 1.0}
    ]

    return torch.optim.AdamW(params_to_optimize, weight_decay=args.weight_decay, amsgrad=args.amsgrad)


def train(args, experiment_criterion):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    is_distributed = world_size > 1

    if is_distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
    elif 'LOCAL_RANK' in os.environ:
        torch.cuda.set_device(local_rank)
    seed_everything(seed=getattr(args, 'seed', 2401))
    rank = dist.get_rank() if is_distributed else 0

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)

    dataset, _ = get_dataset("train", get_transform(args=args), args=args)
    val_dataset, _ = get_dataset("val", get_transform(args=args), args=args)

    if is_distributed:
        train_sampler = DistributedSampler(dataset, shuffle=True)
        val_sampler = (DistributedSampler(val_dataset, shuffle=False) if (args.dataset == 'risbench')
                        else DistributedEvalSampler(val_dataset))
    else:
        train_sampler = torch.utils.data.RandomSampler(dataset)
        val_sampler = torch.utils.data.SequentialSampler(val_dataset)

    data_loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, sampler=train_sampler,
                                              num_workers=args.workers, pin_memory=args.pin_mem, drop_last=True)

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, sampler=val_sampler,
                                                   num_workers=args.workers)

    model = segmentation.build_jsga_net(pretrained='', args=args).cuda()
    model_class = BertModel

    bert_model = model_class.from_pretrained(args.ck_bert, output_attentions=True)
    bert_model.pooler = None
    bert_model.cuda()

    if is_distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        model._set_static_graph()
        bert_model = DDP(bert_model, device_ids=[local_rank], find_unused_parameters=True)
        bert_model._set_static_graph()
        model_without_ddp = model.module
        bert_without_ddp = bert_model.module

    else:
        model_without_ddp = model
        bert_without_ddp = bert_model

    optimizer = build_optimizer(model_without_ddp, bert_without_ddp, args)

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda x: (1 - x / (len(data_loader) * args.epochs)) ** 0.9
    )

    scaler = torch.amp.GradScaler('cuda')

    resume_epoch = -1
    best_score = -1.0
    model_ema = ModelEMA(model_without_ddp, decay=args.ema_decay, floating_only=(args.dataset == 'risbench'))
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        validate_architecture(checkpoint, args)
        resume_epoch = restore_training(checkpoint, model_without_ddp, bert_without_ddp,
                                        optimizer, lr_scheduler, scaler, model_ema)
        del checkpoint

    directory = Path(args.output_dir)
    path = directory / f'model_best_mIoU_EMA_{args.model_id}.pth'
    start_time = time.time()

    for epoch in range(max(0, resume_epoch + 1), args.epochs):
        if is_distributed:
            train_sampler.set_epoch(epoch)

        train_one_epoch(model, experiment_criterion, optimizer, data_loader, lr_scheduler, epoch, args.print_freq, bert_model,
                        scaler, rank, model_ema, step_on_overflow=(args.dataset == 'risbench'))

        fp16_validation = not (args.dataset == 'risbench')
        evaluate(model_without_ddp, val_loader, bert_without_ddp, rank, fp16=fp16_validation)
        mIoU, oIoU, _ = evaluate(model_ema.module, val_loader, bert_without_ddp,
                                rank, fp16=fp16_validation)
        if rank == 0 and mIoU > best_score:
            save_ema_checkpoint(model_ema, bert_without_ddp, path)
            best_score = mIoU
            print(f'Epoch {epoch} | Best EMA val mIoU/oIoU: {mIoU:.2f}/{oIoU:.2f} | {path}')

    if rank == 0:
        total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
        print('Training time {}'.format(total_time_str))

    if is_distributed:
        dist.destroy_process_group()


def main():
    from args import get_parser, is_ablation

    parser = get_parser()
    args = parser.parse_args()
    if not is_ablation(args.experiment, args.cross_attn_depth, vars(args)):
        parser.error('Use the main experiment project for the unmodified full-model configuration.')
    train(args, build_ablation_loss(args))


if __name__ == '__main__':
    main()
