import datetime
import os
from pathlib import Path
import time
import torch
import torch.utils.data
import wandb
import cv2
import random
import transforms as T
import utils
import numpy as np
import deepspeed
import gc
from loss.loss import Loss
from lib.referformer import build as build_model


def collate_fn(batch):
    return batch

def seed_everything(seed=2401):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_dataset(image_set, transform,transform_evf, args):
    from data.dataset_refer_bert import ReferDataset
    from data.refsegrs_refer_bert import ReferDataset as rsdataset
    if args.dataset == 'rrsisd':
        ds = ReferDataset(args,
                          split=image_set,
                          image_transforms=transform,
                          image_transforms_evf=transform_evf,
                          target_transforms=None
                          )
    else:
        ds = rsdataset(args,
                          split=image_set,
                          image_transforms=transform,
                          image_transforms_evf=transform_evf,
                          target_transforms=None
                          )
    num_classes = 2

    return ds, num_classes


def IoU(pred, gt):
    pred = pred.argmax(1)

    intersection = torch.sum(torch.mul(pred, gt))
    union = torch.sum(torch.add(pred, gt)) - intersection

    if intersection == 0 or union == 0:
        iou = 0
    else:
        iou = float(intersection) / float(union)
    return iou, intersection, union


def get_transform(args):
    transforms = [
                  T.Resize(1024, 1024),
                  T.ToTensor(),
                  T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                  ]
    return T.Compose(transforms)

def get_transform_evf(args):
    transforms = [
                  T.Resize(224, 224),
                  T.ToTensor(),
                  T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                  ]
    return T.Compose(transforms)


def criterion(input, target,text, weight=0.1):
    return Loss(weight=weight)(input, target,text)


def evaluate(model, data_loader, epoch):
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Test: "
    total_its = 0
    acc_ious = 0

    cum_I, cum_U = 0, 0
    eval_seg_iou_list = [.5, .6, .7, .8, .9]
    seg_correct = np.zeros(len(eval_seg_iou_list), dtype=np.int32)
    seg_total = 0
    mean_IoU = []
    total_loss = 0

    with torch.no_grad():
        for data in metric_logger.log_every(data_loader, 100, header):
            total_its += 1
            img, img_evf, target, cap = data
            img, img_evf, target = img.cuda(non_blocking=True), \
                img_evf.cuda(non_blocking=True), \
                target.cuda(non_blocking=True)
            img_device = img.device



            output,text = model(img, img_evf, target, cap)
            iou, I, U = IoU(output, target)
            loss = criterion(output, target,text)
            total_loss += loss.item()
            acc_ious += iou
            mean_IoU.append(iou)
            cum_I += I
            cum_U += U
            for n_eval_iou in range(len(eval_seg_iou_list)):
                eval_seg_iou = eval_seg_iou_list[n_eval_iou]
                seg_correct[n_eval_iou] += (iou >= eval_seg_iou)
            seg_total += 1
        iou = acc_ious / total_its

    mean_IoU = np.array(mean_IoU)
    mIoU = np.mean(mean_IoU)
    print('Final results:')
    print('Mean IoU is %.2f\n' % (mIoU * 100.))
    results_str = ''
    for n_eval_iou in range(len(eval_seg_iou_list)):
        results_str += '    precision@%s = %.2f\n' % \
                       (str(eval_seg_iou_list[n_eval_iou]), seg_correct[n_eval_iou] * 100. / seg_total)
    results_str += '    overall IoU = %.2f\n' % (cum_I * 100. / cum_U)
    print(results_str)


    return 100 * iou, 100 * cum_I / cum_U


def train_one_epoch(model, criterion, optimizer, data_loader, lr_scheduler, epoch, print_freq,
                    iterations):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value}'))
    header = 'Epoch: [{}]'.format(epoch)
    train_loss = 0
    total_its = 0

    for i, data in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        total_its += 1
        img, img_evf, target,cap = data
        img, img_evf, target = img.cuda(non_blocking=True), \
            img_evf.cuda(non_blocking=True), \
            target.cuda(non_blocking=True)
        img_device = img.device


        output,text = model(img, img_evf,target, cap)
        loss = criterion(output, target,text)


        model.backward(loss)
        model.step()
        torch.cuda.synchronize()
        train_loss += loss.item()
        iterations += 1
        metric_logger.update(loss=loss.item(), lr=optimizer.param_groups[0]["lr"])

        del img, img_evf, target, cap, loss, output, data

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    if epoch == 49:
        for param_group in optimizer.param_groups:
            param_group['lr'] *= 0.1


def main(args):
    dataset, num_classes = get_dataset("train",
                                       get_transform(args=args),
                                       get_transform_evf(args=args),
                                       args=args)

    dataset_test, _ = get_dataset("val",
                                  get_transform(args=args),
                                  get_transform_evf(args=args),
                                  args=args)

    print(f"local rank {args.local_rank} / global rank {utils.get_rank()} successfully built train dataset.")
    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()

    def match_name_keywords(n, name_keywords):
        out = False
        for b in name_keywords:
            if b in n:
                out = True
                break
        return out

    train_sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=num_tasks, rank=global_rank,
                                                                    shuffle=True)
    test_sampler = torch.utils.data.SequentialSampler(dataset_test)

    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size,
        sampler=train_sampler, num_workers=args.workers, pin_memory=args.pin_mem, drop_last=True)

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, batch_size=1, sampler=test_sampler, num_workers=args.workers)

    model = build_model(args)
    model.cuda()
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank], find_unused_parameters=True)
    single_model = model.module

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    param_dicts = [
        {
            "params":
                [p for n, p in single_model.named_parameters()
                 if not match_name_keywords(n, args.lr_bifit_names) and p.requires_grad],
            "lr": args.lr,
        },
        {
            "params":
                [p for n, p in single_model.named_parameters()
                 if match_name_keywords(n, args.lr_bifit_names) and p.requires_grad],
            "lr": args.lr_bifit,
        },

    ]

    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr,
                                  weight_decay=args.weight_decay)

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "fp16": {
            "enabled": args.precision == "fp16",
        },
        "bf16": {
            "enabled": args.precision == "bf16",
        },
        "zero_optimization": {
            "stage": 2,
            "contiguous_gradients": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e8,
            "allgather_bucket_size": 5e8,
        }
    }
    model, optimizer, data_loader_train, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        model_parameters=model.parameters(),
        training_data=dataset,
        collate_fn=collate_fn,
        config=ds_config,
    )
    model.cuda()






    start_time = time.time()
    iterations = 0
    best_IoU = -0.1


    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)
    output_dir = Path(args.output_dir)
    for epoch in range(0, args.epochs):
        data_loader.sampler.set_epoch(epoch)
        train_one_epoch(model, criterion, optimizer, data_loader, lr_scheduler, epoch, args.print_freq,
                        iterations)
        iou, overallIoU = evaluate(model, data_loader_test, epoch)
        print('Average object IoU {}'.format(iou))
        print('Overall IoU {}'.format(overallIoU))
        best = (best_IoU < iou+overallIoU)

        if best:
            print('Better epoch: {}\n'.format(epoch))
            if args.output_dir:
                checkpoint_paths = [output_dir / 'checkpoint_best.pth']
                model_paths = [os.path.join(output_dir, 'ckpt_model_best')]
                for i in range(1):
                    checkpoint_path = checkpoint_paths[i]
                    model_path = model_paths[i]
                    save_checkpoint(model, checkpoint_path, model_path, optimizer, lr_scheduler, args, epoch)
            best_IoU = iou+overallIoU
        if args.output_dir:
            checkpoint_paths = [output_dir / 'checkpoint.pth']
            model_paths = [os.path.join(output_dir, 'ckpt_model')]
            for i in range(1):
                checkpoint_path = checkpoint_paths[i]
                model_path = model_paths[i]
                save_checkpoint(model, checkpoint_path, model_path, optimizer, lr_scheduler,args, epoch)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


def save_checkpoint(model_engine, checkpoint_path, model_path, optimizer, lr_scheduler, args, epoch):
    """ Saves the model checkpoint. """
    utils.save_on_master({
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'args': args,
    }, checkpoint_path)
    torch.distributed.barrier()
    model_engine.save_checkpoint(model_path)


if __name__ == "__main__":
    from args import get_parser
    seed_everything()
    parser = get_parser()
    args = parser.parse_args()
    utils.init_distributed_mode(args)
    print('Image size: {}'.format(str(args.img_size)))
    main(args)
