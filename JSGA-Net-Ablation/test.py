import datetime
import os
import time
import torch
import torch.utils.data
import utils
import numpy as np
import transforms as T
from bert.modeling_bert import BertModel
from lib import segmentation
from checkpoint_utils import load_checkpoint, evaluation_weights, select_ema_weights, validate_architecture
from eval_sampler import DistributedEvalSampler

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch.distributed as dist


def get_dataset(image_set, transform, args):
    if args.dataset == "rrsisd":
        from data.rrsisd_refer_bert import ReferDataset
    elif args.dataset == "refsegrs":
        from data.refsegrs_refer_bert import ReferDataset
    else:
        from data.risbench_refer_bert import ReferDataset
    ds = ReferDataset(args, split=image_set, image_transforms=transform, target_transforms=None)
    return ds, 2


def evaluate(model, data_loader, bert_model, device, args, weights_label='raw'):
    model.eval()
    bert_model.eval()

    rank = dist.get_rank() if dist.is_initialized() else 0

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    cum_I, cum_U, seg_total, mean_IoU = 0, 0, 0, []
    eval_seg_iou_list = [.5, .6, .7, .8, .9]
    seg_correct = np.zeros(len(eval_seg_iou_list), dtype=np.int32)
    start_time = time.time()

    iterable = metric_logger.log_every(data_loader, 100, header) if rank == 0 else data_loader

    with torch.no_grad():
        for data in iterable:
            image, target, sentences, attentions, save_prefix = data
            image, target, sentences, attentions = [x.to(device) for x in [image, target, sentences, attentions]]

            if sentences.dim() == 3:
                sentences, attentions = sentences.squeeze(1), attentions.squeeze(1)

            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                outputs = bert_model(sentences, attention_mask=attentions, output_attentions=True)

                last_hidden_states = outputs[0]

                embedding = last_hidden_states.permute(0, 2, 1)
                bert_attentions = outputs[-1]

                output, _ = model(image, embedding, l_mask=attentions, bert_attentions=bert_attentions)

            output_mask = output.cpu().argmax(1).data.numpy()
            target_np = target.cpu().data.numpy()

            batch_size_actual = output_mask.shape[0]

            for b in range(batch_size_actual):
                pred_b = output_mask[b]
                gt_b = target_np[b]

                I, U = computeIoU(pred_b, gt_b)

                this_iou = 0.0 if U == 0 else I * 1.0 / U
                mean_IoU.append(this_iou)
                cum_I += I
                cum_U += U

                for n_eval_iou, eval_seg_iou in enumerate(eval_seg_iou_list):
                    seg_correct[n_eval_iou] += (this_iou >= eval_seg_iou)
                seg_total += 1

    sum_iou_local = sum(mean_IoU) if len(mean_IoU) > 0 else 0.0
    local_stats = torch.tensor(
        [cum_I, cum_U, seg_total, sum_iou_local, len(mean_IoU)] + list(seg_correct),
        dtype=torch.float64,
        device=device
    )

    if dist.is_initialized():
        dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)

    global_cum_I = local_stats[0].item()
    global_cum_U = local_stats[1].item()
    global_seg_total = local_stats[2].item()
    global_sum_IoU = local_stats[3].item()
    global_num_IoU = local_stats[4].item()
    global_seg_correct = local_stats[5:].cpu().numpy()

    mIoU = global_sum_IoU / global_num_IoU if global_num_IoU > 0 else 0.0
    oIoU = global_cum_I * 1.0 / global_cum_U if global_cum_U > 0 else 0.0

    if rank == 0:
        prec_str = ""
        for n_eval_iou, eval_seg_iou in enumerate(eval_seg_iou_list):
            precision = global_seg_correct[n_eval_iou] * 100. / global_seg_total if global_seg_total else 0.0
            prec_str += f'Prec@{eval_seg_iou}: {precision:.2f}  '

        final_log_str = (
            f"Mean IoU (mIoU):    {mIoU * 100.:.2f}\n"
            f"Overall IoU (oIoU): {oIoU * 100.:.2f}\n"
            f"{prec_str}\n"
        )

        print('\n' + '=' * 40)
        print(f'Final Test Results [{weights_label.upper()}; current BERT]:')
        print(final_log_str)
        print('=' * 40 + '\n')
        print('Total test time {}'.format(str(datetime.timedelta(seconds=int(time.time() - start_time)))))

        if not os.path.exists(args.output_dir):
            os.makedirs(args.output_dir, exist_ok=True)
        test_log_path = os.path.join(args.output_dir, f'test_results_{args.model_id}.txt')
        with open(test_log_path, "a", encoding="utf-8") as f:
            f.write(f"\n[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Test Weights: {args.resume}\n")
            f.write(f'Dataset: {args.dataset} | Split: {args.split} | Weights: {weights_label.upper()} | BERT: current checkpoint BERT\n')
            f.write(final_log_str + "=" * 40 + "\n")


def get_transform(args):
    return T.Compose([
        T.Resize(args.img_size, args.img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def computeIoU(pred_seg, gd_seg):
    return np.sum(np.logical_and(pred_seg, gd_seg)), np.sum(np.logical_or(pred_seg, gd_seg))


def main(args):
    if not args.resume:
        raise ValueError('Testing requires --resume PATH; random initialized weights are not evaluated.')
    checkpoint = load_checkpoint(args.resume)
    weight_modes = evaluation_weights(checkpoint, args.eval_weights)
    validate_architecture(checkpoint, args)

    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if int(os.environ.get('WORLD_SIZE', 1)) > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
        device = torch.device('cuda', local_rank)
    elif 'LOCAL_RANK' in os.environ:
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        device = torch.device(args.device)
    rank = dist.get_rank() if dist.is_initialized() else 0

    dataset_test, _ = get_dataset(args.split, get_transform(args=args), args)

    if dist.is_initialized():
        sampler_test = DistributedEvalSampler(dataset_test)
    else:
        sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=args.eval_batch_size,
        sampler=sampler_test,
        num_workers=args.workers,
        pin_memory=True
    )

    single_model = segmentation.build_jsga_net(pretrained='', args=args)
    model = single_model.to(device)

    model_class = BertModel
    bert_model = model_class.from_pretrained(args.ck_bert, output_attentions=True)
    bert_model.pooler = None

    bert_model.load_state_dict(checkpoint['bert_model'], strict=True)

    bert_model = bert_model.to(device)

    for mode in weight_modes:
        state = select_ema_weights(checkpoint)[0] if mode == 'ema' else checkpoint['model']
        model.load_state_dict(state, strict=True)
        if rank == 0:
            print(f'\nEvaluating {mode.upper()} weights from {args.resume}')
        evaluate(model, data_loader_test, bert_model, device=device, args=args, weights_label=mode)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    from args import get_parser

    parser = get_parser()
    args = parser.parse_args()
    main(args)
