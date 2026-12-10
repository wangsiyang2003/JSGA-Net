import argparse
from ema import add_ema_arguments

def get_parser():
    parser = argparse.ArgumentParser(description='JSGA-Net experiments')
    
    parser.add_argument('--lr', default=5e-5, type=float, help='the initial learning rate')
    parser.add_argument('--wd', '--weight-decay', default=1e-2, type=float, metavar='W', help='weight decay', dest='weight_decay')
    parser.add_argument('--amsgrad', action='store_true', help='if true, set amsgrad to True in an Adam or AdamW optimizer.')
    parser.add_argument('--epochs', default=80, type=int, metavar='N', help='number of total epochs to run')
    
    parser.add_argument('--dataset', default='rrsisd', help='rrsisd or refsegrs')
    parser.add_argument('--refer_data_root', default='dataset/RISBench', help='REFER dataset root directory')
    parser.add_argument('--splitBy', default='unc', help='dataset split method')
    parser.add_argument('--img_size', default=512, type=int, help='input image size')
    parser.add_argument('--bert_tokenizer', default='bert-base-uncased', help='BERT tokenizer')
    parser.add_argument('--ck_bert', default='bert-base-uncased', help='pre-trained BERT weights')
    
    parser.add_argument('-b', '--batch-size', default=3, type=int)
    parser.add_argument('-j', '--workers', default=4, type=int, metavar='N', help='number of data loading workers')
    parser.add_argument('--pin_mem', action='store_true', help='If true, pin memory when using the data loader.')
    parser.add_argument('--device', default='cuda:0', help='device')
    parser.add_argument("--local_rank", type=int, default=0, help='local rank')
    parser.add_argument('--cross_attn_depth', default=3,type=int, help='SRCA depth (author configuration: 3)')
    parser.add_argument('--ttel', default=0,type=int, help='text transformer encoder layers')
    parser.add_argument('--model_id', default='jsga-net', help='name to identify the model')
    parser.add_argument('--output-dir', default='./savecheckpointsq/', help='path where to save checkpoint weights')
    parser.add_argument('--print-freq', default=50, type=int, help='print frequency')
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--split', default='test', help='dataset split (only used when testing)')
    
    parser.add_argument('--pretrained_swin_weights', default='', help='Legacy param, kept to avoid train.py crash')
    parser.add_argument('--model', default='jsga_net')

    return add_ema_arguments(parser)

if __name__ == "__main__":
    parser = get_parser()
    args_dict = parser.parse_args()
