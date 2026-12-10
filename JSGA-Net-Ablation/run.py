import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from args import TRAINING_LOSS_OVERRIDES


ROOT = Path(__file__).resolve().parent
CONFIGS = json.loads((ROOT / 'configs/experiments.json').read_text(encoding='utf-8'))


def build_command(phase, name, checkpoint=None, data_root=None, bert_path=None, world_size=None, save_masks='none'):
    config = CONFIGS[name]
    directory = f'outputs/{name}'
    count = config['world_size'] if world_size is None else world_size
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', str(count)]
    command.append('train.py' if phase == 'train' else 'test_boundary.py')
    shared = {'dataset': config['dataset'], 'experiment': config['experiment'], 'img_size': config['image_size'],
              'cross_attn_depth': config['srca_depth'], 'backbone': config['backbone'],
              'output-dir': directory, 'workers': 4}
    if data_root is not None:
        shared['refer_data_root'] = data_root
    if bert_path is not None:
        shared['ck_bert'] = bert_path
    for field in TRAINING_LOSS_OVERRIDES:
        if field in config and config[field] is not None:
            shared[field.replace('_', '-')] = config[field]
    if phase == 'train':
        shared.update({'batch-size': config['batch_size_per_gpu'], 'epochs': config['epochs'], 'lr': config['lr'],
                       'seed': config['seed'], 'ema-decay': config['ema_decay'], 'model_id': name})
        if checkpoint:
            shared['resume'] = checkpoint
    else:
        if not checkpoint:
            raise ValueError('Pass --checkpoint with a pure EMA weight file.')
        shared.update({'resume': checkpoint, 'split': config['evaluation_split'] if phase == 'eval' else phase,
                       'eval-weights': 'ema', 'save-masks': save_masks,
                       'eval-batch-size': 2 if config['dataset']=='rrsisd' else 4})
    for key, value in shared.items():
        command.extend((f'--{key}', str(value)))
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('list','train','eval','val','test'))
    parser.add_argument('experiment', nargs='?')
    parser.add_argument('--table')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--bert-path', type=Path)
    parser.add_argument('--gpus', help='Comma-separated device indices on the current machine')
    parser.add_argument('--save-masks', choices=('both','pred','none'), default='none')
    parser.add_argument('--print-command', action='store_true')
    args = parser.parse_args()
    if args.phase == 'list':
        for name, config in CONFIGS.items():
            if args.table is None or args.table.upper() in config['tables']:
                print(name)
        return 0
    if args.experiment not in CONFIGS:
        parser.error('Choose an experiment ID from python run.py list.')
    devices = args.gpus.split(',') if args.gpus else None
    if devices and (not all(device.isdecimal() for device in devices) or len(devices) != len(set(devices))):
        parser.error('--gpus must contain distinct integer device indices.')
    options = {}
    for key in ('checkpoint', 'data_root', 'bert_path'):
        path = getattr(args, key)
        options[key] = None if path is None else path.as_posix() if args.print_command else path.resolve()
    try:
        command = build_command(args.phase,args.experiment,**options,world_size=len(devices) if devices else None,
                                save_masks=args.save_masks)
    except ValueError as error:
        parser.error(str(error))
    if args.print_command:
        prefix = f'CUDA_VISIBLE_DEVICES={args.gpus} ' if devices else ''
        print(prefix + shlex.join(['torchrun', *command[3:]]))
        return 0
    env = os.environ.copy()
    if devices:
        env['CUDA_VISIBLE_DEVICES'] = ','.join(devices)
    return subprocess.call(command,cwd=ROOT,env=env)


if __name__ == '__main__':
    raise SystemExit(main())
