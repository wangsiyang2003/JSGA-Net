import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import torch


EMA_KEYS = ('ema_model', 'model_ema', 'state_dict_ema')


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def save_training_checkpoint(checkpoint, path):

    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(checkpoint, stream)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_ema_checkpoint(model_ema, bert_model, path):
    weights = {'model': model_ema.state_dict(), 'bert_model': bert_model.state_dict()}
    for key, state in weights.items():
        if not state or not all(torch.is_tensor(value) for value in state.values()):
            raise ValueError(f'{key} must be a nonempty tensor state_dict.')
    save_training_checkpoint(weights, path)


def validate_architecture(checkpoint, args):
    saved_args = checkpoint.get('args')
    saved_experiment = (saved_args.get('experiment', 'full') if isinstance(saved_args, dict)
                        else getattr(saved_args, 'experiment', 'full'))
    if saved_args is not None and saved_experiment != getattr(args, 'experiment', 'full'):
        raise ValueError(f'Checkpoint experiment={saved_experiment}; pass --experiment {saved_experiment}. '
                         'Different ablation architectures cannot share a resume file.')
    for name in ('dataset', 'cross_attn_depth'):
        saved_value = saved_args.get(name) if isinstance(saved_args, dict) else getattr(saved_args, name, None)
        if saved_value is not None and saved_value != getattr(args, name):
            raise ValueError(f'Checkpoint {name}={saved_value}, but command line {name}={getattr(args, name)}. '
                             f'Pass --{name} {saved_value} to match the trained architecture.')


def evaluation_weights(checkpoint, requested='auto'):
    if requested not in ('auto', 'raw', 'ema', 'both'):
        raise ValueError(f'Unknown weight selection: {requested}')
    has_separate_ema = any(checkpoint.get(key) is not None for key in EMA_KEYS)
    has_model = checkpoint.get('model') is not None
    is_pure_weights = set(checkpoint) == {'model', 'bert_model'} and has_model
    declared = checkpoint.get('selection_weights')
    if requested == 'auto':
        requested = declared or ('ema' if has_separate_ema or is_pure_weights else 'raw')
        if requested not in ('raw', 'ema'):
            raise ValueError(f'Invalid checkpoint selection_weights: {requested}')
    if requested == 'both' and not (has_model and has_separate_ema):
        raise ValueError('Comparing Raw and EMA requires two separate states in the checkpoint.')
    if requested == 'ema' and not (has_separate_ema or (has_model and declared != 'raw')):
        raise ValueError('The checkpoint has no usable EMA state.')
    if requested == 'raw' and (not has_model or (declared == 'ema' and not has_separate_ema)):
        raise ValueError('The checkpoint has no usable Raw state.')
    return ('raw', 'ema') if requested == 'both' else (requested,)


def select_ema_weights(checkpoint):


    for key in EMA_KEYS:
        if checkpoint.get(key) is not None:
            state, provenance = checkpoint[key], 'explicit_ema_key'
            break
    else:
        key = 'model'
        if checkpoint.get('selection_weights') == 'raw':
            raise ValueError('Checkpoint is explicitly marked Raw and contains no EMA state.')
        if key not in checkpoint:
            raise ValueError('No EMA weights found: expected ema_model, model_ema, state_dict_ema or legacy model.')
        state = checkpoint[key]
        provenance = ('checkpoint_marked_ema' if checkpoint.get('selection_weights') == 'ema'
                      else 'legacy_model_key')
    if not isinstance(state, dict) or not state:
        raise ValueError(f'Checkpoint {key} is not a nonempty state_dict.')
    if all(name.startswith('module.') for name in state):
        state = {name[len('module.'):]: value for name, value in state.items()}
    return state, key, provenance


def restore_training(checkpoint, model, bert_model, optimizer, lr_scheduler, scaler, model_ema=None):
    model_key = 'model' if 'model' in checkpoint else 'ema_model'
    model.load_state_dict(checkpoint[model_key], strict=True)
    bert_model.load_state_dict(checkpoint['bert_model'], strict=True)
    full_resume = (
        checkpoint.get('epoch') is not None
        and all(checkpoint.get(key) is not None for key in ('optimizer', 'lr_scheduler', 'scaler'))
    )
    if full_resume:
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        resume_epoch = int(checkpoint['epoch'])
    else:
        warnings.warn('Checkpoint contains no complete training state: loading weights as a warm start '
                      'with a new optimizer/schedule from epoch 0.', stacklevel=2)
        resume_epoch = -1

    if model_ema is not None:
        if checkpoint.get('ema_model') is not None:
            model_ema.load_state_dict(checkpoint['ema_model'])
            model_ema.decay = float(checkpoint.get('ema_decay', model_ema.decay))
            if not 0 <= model_ema.decay < 1:
                raise ValueError('Invalid ema_decay in checkpoint.')
            model_ema.num_updates = int(checkpoint.get('ema_updates', 0))
        else:
            model_ema.load_state_dict(model.state_dict())
            model_ema.num_updates = 0
    return resume_epoch
