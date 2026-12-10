import importlib.util
from pathlib import Path
import sys


MODEL_FILES = {
    'refsegrs': 'segmentation(RefSegRs).py',
    'rrsisd': 'segmentation (RRSIS-D).py',
    'risbench': 'segmentation(RISBench).py',
}


def build_jsga_net(pretrained='', args=None):
    from transfer_models import TRANSFER_EXPERIMENTS
    if args is not None and getattr(args, 'experiment', 'full') in TRANSFER_EXPERIMENTS:
        from transfer_models.model import build_transfer
        return build_transfer(args)
    if args is None or args.dataset not in MODEL_FILES:
        raise ValueError('Pass args with dataset=refsegrs, rrsisd or risbench.')
    module_name = 'lib._segmentation_' + args.dataset
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name,
                                                     Path(__file__).with_name(MODEL_FILES[args.dataset]))
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[module_name]
            raise
    from experiments import configure_experiment
    model = sys.modules[module_name].build_jsga_net(pretrained=pretrained, args=args)
    return configure_experiment(model, args)
