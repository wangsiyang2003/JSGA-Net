import argparse
import importlib.util
from pathlib import Path


DATASET_FILES = {
    'refsegrs': ('args (RefSegRs).py', 'dataset/RefSegRS'),
    'rrsisd': ('args (RRSIS-D).py', 'dataset/RRSIS-D'),
    'risbench': ('args (RISBench).py', 'dataset/RISBench'),
}
TRAINING_LOSS_OVERRIDES = ('prior_weight', 'query_contrast_weight', 'query_class_weight')


def is_ablation(experiment, depth, settings):
    return experiment != 'full' or depth != 3 or any(
        settings.get(field) is not None for field in TRAINING_LOSS_OVERRIDES
    )


def get_parser(argv=None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument('--dataset', choices=tuple(DATASET_FILES), default='rrsisd')
    selected, _ = selector.parse_known_args(argv)
    filename, dataset_root = DATASET_FILES[selected.dataset]
    spec = importlib.util.spec_from_file_location('_dataset_args_' + selected.dataset,
                                                 Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser = module.get_parser()
    parser.set_defaults(dataset=selected.dataset,
                        refer_data_root=str(Path(__file__).resolve().parents[1] / dataset_root))
    for action in parser._actions:
        if action.dest == 'dataset':
            action.choices = tuple(DATASET_FILES)
            action.help = 'refsegrs, rrsisd or risbench (selects matching args and model files)'
    parser.add_argument('--backbone', choices=('base', 'large'), default='large')
    parser.add_argument('--prior-weight', type=float)
    parser.add_argument('--query-contrast-weight', type=float)
    parser.add_argument('--query-class-weight', type=float)
    return parser
