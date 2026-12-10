import os
from pathlib import Path


def segmentation_path():
    checkout = os.environ.get('JSGA_DCNV4_ROOT')
    root = Path(checkout).expanduser() if checkout else Path(__file__).resolve().parents[1] / 'DCNv4-main'
    return root.resolve() / 'segmentation'
