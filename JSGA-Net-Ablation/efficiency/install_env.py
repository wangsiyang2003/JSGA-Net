import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
INDEX = 'https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple'
TORCH = 'torch-2.4.0+cu118-cp310-cp310-linux_x86_64.whl'
VISION = 'torchvision-0.19.0+cu118-cp310-cp310-linux_x86_64.whl'
MMCV = 'mmcv-2.2.0-cp310-cp310-manylinux1_x86_64.whl'

COMMON = [
    'numpy==1.26.4', 'Pillow==10.4.0', 'PyYAML==6.0.2', 'packaging==24.2',
    'huggingface_hub==0.34.4', 'safetensors==0.5.3', 'sentencepiece==0.2.0',
    'protobuf==4.25.5', 'einops==0.8.1', 'hydra-core==1.3.2', 'iopath==0.1.10',
    'scipy==1.13.1', 'opencv-python-headless==4.10.0.84',
    'tqdm', 'requests', 'filelock', 'psutil',
]
EXTRA = {
    'rsrefseg2': [
        'transformers==4.53.1', 'peft==0.15.2', 'accelerate==1.7.0',
        'mmengine==0.10.7', 'datasets==3.6.0', 'pycocotools==2.0.10',
        'timm==1.0.15', 'prettytable', 'ftfy', 'regex', 'matplotlib==3.9.4',
        'scikit-image==0.24.0', 'addict', 'yapf', 'terminaltables', 'nibabel',
    ],
    'rs2sam2': [
        'transformers==4.40.2', 'accelerate==0.30.1', 'timm==0.6.13',
        'fairscale==0.4.0', 'torchscale==0.3.0',
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=EXTRA)
    parser.add_argument('--wheels', required=True, type=Path, help='Directory containing the Linux cp310 CUDA wheels')
    args = parser.parse_args()
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 10):
        parser.error('Use the existing Linux Python 3.10 for these CUDA wheel builds')
    wheels = args.wheels.expanduser().resolve()
    names = [TORCH, VISION] + ([MMCV] if args.method == 'rsrefseg2' else [])
    for name in names:
        wheel = wheels / name
        if not wheel.is_file():
            parser.error(f'wheel missing: {wheel}')
    prefix = ROOT / '.venvs' / args.method
    python = prefix / 'bin' / 'python'
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PIP_FIND_LINKS', 'PIP_NO_INDEX', 'PIP_TRUSTED_HOST'):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PIP_CONFIG_FILE=os.devnull, PIP_INDEX_URL=INDEX,
               PIP_EXTRA_INDEX_URL='', PIP_USER='0')
    if not python.is_file():
        subprocess.run([sys.executable, '-m', 'venv', '--copies', str(prefix)], env=env, check=True)
    pip = [str(python), '-m', 'pip', 'install', '--index-url', INDEX]
    subprocess.run([*pip, 'pip==24.3.1', 'setuptools==75.8.0', 'wheel'], env=env, check=True)
    subprocess.run([*pip, str(wheels / TORCH), str(wheels / VISION)], env=env, check=True)
    constraints = prefix / 'constraints.txt'
    constraints.write_text('torch==2.4.0+cu118\ntorchvision==0.19.0+cu118\nnumpy==1.26.4\n', encoding='utf-8')
    subprocess.run([*pip, '-c', str(constraints), *COMMON, *EXTRA[args.method]], env=env, check=True)
    if args.method == 'rsrefseg2':
        subprocess.run([*pip, '--no-deps', str(wheels / MMCV)], env=env, check=True)
        subprocess.run([str(python), '-c',
                        'import mmengine, transformers; from mmcv.ops import point_sample'], env=env, check=True)
    else:
        subprocess.run([str(python), '-c', 'import transformers, torchscale'], env=env, check=True)
    print(f'Benchmark Python: {python}')


if __name__ == '__main__':
    main()
