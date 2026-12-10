import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    for dataset in ('refsegrs','rrsisd','risbench'):
        parser.add_argument(f'--{dataset}',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    directories={name:getattr(args,name) for name in ('refsegrs','rrsisd','risbench')}
    for name,directory in directories.items():
        for file in ('per_sample.csv','summary.json'):
            if not (directory/file).is_file():
                parser.error(f'Missing {directory/file}')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for name,directory in directories.items():
        for file in ('per_sample.csv','summary.json'):
            shutil.copyfile(directory/file,args.output_dir/f'{name}_{file}')


if __name__=='__main__':
    main()
