import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def seed_summary(paths):
    scores = [json.loads(path.read_text(encoding='utf-8-sig'))['metrics_percent'] for path in paths]
    return [{'metric': metric, 'mean': mean(run[metric] for run in scores),
             'sample_std': stdev(run[metric] for run in scores), 'runs': len(scores)}
            for metric in ('mIoU','oIoU','Pr@0.5','Pr@0.6','Pr@0.7','Pr@0.8','Pr@0.9')]


def category_summary(path):
    groups = defaultdict(list)
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for item in csv.DictReader(stream):
            if item['category']:
                groups[item['category']].append((int(item['intersection']), int(item['union'])))
    if not groups:
        raise ValueError('No category labels in the evaluation CSV.')
    result = []
    for category, items in sorted(groups.items()):
        intersection = sum(item[0] for item in items)
        union = sum(item[1] for item in items)
        result.append({'category': category, 'IoU': 100 * intersection / union if union else 0, 'samples': len(items)})
    result.append({'category': 'Average', 'IoU': mean(item['IoU'] for item in result),
                   'samples': sum(item['samples'] for item in result)})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('seeds','categories'))
    parser.add_argument('inputs',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    if args.mode=='seeds' and len(args.inputs)<2:
        parser.error('Supply at least two independent summary.json files.')
    if args.mode=='categories' and len(args.inputs)!=1:
        parser.error('Supply one per_sample.csv file.')
    rows=seed_summary(args.inputs) if args.mode=='seeds' else category_summary(args.inputs[0])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
