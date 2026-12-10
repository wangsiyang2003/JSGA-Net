import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
STAT_NAMES = ('count', 'intersection', 'union', 'sum_iou', 'sum_boundary_iou', 'sum_boundary_f',
              'sum_boundary_precision', 'sum_boundary_recall', 'empty_gt', 'empty_pred',
              'zero_gt_contour', 'zero_pred_contour') + tuple(f'pr_{t}' for t in THRESHOLDS)
CSV_FIELDS = (
    'sample_index', 'sample_id', 'source_index', 'image_id', 'ref_id', 'sentence_id', 'sentence_index',
    'sentence', 'model_text', 'model_token_ids', 'model_token_count', 'category',
    'image_path', 'source_mask_path', 'pred_mask_path', 'gt_mask_path',
    'eval_height', 'eval_width', 'gt_area', 'pred_area', 'gt_area_fraction',
    'intersection', 'union', 'iou', 'boundary_intersection', 'boundary_union', 'boundary_iou',
    'boundary_f', 'boundary_precision', 'boundary_recall', 'boundary_width_px', 'bf_tolerance_px',
    'gt_contour_pixels', 'pred_contour_pixels',
)


class MetricTotals:
    def __init__(self):
        self.values = np.zeros(len(STAT_NAMES), dtype=np.float64)

    def update(self, result):
        self.values += np.array([
            1, result['intersection'], result['union'], result['iou'], result['boundary_iou'],
            result['boundary_f'], result['boundary_precision'], result['boundary_recall'],
            int(result['gt_area'] == 0), int(result['pred_area'] == 0),
            int(result['gt_contour_pixels'] == 0), int(result['pred_contour_pixels'] == 0),
            *[int(result['iou'] >= threshold) for threshold in THRESHOLDS],
        ], dtype=np.float64)

    def summary(self):
        stats = dict(zip(STAT_NAMES, self.values.tolist()))
        count = int(stats['count'])
        if count == 0:
            raise ValueError('No evaluation samples were processed.')
        metrics = {
            'mIoU': stats['sum_iou'] * 100 / count,
            'oIoU': stats['intersection'] * 100 / stats['union'] if stats['union'] else 0.0,
            'BoundaryIoU': stats['sum_boundary_iou'] * 100 / count,
            'BoundaryF': stats['sum_boundary_f'] * 100 / count,
            'BoundaryPrecision': stats['sum_boundary_precision'] * 100 / count,
            'BoundaryRecall': stats['sum_boundary_recall'] * 100 / count,
        }
        metrics.update({f'Pr@{threshold}': stats[f'pr_{threshold}'] * 100 / count for threshold in THRESHOLDS})
        return {'metrics_percent': metrics, 'counts': {
            'samples': count, 'region_intersection': int(stats['intersection']),
            'region_union': int(stats['union']),
            **{name: int(stats[name]) for name in ('empty_gt', 'empty_pred', 'zero_gt_contour', 'zero_pred_contour')},
        }}


class SampleWriter:
    def __init__(self, directory, rank, save_masks='both'):
        self.directory = Path(directory)
        self.save_masks = save_masks
        if save_masks != 'none':
            (self.directory / 'pred_masks').mkdir(exist_ok=True)
        if save_masks == 'both':
            (self.directory / 'gt_masks').mkdir(exist_ok=True)
        self.file = (self.directory / f'samples.rank{rank:04d}.csv').open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.file, fieldnames=CSV_FIELDS)
        self.writer.writeheader()

    def write(self, metadata, result, pred, gt):
        row = dict(metadata, **result, pred_mask_path='', gt_mask_path='')
        filename = row['sample_id'] + '.png'
        for kind, array in (('pred', pred), ('gt', gt)):
            enabled = self.save_masks != 'none' if kind == 'pred' else self.save_masks == 'both'
            if enabled:
                relative = Path(f'{kind}_masks') / filename
                Image.fromarray(np.asarray(array, dtype=np.uint8) * 255).save(
                    self.directory / relative, compress_level=1)
                row[f'{kind}_mask_path'] = relative.as_posix()
        self.writer.writerow(row)

    def close(self):
        self.file.close()


def merge_sample_files(directory, world_size, expected_count):
    directory = Path(directory)
    rows = []
    for rank in range(world_size):
        with (directory / f'samples.rank{rank:04d}.csv').open(newline='', encoding='utf-8') as stream:
            rows.extend(csv.DictReader(stream))
    rows.sort(key=lambda row: int(row['sample_index']))
    indices = [int(row['sample_index']) for row in rows]
    if indices != list(range(expected_count)):
        raise ValueError('Sample coverage check failed: missing or duplicated evaluation indices.')
    if len({row['sample_id'] for row in rows}) != expected_count:
        raise ValueError('Duplicate sample IDs detected.')
    with (directory / 'per_sample.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def write_summary(directory, summary):
    directory = Path(directory)
    (directory / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    row = {name: summary[name] for name in ('dataset', 'split', 'weights', 'checkpoint_path')}
    row.update(samples=summary['counts']['samples'], **summary['metrics_percent'])
    with (directory / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    lines = [f"{summary['dataset']} / {summary['split']} / {summary['weights']} / n={summary['counts']['samples']}"]
    lines.extend(f'{key}: {value:.4f}' for key, value in summary['metrics_percent'].items())
    lines.append('All metrics above are percentages; per_sample.csv contains fractions in [0, 1].')
    (directory / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
