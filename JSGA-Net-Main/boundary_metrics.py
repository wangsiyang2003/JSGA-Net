import math

import cv2
import numpy as np


def binary_mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or min(mask.shape) < 1:
        raise ValueError(f'Expected a nonempty HxW mask, got {mask.shape}.')
    if not np.isin(mask, [0, 1, False, True]).all():
        raise ValueError('Metric inputs must contain binary 0/1 labels, with no ignore labels.')
    return mask.astype(bool, copy=False)


def boundary_width(shape, ratio):
    if not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError('Boundary ratio must be in (0, 1].')
    return max(1, int(round(math.hypot(*shape) * ratio)))


def bf_tolerance(shape, ratio=0.008, pixels=None):
    if pixels is not None:
        if not isinstance(pixels, int) or pixels < 0:
            raise ValueError('BF pixel tolerance must be an integer >= 0.')
        return pixels
    if not math.isfinite(ratio) or not 0 < ratio < 1:
        raise ValueError('BF ratio must be in (0, 1).')
    return int(math.ceil(math.hypot(*shape) * ratio))


def inner_boundary_band(mask, width):
    mask = binary_mask(mask).astype(np.uint8)
    padded = np.pad(mask, 1, mode='constant')
    eroded = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=width,
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)[1:-1, 1:-1]
    return (mask - eroded).astype(bool)


def davis_contour(mask):
    mask = binary_mask(mask)
    east = np.zeros_like(mask)
    south = np.zeros_like(mask)
    southeast = np.zeros_like(mask)
    east[:, :-1] = mask[:, 1:]
    south[:-1, :] = mask[1:, :]
    southeast[:-1, :-1] = mask[1:, 1:]
    contour = (mask != east) | (mask != south) | (mask != southeast)
    contour[-1, :] = mask[-1, :] != east[-1, :]
    contour[:, -1] = mask[:, -1] != south[:, -1]
    contour[-1, -1] = False
    return contour


def boundary_f_score(pred, gt, tolerance):
    pred_edge, gt_edge = davis_contour(pred), davis_contour(gt)
    n_pred, n_gt = int(pred_edge.sum()), int(gt_edge.sum())
    if not n_pred or not n_gt:
        precision = 1.0 if not n_pred else 0.0
        recall = 1.0 if not n_gt else 0.0
    else:
        to_gt = cv2.distanceTransform((~gt_edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        to_pred = cv2.distanceTransform((~pred_edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        precision = float((to_gt[pred_edge] <= tolerance).mean())
        recall = float((to_pred[gt_edge] <= tolerance).mean())
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return score, precision, recall, n_pred, n_gt


def mask_metrics(pred, gt, boundary_ratio=0.02, bf_ratio=0.008, bf_pixels=None):
    pred, gt = binary_mask(pred), binary_mask(gt)
    if pred.shape != gt.shape:
        raise ValueError(f'Prediction/GT shape mismatch: {pred.shape} vs {gt.shape}.')
    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    width = boundary_width(gt.shape, boundary_ratio)
    pred_band, gt_band = inner_boundary_band(pred, width), inner_boundary_band(gt, width)
    boundary_intersection = int(np.logical_and(pred_band, gt_band).sum())
    boundary_union = int(np.logical_or(pred_band, gt_band).sum())
    tolerance = bf_tolerance(gt.shape, bf_ratio, bf_pixels)
    bf, bp, br, n_pred, n_gt = boundary_f_score(pred, gt, tolerance)
    return {
        'intersection': intersection, 'union': union,
        'iou': intersection / union if union else 0.0,
        'boundary_intersection': boundary_intersection, 'boundary_union': boundary_union,
        'boundary_iou': boundary_intersection / boundary_union if boundary_union else 1.0,
        'boundary_f': bf, 'boundary_precision': bp, 'boundary_recall': br,
        'gt_area': int(gt.sum()), 'pred_area': int(pred.sum()),
        'gt_area_fraction': float(gt.mean()),
        'pred_contour_pixels': n_pred, 'gt_contour_pixels': n_gt,
        'boundary_width_px': width, 'bf_tolerance_px': tolerance,
        'eval_height': int(gt.shape[0]), 'eval_width': int(gt.shape[1]),
    }
