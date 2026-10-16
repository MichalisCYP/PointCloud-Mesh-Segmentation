"""Segmentation metrics following the ANNFASS paper (Artopoulos et al. 2023, Table 3) / PartNet.

    accuracy   correct points / labelled points, over all buildings
    part IoU   per label: IoU over all buildings' points, then mean over labels present
    shape IoU  per building: mean IoU over labels present in that building, then mean
Ground-truth points labelled < 0 ("undetermined") are ignored.
"""
import numpy as np


def iou(gt, pred, c):
    inter = np.sum((gt == c) & (pred == c))
    union = np.sum((gt == c) | (pred == c))
    return inter / union if union else np.nan


def score(buildings, class_names):
    """buildings: list of (gt, pred) per-point label arrays. Returns a metrics dict."""
    all_gt, all_pred, shape_ious, per_building = [], [], [], []
    for gt, pred in buildings:
        keep = gt >= 0
        gt, pred = gt[keep], pred[keep]
        s = np.nanmean([iou(gt, pred, c) for c in np.unique(gt)])
        shape_ious.append(s)
        per_building.append({"accuracy": float(np.mean(gt == pred)), "shape_iou": float(s)})
        all_gt.append(gt)
        all_pred.append(pred)
    gt, pred = np.concatenate(all_gt), np.concatenate(all_pred)
    per_part = {class_names[c]: float(iou(gt, pred, c)) for c in np.unique(gt)}
    return {
        "accuracy": float(np.mean(gt == pred)),
        "shape_iou": float(np.nanmean(shape_ious)),
        "part_iou": float(np.nanmean(list(per_part.values()))),
        "per_part_iou": per_part,
        "per_building": per_building,
    }


def confusion(buildings, n_classes):
    """Counts (n_classes, n_classes + 1): rows = ground truth, cols = prediction; last col = undetermined."""
    cm = np.zeros((n_classes, n_classes + 1), np.int64)
    for gt, pred in buildings:
        keep = gt >= 0
        g, p = gt[keep], pred[keep]
        p = np.where(p < 0, n_classes, p)
        cm += np.bincount(g * (n_classes + 1) + p, minlength=cm.size).reshape(cm.shape)
    return cm


# Reference numbers for comparison (fraction, not %)
ANNFASS_PAPER = {"accuracy": 0.685, "shape_iou": 0.248, "part_iou": 0.280,
                 "method": "MID-FC fine-tuned (Artopoulos et al. 2023), 10 test buildings"}
