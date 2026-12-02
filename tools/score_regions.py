"""Inside / outside scores for a dataset with roofed buildings (e.g. paphos_bim), from existing predictions.

    .venv\\Scripts\\python.exe tools\\score_regions.py --dataset paphos_bim --classes bim --method utonia_finetune

Inside = points within the building's roof footprint shrunk by --inset (1 m: eaves and exterior wall), roof
points excluded; outside = every other labelled point. Ground-truth points labelled -1 are not scored.
Writes <modality>/methods/<method>/results/eval_<dataset>_<classes>_regions.json with accuracy, mIoU, per-class
IoU and the confusion matrix (rows ground truth, columns prediction, last column undetermined) per region.
"""
import argparse
import json

import numpy as np
from scipy import ndimage

from segkit import dataset_modality, results_dir
from segkit.classes import class_names
from segkit.datasets import ground_truth_root, load_split


def inside_mask(xyz, gt, roof, inset=1.0, res=0.25):
    lo = xyz[:, :2].min(0)
    ij = ((xyz[:, :2] - lo) / res).astype(int)
    m = np.zeros(tuple(ij.max(0) + 1), bool)
    r = ij[gt == roof]
    m[r[:, 0], r[:, 1]] = True
    m = ndimage.binary_erosion(ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=3)), iterations=int(inset / res))
    return m[ij[:, 0], ij[:, 1]] & (gt != roof)


def summary(cm, names):
    """cm: (n, n + 1) confusion, last column = predicted undetermined (always wrong)."""
    n = len(names)
    inter = np.diag(cm[:, :n])
    union = cm[:, :n].sum(0) + cm.sum(1) - inter
    present = cm.sum(1) > 0
    iou = {names[k]: round(float(inter[k] / max(union[k], 1)), 4) for k in range(len(names)) if present[k]}
    return {"accuracy": round(float(inter.sum() / max(cm.sum(), 1)), 4), "miou": round(float(np.mean(list(iou.values()))), 4),
            "points": int(cm.sum()), "per_class_iou": iou, "confusion": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="paphos_bim")
    ap.add_argument("--classes", default="bim")
    ap.add_argument("--method", required=True)
    ap.add_argument("--inset", type=float, default=1.0)
    a = ap.parse_args()
    names = class_names(a.classes)
    n = len(names)
    gt_root = ground_truth_root(a.dataset)
    modality = dataset_modality(a.dataset)
    split = load_split(a.dataset)
    cms = {"inside": np.zeros((n, n + 1), np.int64), "outside": np.zeros((n, n + 1), np.int64)}
    per_item = {}
    for item in split["test"]:
        z = np.load(gt_root / item / f"{item}.npz")
        gt = z["label"].astype(np.int64)
        pred = np.load(results_dir(a.method, modality) / f"{item}_{a.classes}" / "labels.npy").astype(np.int64)
        inside = inside_mask(z["coord"], gt, names.index("roof"), a.inset)
        per_item[item] = {}
        for reg, mask in (("inside", inside), ("outside", ~inside)):
            mask = mask & (gt >= 0)
            p = np.where(pred[mask] < 0, n, pred[mask])  # undetermined -> last column, counted wrong
            cm = np.zeros((n, n + 1), np.int64)
            np.add.at(cm, (gt[mask], p), 1)
            cms[reg] += cm
            s = summary(cm, names)
            per_item[item][reg] = {k: s[k] for k in ("accuracy", "miou", "points")}
    out = {reg: summary(cm, names) for reg, cm in cms.items()}
    out["per_item"] = per_item
    path = results_dir(a.method, modality) / f"eval_{a.dataset}_{a.classes}_regions.json"
    path.write_text(json.dumps(out, indent=1))
    for reg in ("inside", "outside"):
        print(f"{a.method} {reg:8s}: accuracy {100 * out[reg]['accuracy']:.1f}, mIoU {100 * out[reg]['miou']:.1f} ({out[reg]['points'] / 1e6:.1f} M points)")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
