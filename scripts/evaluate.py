"""Score predicted mesh labels against ground truth with the ANNFASS paper's metrics
(Artopoulos et al. 2023, J. Cultural Heritage 63, Table 3).

    python evaluate.py --pairs pred1.ply gt1.ply [pred2.ply gt2.ply ...] --classes classes/annfass.json

Each .ply is a mesh with a per-face integer "label" property, using the class order of
the classes file (pred = results/<name>/mesh_labelled.ply). GT faces labelled -1
("undetermined") are ignored, as in the paper. Like the paper, every building is
sampled to 100K surface points and scored per point.

Metrics (as in the paper / PartNet):
    accuracy   correct points / labelled points, over all buildings
    part IoU   per label: IoU over all buildings' points, then mean over labels present
    shape IoU  per building: mean IoU over labels present in that building, then mean
"""
import argparse
import json

import numpy as np
import trimesh
from plyfile import PlyData


def face_labels(path):
    return np.asarray(PlyData.read(path)["face"].data["label"]).astype(np.int64)


def iou(gt, pred, c):
    inter = np.sum((gt == c) & (pred == c))
    union = np.sum((gt == c) | (pred == c))
    return inter / union if union else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="pred.ply gt.ply pairs")
    ap.add_argument("--classes", required=True)
    ap.add_argument("--points", type=int, default=100_000)
    args = ap.parse_args()
    assert len(args.pairs) % 2 == 0, "give pred/gt pairs"
    names = [c["name"] for c in json.load(open(args.classes))]

    all_gt, all_pred, shape_ious = [], [], []
    for pred_path, gt_path in zip(args.pairs[::2], args.pairs[1::2]):
        mesh = trimesh.load(gt_path, force="mesh", process=False)
        gt_f, pred_f = face_labels(gt_path), face_labels(pred_path)
        assert len(gt_f) == len(pred_f), f"{pred_path}: face count differs from ground truth"
        _, fi = trimesh.sample.sample_surface(mesh, args.points, seed=0)
        gt, pred = gt_f[fi], pred_f[fi]
        keep = gt >= 0
        gt, pred = gt[keep], pred[keep]
        present = np.unique(gt)
        s = np.nanmean([iou(gt, pred, c) for c in present])
        shape_ious.append(s)
        all_gt.append(gt)
        all_pred.append(pred)
        print(f"{pred_path}: accuracy {np.mean(gt == pred) * 100:.1f}  shape IoU {s * 100:.1f}")

    gt, pred = np.concatenate(all_gt), np.concatenate(all_pred)
    per_part = {names[c]: iou(gt, pred, c) for c in np.unique(gt)}
    print("\nper-part IoU:", {k: round(v * 100, 1) for k, v in per_part.items()})
    print(f"accuracy {np.mean(gt == pred) * 100:.1f} | shape IoU {np.nanmean(shape_ious) * 100:.1f} | "
          f"part IoU {np.nanmean(list(per_part.values())) * 100:.1f}")
    print("paper (MID-FC fine-tuned, 10 test buildings): accuracy 68.5 | shape IoU 24.8 | part IoU 28.0")


if __name__ == "__main__":
    main()
