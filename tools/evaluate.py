"""Score predicted mesh labels against ground truth (ANNFASS paper protocol).

    python tools/evaluate.py --classes annfass --pairs methods/<method>/results/<run>/mesh_labelled.ply gt/building.ply [...]

Each .ply is a mesh with a per-face integer "label" (class order of the class list);
ground-truth faces labelled -1 ("undetermined") are ignored. Like the paper, every
building is sampled to 100K surface points and scored per point. Metrics: see
segkit/metrics.py. Use --json to also save the numbers.
"""
import argparse
import json

import numpy as np
import trimesh
from plyfile import PlyData

from segkit.classes import class_names
from segkit.metrics import ANNFASS_PAPER, score


def face_labels(path):
    return np.asarray(PlyData.read(str(path))["face"].data["label"]).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="pred.ply gt.ply pairs")
    ap.add_argument("--classes", required=True, help="class list name or .json")
    ap.add_argument("--points", type=int, default=100_000)
    ap.add_argument("--json", default=None, help="write the metrics to this file")
    args = ap.parse_args()
    assert len(args.pairs) % 2 == 0, "give pred/gt pairs"
    names = class_names(args.classes)

    buildings = []
    for pred_path, gt_path in zip(args.pairs[::2], args.pairs[1::2]):
        mesh = trimesh.load(gt_path, force="mesh", process=False)
        gt_f, pred_f = face_labels(gt_path), face_labels(pred_path)
        assert len(gt_f) == len(pred_f), f"{pred_path}: face count differs from ground truth"
        _, fi = trimesh.sample.sample_surface(mesh, args.points, seed=0)
        buildings.append((gt_f[fi], pred_f[fi]))

    m = score(buildings, names)
    for (pred_path, _), b in zip(zip(args.pairs[::2], args.pairs[1::2]), m["per_building"]):
        print(f"{pred_path}: accuracy {b['accuracy'] * 100:.1f}  shape IoU {b['shape_iou'] * 100:.1f}")
    print("\nper-part IoU:", {k: round(v * 100, 1) for k, v in m["per_part_iou"].items()})
    print(f"accuracy {m['accuracy'] * 100:.1f} | shape IoU {m['shape_iou'] * 100:.1f} | part IoU {m['part_iou'] * 100:.1f}")
    p = ANNFASS_PAPER
    print(f"reference: {p['method']}: accuracy {p['accuracy'] * 100:.1f} | "
          f"shape IoU {p['shape_iou'] * 100:.1f} | part IoU {p['part_iou'] * 100:.1f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(m, f, indent=1)


if __name__ == "__main__":
    main()
