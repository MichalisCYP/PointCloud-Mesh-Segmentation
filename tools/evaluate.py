"""Score predicted mesh labels against ground truth (ANNFASS paper protocol).

Whole test split of a prepared dataset (the usual way):
    python tools/evaluate.py --classes annfass --dataset annfass --method sam3_multiview
    -> pairs <modality>/methods/<method>/results/<building>_<classes>/mesh_labelled.ply
       with data/ground_truth/<dataset>/<building>/<building>_gt.ply for every test building,
       and writes <modality>/methods/<method>/results/eval_<dataset>_<classes>.json
       (modality = where the dataset lives: mesh/datasets/ or pointcloud/datasets/)

Explicit pairs:
    python tools/evaluate.py --classes annfass --pairs pred1.ply gt1.ply [pred2.ply gt2.ply ...]

Each .ply is a mesh with a per-face integer "label" (class order of the class list);
ground-truth faces labelled -1 ("undetermined") are ignored. Like the paper, every
building is sampled to 100K surface points and scored per point. Metrics: segkit/metrics.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from plyfile import PlyData

from segkit import REPO_ROOT, dataset_modality, results_dir
from segkit.classes import class_names
from segkit.metrics import ANNFASS_PAPER, confusion, score


def face_labels(path):
    return np.asarray(PlyData.read(str(path))["face"].data["label"]).astype(np.int64)


def split_pairs(dataset, method, classes, split, tag=""):
    gt_root = REPO_ROOT / "data" / "ground_truth" / dataset
    sp = json.loads((gt_root / "split.json").read_text())
    buildings = sp["train"] + sp["test"] if split == "all" else sp[split]
    pairs, missing = [], []
    mesh = dataset_modality(dataset) == "mesh"
    for b in buildings:
        gt = gt_root / b / (f"{b}_gt.ply" if mesh else f"{b}.npz")
        pred = results_dir(method, dataset_modality(dataset)) / f"{b}_{classes}{tag}" / ("mesh_labelled.ply" if mesh else "labels.npy")
        if gt.exists() and pred.exists():
            pairs.append((pred, gt))
        else:
            missing.append(f"{b} ({'no prediction' if gt.exists() else 'no ground truth'})")
    return pairs, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", required=True, help="class list name or .json")
    ap.add_argument("--pairs", nargs="+", help="pred.ply gt.ply pairs")
    ap.add_argument("--dataset", help="prepared dataset in data/ground_truth/ (e.g. annfass)")
    ap.add_argument("--method", help="method folder name (with --dataset)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="", help="result-folder suffix, e.g. _cv")
    ap.add_argument("--points", type=int, default=100_000)
    ap.add_argument("--json", default=None, help="write the metrics to this file")
    args = ap.parse_args()
    names = class_names(args.classes)
    cls_tag = Path(args.classes).stem

    if args.dataset:
        assert args.method, "--dataset needs --method"
        pairs, missing = split_pairs(args.dataset, args.method, cls_tag, args.split, args.tag)
        if missing:
            print("skipped:", ", ".join(missing))
        args.json = args.json or str(results_dir(args.method, dataset_modality(args.dataset)) / f"eval_{args.dataset}_{cls_tag}{args.tag}.json")
    else:
        assert args.pairs and len(args.pairs) % 2 == 0, "give pred/gt pairs, or --dataset/--method"
        pairs = list(zip(args.pairs[::2], args.pairs[1::2]))
    assert pairs, "nothing to evaluate"

    buildings = []
    for pred_path, gt_path in pairs:
        if str(gt_path).endswith(".npz"):  # point cloud: every point, labels.npy vs scene labels
            gt_p, pred_p = np.load(gt_path)["label"].astype(np.int64), np.load(pred_path).astype(np.int64)
            assert len(gt_p) == len(pred_p), f"{pred_path}: point count differs from ground truth"
            buildings.append((gt_p, pred_p))
            continue
        mesh = trimesh.load(gt_path, force="mesh", process=False)
        gt_f, pred_f = face_labels(gt_path), face_labels(pred_path)
        assert len(gt_f) == len(pred_f), f"{pred_path}: face count differs from ground truth"
        _, fi = trimesh.sample.sample_surface(mesh, args.points, seed=0)
        buildings.append((gt_f[fi], pred_f[fi]))

    m = score(buildings, names)
    m["confusion"] = confusion(buildings, len(names)).tolist()  # rows: ground truth, cols: prediction (undetermined last)
    m["buildings"] = [str(Path(p).parent.name) for p, _ in pairs]
    for (pred_path, _), b in zip(pairs, m["per_building"]):
        print(f"{Path(pred_path).parent.name:48} accuracy {b['accuracy'] * 100:5.1f}  shape IoU {b['shape_iou'] * 100:5.1f}")
    print("\nper-part IoU:", {k: round(v * 100, 1) for k, v in m["per_part_iou"].items()})
    if str(pairs[0][1]).endswith(".npz"):  # point clouds: standard OA / mIoU naming
        print(f"\n{len(pairs)} scenes: OA {m['accuracy'] * 100:.1f} | mIoU {m['part_iou'] * 100:.1f} | "
              f"mean per-scene IoU {m['shape_iou'] * 100:.1f}")
    else:
        print(f"\n{len(pairs)} buildings: accuracy {m['accuracy'] * 100:.1f} | shape IoU {m['shape_iou'] * 100:.1f} | "
              f"part IoU {m['part_iou'] * 100:.1f}")
        p = ANNFASS_PAPER
        print(f"reference: {p['method']}: accuracy {p['accuracy'] * 100:.1f} | "
              f"shape IoU {p['shape_iou'] * 100:.1f} | part IoU {p['part_iou'] * 100:.1f}")
    if args.json:
        Path(args.json).write_text(json.dumps(m, indent=1))
        print(f"saved {args.json}")


if __name__ == "__main__":
    main()
