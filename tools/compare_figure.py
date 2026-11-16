"""Side-by-side qualitative figures: ground truth | method 1 | method 2 | ... for every test item.

    python tools/compare_figure.py --dataset annfass --classes annfass
    python tools/compare_figure.py --dataset arch --classes arch --zoom 1.3

Same points, cameras and colours for every column (two viewpoints per item, one row each).
Meshes: points sampled on the ground-truth mesh, coloured by each method's per-face labels.
Point clouds: a fixed subset of the scan's points, coloured by each method's per-point labels.
Writes docs/figures/<dataset>/<item>.jpg (class colours), docs/figures/<dataset>/<item>_errors.jpg
(each method's points coloured right / wrong / undetermined) and the two legends.
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData

from segkit import REPO_ROOT, dataset_modality, results_dir
from segkit.classes import class_names
from segkit.io import load_mesh, read_point_cloud, sample_mesh
from segkit.labels import colors_for
from segkit.render import make_cameras, point_spacing, render

METHODS = [("sam3_multiview", "SAM 3 (zero-shot)"), ("dinov3_probe", "DINO + classifier"), ("utonia_probe", "Utonia + classifier"),
           ("fusion_probe", "Fusion + classifier"), ("utonia_finetune", "Utonia fine-tuned")]
# error maps: right / wrong / predicted undetermined; points without a ground-truth label are pale
ERR_COLORS = {"right": (46, 160, 67), "wrong": (215, 48, 39), "undetermined": (150, 150, 150), "no label": (230, 230, 230)}


def error_colors(pred, gt):
    rgb = np.empty((len(gt), 3), np.uint8)
    rgb[:] = ERR_COLORS["wrong"]
    rgb[pred == gt] = ERR_COLORS["right"]
    rgb[pred < 0] = ERR_COLORS["undetermined"]
    rgb[gt < 0] = ERR_COLORS["no label"]
    return rgb


def face_labels(path):
    return np.asarray(PlyData.read(str(path))["face"].data["label"]).astype(np.int64)


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--points", type=int, default=2_000_000)
    ap.add_argument("--tile", type=int, default=600)
    ap.add_argument("--zoom", type=float, default=1.0)
    args = ap.parse_args()

    modality = dataset_modality(args.dataset)
    gt_root = REPO_ROOT / "data" / "ground_truth" / args.dataset
    items = json.loads((gt_root / "split.json").read_text())["test"]
    names = class_names(args.classes)
    out_dir = REPO_ROOT / "docs" / "figures" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    head = font(26)

    for item in items:
        run = f"{item}_{args.classes}"
        if modality == "mesh":
            gt_ply = gt_root / item / f"{item}_gt.ply"
            mesh = load_mesh(gt_root / item / f"{item}.glb")
            xyz, fi, _ = sample_mesh(mesh, args.points, seed=1)
            cols = [("Ground truth", face_labels(gt_ply)[fi])]
            for m, title in METHODS:
                p = results_dir(m, modality) / run / "mesh_labelled.ply"
                if p.exists():
                    cols.append((title, face_labels(p)[fi]))
        else:
            full, _, _, gt = read_point_cloud(gt_root / item / f"{item}.npz")
            idx = np.random.default_rng(1).choice(len(full), min(args.points, len(full)), replace=False)
            xyz = full[idx]
            cols = [("Ground truth", gt[idx].astype(np.int64))]
            for m, title in METHODS:
                p = results_dir(m, modality) / run / "labels.npy"
                if p.exists():
                    cols.append((title, np.load(p, mmap_mode="r")[idx].astype(np.int64)))

        pts = xyz - xyz.mean(0)
        xyz_t = torch.as_tensor(pts, dtype=torch.float32, device="cuda")
        spacing = point_spacing(pts)
        cams = make_cameras(pts, "orbit", 50.0, 4, zoom=args.zoom, elevations=(30,))[0::2]  # two opposite views
        T, top = args.tile, 40
        gt_lab = cols[0][1]
        for suffix, panels in [("", [(t, colors_for(l)) for t, l in cols]),
                               ("_errors", [(cols[0][0], colors_for(gt_lab))] +
                                [(t, error_colors(l, gt_lab)) for t, l in cols[1:]])]:
            fig = Image.new("RGB", (T * len(panels), top + T * len(cams)), "white")
            d = ImageDraw.Draw(fig)
            for c, (title, rgb) in enumerate(panels):
                d.text((c * T + 12, 6), title, fill="black", font=head)
                rgb_t = torch.as_tensor(rgb, device="cuda")
                for r, cam in enumerate(cams):
                    img, _ = render(xyz_t, rgb_t, cam, T, spacing)
                    fig.paste(Image.fromarray(img), (c * T, top + r * T))
            fig.save(out_dir / f"{item}{suffix}.jpg", quality=90)
        print(f"{item}: {len(cols) - 1} methods -> {out_dir / (item + '.jpg')} (+ _errors.jpg)", flush=True)

    allnames = names + ["undetermined"]
    leg = Image.new("RGB", (260, 12 + 32 * len(allnames)), "white")
    d = ImageDraw.Draw(leg)
    for i, n in enumerate(allnames):
        y = 12 + 32 * i
        col = tuple(int(v) for v in colors_for([-1 if n == "undetermined" else i])[0])
        d.rectangle([12, y, 40, y + 24], fill=col, outline="black")
        d.text((50, y), n, fill="black", font=font(22))
    leg.save(out_dir / "legend.png")
    leg = Image.new("RGB", (260, 12 + 32 * len(ERR_COLORS)), "white")
    d = ImageDraw.Draw(leg)
    for i, (n, col) in enumerate(ERR_COLORS.items()):
        y = 12 + 32 * i
        d.rectangle([12, y, 40, y + 24], fill=col, outline="black")
        d.text((50, y), n, fill="black", font=font(22))
    leg.save(out_dir / "legend_errors.png")


if __name__ == "__main__":
    main()
