"""Figure per building of a BIM-labelled dataset: scan colours | BIM ground truth | method 1 | method 2 ...

    .venv\\Scripts\\python.exe tools\\bim_figure.py --dataset paphos_bim

Rows: (1) outside view, (2) cut-away of the ground floor (points less than --cut m above the building's lowest
floor), both coloured by class; (3)-(4) the same views as error maps: green right, red wrong, grey undetermined
prediction, pale = not scored (no BIM surface within 5 cm). Same points and cameras in every column.
Reads data/ground_truth/<dataset>/<item>/<item>.npz and <method>/results/<item>_<classes>/labels.npy;
writes docs/figures/<dataset>/<item>.jpg and legend.png.
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from segkit import REPO_ROOT, dataset_modality, results_dir
from segkit.classes import class_names
from segkit.labels import colors_for
from segkit.render import make_cameras, point_spacing, render

METHODS = [("sam3_multiview", "SAM 3 (zero-shot)"), ("utonia_finetune", "Utonia fine-tuned on ArCH")]
ERR = {"right": (46, 160, 67), "wrong": (215, 48, 39), "undetermined": (150, 150, 150), "not scored": (232, 232, 232)}


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def errors(pred, gt):
    rgb = np.empty((len(gt), 3), np.uint8)
    rgb[:] = ERR["wrong"]
    rgb[pred == gt] = ERR["right"]
    rgb[pred < 0] = ERR["undetermined"]
    rgb[gt < 0] = ERR["not scored"]
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="paphos_bim")
    ap.add_argument("--classes", default="bim")
    ap.add_argument("--points", type=int, default=3_000_000)
    ap.add_argument("--tile", type=int, default=700)
    ap.add_argument("--zoom", type=float, default=1.25)
    ap.add_argument("--cut", type=float, default=2.0)
    a = ap.parse_args()
    names = class_names(a.classes)
    gt_root = REPO_ROOT / "data" / "ground_truth" / a.dataset
    modality = dataset_modality(a.dataset)
    out_dir = REPO_ROOT / "docs" / "figures" / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in json.loads((gt_root / "split.json").read_text())["test"]:
        z = np.load(gt_root / item / f"{item}.npz")
        idx = np.sort(np.random.default_rng(1).choice(len(z["label"]), min(a.points, len(z["label"])), replace=False))
        xyz, gt = z["coord"][idx], z["label"][idx].astype(np.int64)
        cols = [("Scan (original colours)", z["color"][idx], None), ("BIM ground truth", colors_for(gt), None)]
        for m, title in METHODS:
            p = np.load(results_dir(m, modality) / f"{item}_{a.classes}" / "labels.npy", mmap_mode="r")[idx].astype(np.int64)
            cols.append((title, colors_for(p), errors(p, gt)))
        pts = xyz - xyz.mean(0)
        floor = names.index("floor")
        z0 = np.percentile(pts[gt == floor, 2], 5) if (gt == floor).any() else np.percentile(pts[:, 2], 2)
        low = pts[:, 2] < z0 + a.cut
        spacing = point_spacing(pts)
        full_t = torch.as_tensor(pts, dtype=torch.float32, device="cuda")
        low_t = torch.as_tensor(pts[low], dtype=torch.float32, device="cuda")
        cam_out = make_cameras(pts, "orbit", 50.0, 4, zoom=a.zoom, elevations=(35,))[0]
        cam_cut = make_cameras(pts, "orbit", 50.0, 4, zoom=a.zoom, elevations=(70,))[0]
        rows = [("classes", full_t, None, cam_out), ("classes", low_t, low, cam_cut),
                ("errors", full_t, None, cam_out), ("errors", low_t, low, cam_cut)]
        T, top = a.tile, 44
        fig = Image.new("RGB", (T * len(cols), top + T * len(rows)), "white")
        d = ImageDraw.Draw(fig)
        for c, (title, cls_rgb, err_rgb) in enumerate(cols):
            d.text((c * T + 10, 10), title, fill="black", font=font(24))
            for r, (kind, pt, mask, cam) in enumerate(rows):
                rgb = err_rgb if (kind == "errors" and err_rgb is not None) else cls_rgb
                if kind == "errors" and err_rgb is None and c == 1:
                    rgb = cls_rgb
                rgb = rgb if mask is None else rgb[mask]
                img, _ = render(pt, torch.as_tensor(np.asarray(rgb), device="cuda"), cam, T, spacing)
                fig.paste(Image.fromarray(img), (c * T, top + r * T))
        for r, label in enumerate(["outside: classes", f"ground floor (cut at {a.cut:g} m): classes",
                                   "outside: right / wrong", "ground floor: right / wrong"]):
            d.text((8, top + r * T + 6), label, fill=(60, 60, 60), font=font(18))
        fig.save(out_dir / f"{item}.jpg", quality=90)
        print(f"wrote {out_dir / (item + '.jpg')}", flush=True)
    items = [(n, tuple(int(v) for v in colors_for([i])[0])) for i, n in enumerate(names)] + [("undetermined / not labelled", tuple(int(v) for v in colors_for([-1])[0]))]
    items += [(k, v) for k, v in ERR.items()]
    leg = Image.new("RGB", (330, 12 + 30 * len(items)), "white")
    d = ImageDraw.Draw(leg)
    for i, (n, col) in enumerate(items):
        y = 10 + 30 * i
        d.rectangle([10, y, 34, y + 22], fill=col, outline="black")
        d.text((44, y), n, fill="black", font=font(20))
    leg.save(out_dir / "legend.png")


if __name__ == "__main__":
    main()
