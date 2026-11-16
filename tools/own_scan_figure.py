"""Qualitative figure for one of our own scans (no ground truth): original colours | SAM 3 | Utonia fine-tuned.

    .venv\\Scripts\\python.exe tools\\own_scan_figure.py data\\raw\\scans\\AgiosSavvas.e57
    .venv\\Scripts\\python.exe tools\\own_scan_figure.py data\\raw\\scans\\51_030413_3235_Paphos_56_7_local_1Cm_merged.e57 --cutaway 2.2

Rows: two opposite views from above, plus with --cutaway H a view of only the points less than H metres above
the ground, from higher up, so rooms inside the buildings show. Same points, cameras and zoom in every column.
Each method keeps its own class list (SAM 3: ANNFASS, fine-tuned: ArCH); a legend sits under each column.
Reads the result folders <method>/results/<scan>_<classes>/labels.npy; writes docs/figures/own_scans/<scan>.jpg.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from segkit import REPO_ROOT, results_dir
from segkit.io import read_point_cloud
from segkit.labels import colors_for
from segkit.render import make_cameras, point_spacing, render

COLUMNS = [("sam3_multiview", "annfass", "SAM 3 (zero-shot, ANNFASS classes)"),
           ("utonia_finetune", "arch", "Utonia fine-tuned on ArCH (ArCH classes)")]


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def legend(names, labels, width, min_share=0.3):
    """Classes covering at least min_share % of the points, most frequent first, wrapped into rows."""
    counts = np.bincount(labels[labels >= 0], minlength=len(names))
    share = 100 * counts / max(len(labels), 1)
    items = [(names[i], share[i], tuple(int(v) for v in colors_for([i])[0])) for i in np.argsort(-share) if share[i] >= min_share]
    und = 100 * float((labels < 0).mean())
    if und >= min_share:
        items.append(("undetermined", und, tuple(int(v) for v in colors_for([-1])[0])))
    f, cell = font(20), 230
    per_row = max(1, width // cell)
    img = Image.new("RGB", (width, 12 + 30 * -(-len(items) // per_row)), "white")
    d = ImageDraw.Draw(img)
    for k, (n, s, col) in enumerate(items):
        x, y = 12 + (k % per_row) * cell, 8 + (k // per_row) * 30
        d.rectangle([x, y, x + 20, y + 20], fill=col, outline="black")
        d.text((x + 28, y), f"{n} {s:.0f}%", fill="black", font=f)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--points", type=int, default=3_000_000, help="points rendered (a fixed random subset)")
    ap.add_argument("--tile", type=int, default=800)
    ap.add_argument("--zoom", type=float, default=1.3)
    ap.add_argument("--cutaway", type=float, default=None, help="extra row: only points below this height above ground (m)")
    a = ap.parse_args()

    name = Path(a.scan).stem
    full, rgb, _, _ = read_point_cloud(a.scan)
    idx = np.sort(np.random.default_rng(1).choice(len(full), min(a.points, len(full)), replace=False))
    pts = full[idx] - full[idx].mean(0)
    cols = [("Scan (original colours)", rgb[idx] if rgb is not None else np.full((len(idx), 3), 180, np.uint8), None, None)]
    for m, classes, title in COLUMNS:
        res = results_dir(m, "pointcloud") / f"{name}_{classes}"
        lab = np.load(res / "labels.npy", mmap_mode="r")[idx].astype(np.int64)
        names = [v for _, v in sorted(json.loads((res / "classes.json").read_text()).items(), key=lambda kv: int(kv[0]))]
        cols.append((title, colors_for(lab), names, lab))

    xyz_t = torch.as_tensor(pts, dtype=torch.float32, device="cuda")
    spacing = point_spacing(pts)
    views = [(xyz_t, None, c) for c in make_cameras(pts, "orbit", 50.0, 4, zoom=a.zoom, elevations=(35,))[0::2]]
    if a.cutaway is not None:
        low = pts[:, 2] < np.percentile(pts[:, 2], 2) + a.cutaway
        cam = make_cameras(pts, "orbit", 50.0, 4, zoom=a.zoom, elevations=(65,))[1]
        views.append((torch.as_tensor(pts[low], dtype=torch.float32, device="cuda"), low, cam))

    T, top = a.tile, 46
    legends = [legend(c[2], c[3], T) if c[2] else Image.new("RGB", (T, 10), "white") for c in cols]
    leg_h = max(l.height for l in legends)
    fig = Image.new("RGB", (T * len(cols), top + T * len(views) + leg_h), "white")
    d = ImageDraw.Draw(fig)
    for c, (title, colours, _, _) in enumerate(cols):
        d.text((c * T + 12, 10), title, fill="black", font=font(24))
        for r, (pt, mask, cam) in enumerate(views):
            col = colours if mask is None else colours[mask]
            img, _ = render(pt, torch.as_tensor(np.asarray(col), device="cuda"), cam, T, spacing)
            fig.paste(Image.fromarray(img), (c * T, top + r * T))
        fig.paste(legends[c], (c * T, top + T * len(views)))
    if a.cutaway is not None:
        d.text((12, top + T * (len(views) - 1) + 8), f"cut-away: points below {a.cutaway:g} m above ground", fill="black", font=font(20))
    out = REPO_ROOT / "docs" / "figures" / "own_scans" / f"{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out, quality=90)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
