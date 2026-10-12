"""Legends and preview images of labelled results."""
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .labels import colors_for
from .render import make_cameras, point_spacing, render, to_z_up

LEGEND_WIDTH, ROW = 300, 32


def legend_image(names, counts, height=None):
    """Swatch + name + share of points per class, most frequent first.

    `names`/`counts` include a trailing "undetermined" entry (shown grey).
    """
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    counts = np.asarray(counts)
    total = max(int(counts.sum()), 1)
    order = sorted(range(len(names)), key=lambda i: -counts[i])
    img = Image.new("RGB", (LEGEND_WIDTH, height or 12 + ROW * len(names)), "white")
    d = ImageDraw.Draw(img)
    for row, i in enumerate(order):
        y = 12 + row * ROW
        col = tuple(int(v) for v in colors_for([-1 if names[i] == "undetermined" else i])[0])
        d.rectangle([12, y, 40, y + 24], fill=col, outline="black")
        pct = f"{100 * counts[i] / total:.1f}%" if counts[i] else "-"
        d.text((50, y), f"{names[i]}  {pct}", fill="black" if counts[i] else (160, 160, 160), font=font)
    return img


def label_counts(labels, n_classes):
    """Points per class plus a trailing count of undetermined (<0)."""
    labels = np.asarray(labels)
    return np.append(np.bincount(labels[labels >= 0], minlength=n_classes), np.sum(labels < 0))


def write_preview(out_dir, xyz, labels, class_names, up="z", tile=640, max_points=6_000_000):
    """preview.jpg (labels from 4 angles + legend) and legend.png in out_dir."""
    names = list(class_names) + ["undetermined"]
    counts = label_counts(labels, len(class_names))
    sel = np.arange(len(xyz))
    if len(sel) > max_points:
        sel = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
    pts = to_z_up(xyz[sel], up)
    pts = pts - pts.mean(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xyz_t = torch.as_tensor(pts, dtype=torch.float32, device=dev)
    rgb_t = torch.as_tensor(colors_for(labels[sel]), device=dev)
    spacing = point_spacing(pts)
    cams = make_cameras(pts, "orbit", 50.0, 4, elevations=(25,))
    grid = Image.new("RGB", (tile * 2 + LEGEND_WIDTH, max(tile * 2, 12 + ROW * len(names))), "white")
    for k, cam in enumerate(cams):
        img, _ = render(xyz_t, rgb_t, cam, tile, spacing)
        grid.paste(Image.fromarray(img), ((k % 2) * tile, (k // 2) * tile))
    grid.paste(legend_image(names, counts, grid.height), (tile * 2, 0))
    grid.save(out_dir / "preview.jpg", quality=92)
    legend_image(names, counts).save(out_dir / "legend.png")
    return dict(zip(names, counts.tolist()))
