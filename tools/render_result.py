"""High-resolution renders of any result folder (all points), with legend.

    python tools/render_result.py pointcloud/methods/sam3_multiview/results/AgiosSavvas_annfass --size 2400 --views 4 --zoom 1.3

Reads <result>/points_labelled.ply and classes.json; writes <result>/renders/view_XX.png
(each with the legend) and <result>/overview.jpg (all views in a grid).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData

from segkit.render import make_cameras, point_spacing, render
from segkit.viz import label_counts, legend_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--size", type=int, default=2400)
    ap.add_argument("--views", type=int, default=4, help="directions around the building, per elevation")
    ap.add_argument("--elev", type=float, nargs="+", default=[25.0, 50.0])
    ap.add_argument("--zoom", type=float, default=1.3)
    args = ap.parse_args()

    res = Path(args.result_dir)
    v = PlyData.read(str(res / "points_labelled.ply"))["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1)
    xyz = xyz - xyz.mean(0)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)
    labels = np.asarray(v["label"])
    print(f"{len(xyz)} points")

    class_names = list(json.load(open(res / "classes.json")).values())
    legend = legend_image(class_names + ["undetermined"], label_counts(labels, len(class_names)))
    sample = xyz[np.random.default_rng(1).choice(len(xyz), min(len(xyz), 5_000_000), replace=False)]
    spacing = point_spacing(sample) * min(1.0, len(sample) / len(xyz)) ** 0.5  # spacing of the full cloud

    xyz_t = torch.as_tensor(xyz, dtype=torch.float32, device="cuda")
    rgb_t = torch.as_tensor(rgb, device="cuda")
    cams = make_cameras(sample, "orbit", 50.0, args.views, zoom=args.zoom, elevations=args.elev)
    out = res / "renders"
    out.mkdir(exist_ok=True)
    thumbs = []
    for k, cam in enumerate(cams):
        img, _ = render(xyz_t, rgb_t, cam, args.size, spacing, max_splat=3)
        im = Image.fromarray(img)
        im.paste(legend, (args.size - legend.width - 10, 10))
        im.save(out / f"view_{k:02d}.png")
        thumbs.append(im.resize((800, 800)))
        print(f"  view {k + 1}/{len(cams)}")

    cols = min(4, len(thumbs))
    grid = Image.new("RGB", (800 * cols, 800 * -(-len(thumbs) // cols)), "white")
    for k, t in enumerate(thumbs):
        grid.paste(t, ((k % cols) * 800, (k // cols) * 800))
    grid.save(res / "overview.jpg", quality=90)
    print(f"done -> {out} and {res / 'overview.jpg'}")


if __name__ == "__main__":
    main()
