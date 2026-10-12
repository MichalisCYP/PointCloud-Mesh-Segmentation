"""Convert a point cloud (.ply / .las / .laz / .e57 / .txt) into Pointcept format.

Examples:
    # labelled LAS scan, tiled for an 8 GB GPU
    python pointcloud/methods/ptv3_sonata/prepare_pointcloud.py church.las data/heritage/train --label-field classification --tile 10

    # ArCH-style text file: x y z r g b label (column order given explicitly)
    python pointcloud/methods/ptv3_sonata/prepare_pointcloud.py scene.txt data/heritage/train --txt-cols x,y,z,r,g,b,label --tile 10

    # unlabelled scan to predict on
    python pointcloud/methods/ptv3_sonata/prepare_pointcloud.py cloister.ply data/heritage/test --tile 10

The scene name is the input file stem. Big TLS scans: add --voxel 0.01 to thin
them first (the model works at 2 cm anyway).
"""
import argparse
from pathlib import Path

import numpy as np

from pointcept_format import save_scene, voxel_downsample
from segkit.io import read_point_cloud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("split_dir", help="e.g. data/heritage/train")
    ap.add_argument("--label-field", default=None, help="per-point label attribute in PLY/LAS")
    ap.add_argument("--txt-cols", default="x,y,z,r,g,b,label", help="column names for .txt/.csv")
    ap.add_argument("--voxel", type=float, default=None, help="pre-thin to this voxel size (m)")
    ap.add_argument("--tile", type=float, default=None, help="XY tile size in m (use ~10 on 8 GB)")
    ap.add_argument("--buffer", type=float, default=2.0, help="context border around each tile (m)")
    args = ap.parse_args()

    src = Path(args.input)
    coord, color, normal, label = read_point_cloud(src, args.label_field, args.txt_cols)
    print(f"{src.name}: {len(coord)} points")

    if args.voxel:
        keep = voxel_downsample(coord, args.voxel)
        coord, color, normal, label = (a[keep] if a is not None else None for a in (coord, color, normal, label))
        print(f"  thinned to {len(coord)} points at {args.voxel} m")

    n = save_scene(args.split_dir, src.stem, coord, color, normal, label, args.tile, args.buffer)
    print(f"  wrote {n} scene folder(s) to {args.split_dir} (labels={label is not None})")


if __name__ == "__main__":
    main()
