"""Build ArCH ground truth for evaluation.

    python pointcloud/datasets/arch/prepare.py

Reads data/raw/ArCH/{Training,Test}/<scene>.txt (rows: x y z r g b label nx ny nz; labels 0-9 in
classes/arch.json order) and writes data/ground_truth/arch/<scene>/<scene>.npz with
coord (float64), color (uint8), normal (float32), label (int8), plus meta.json and split.json.
Methods read the .npz directly (segkit.io supports it); evaluation compares every point.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from segkit import REPO_ROOT
from segkit.classes import class_names

HERE = Path(__file__).resolve().parent
RAW = REPO_ROOT / "data" / "raw" / "ArCH"
OUT = REPO_ROOT / "data" / "ground_truth" / "arch"


def main():
    split = json.loads((HERE / "split.json").read_text())
    names = class_names("arch")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text((HERE / "split.json").read_text())
    for part, sub in (("train", "Training"), ("test", "Test")):
        for scene in split[part]:
            dst = OUT / scene / f"{scene}.npz"
            if dst.exists():
                print(f"{scene}: exists, skipping")
                continue
            t = time.time()
            a = pd.read_csv(RAW / sub / f"{scene}.txt", sep=" ", header=None, engine="c", dtype=np.float64).to_numpy()
            assert a.shape[1] >= 10, f"{scene}: expected 10 columns, got {a.shape[1]}"
            label = a[:, 6].astype(np.int8)
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dst, coord=a[:, :3], color=np.clip(a[:, 3:6], 0, 255).astype(np.uint8),
                     normal=a[:, 7:10].astype(np.float32), label=label)
            counts = np.bincount(label[label >= 0], minlength=len(names))
            meta = {"scene": scene, "split": part, "points": int(len(a)),
                    "extent": (a[:, :3].max(0) - a[:, :3].min(0)).round(2).tolist(),
                    "point_counts": {n: int(c) for n, c in zip(names, counts)}}
            (dst.parent / "meta.json").write_text(json.dumps(meta, indent=1))
            print(f"{scene}: {len(a):,} points, extent {meta['extent']} ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
