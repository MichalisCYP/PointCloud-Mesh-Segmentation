"""Fusion probe: DINO (appearance) + Utonia (geometry) features on the SAME points, concatenated,
then the shared classifier (segkit/probe.py). Runs in .venv-utonia (spconv + transformers).

    .venv-utonia\\Scripts\\python.exe mesh\\methods\\fusion_probe\\segment.py          # ANNFASS
    .venv-utonia\\Scripts\\python.exe pointcloud\\methods\\fusion_probe\\segment.py    # ArCH (--cv for folds)

Motivation: per-class results show the two are complementary (DINO: towers, domes, ornament;
Utonia: floors, roofs, walls, columns).
"""
import argparse

import torch

import segkit.torch_scatter_shim  # noqa: F401
from segkit.methods.dinov3_probe import DinoLifter
from segkit.methods.utonia_probe import DIAG, SCALE, UtoniaFeatures
from segkit.probe import run_probe


class Fused:
    def __init__(self, backbone="dinov3"):
        self.dino = DinoLifter(backbone)
        self.utonia = UtoniaFeatures()
        self.name = f"{self.dino.name} + Pointcept/Utonia"

    def __call__(self, mesh, xyz, rgb, normal):
        a = self.dino(mesh, xyz, rgb, normal).float()
        b = self.utonia(mesh, xyz, rgb, normal).float()
        torch.cuda.empty_cache()
        return torch.cat([a, b], dim=1).half()


def main(dataset="annfass", classes="annfass", points=120_000):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=dataset)
    ap.add_argument("--classes", default=classes)
    ap.add_argument("--points", type=int, default=points)
    ap.add_argument("--backbone", choices=["dinov3", "dinov2"], default="dinov3")
    ap.add_argument("--cv", action="store_true")
    args = ap.parse_args()
    f = Fused(args.backbone)
    run_probe("fusion_probe", f, args.dataset, args.classes, cfg={"points": args.points},
              info={"backbone": f.name, "views": 36, "render_size": 1008, "diag": DIAG, "scale": SCALE}, cv=args.cv)
