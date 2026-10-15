"""Utonia probe on ANNFASS meshes (supervised, 3D geometry + colour).

Frozen Utonia encoder (Pointcept, PTv3 backbone) on points sampled from each mesh (xyz, texture
colour, face normal), features upcast to full resolution, then the same small classifier as
dinov3_probe (segkit/probe.py). Runs in its own environment (.venv-utonia: spconv, Utonia).

    .venv-utonia\\Scripts\\python.exe mesh\\methods\\utonia_probe\\segment.py   # train + test + evaluate

ANNFASS meshes come in inconsistent units (0.4 to 80 units across), so each building is centred
and scaled to a fixed bounding-box diagonal before Utonia's transform.
"""
import argparse

import numpy as np
import torch

import segkit.torch_scatter_shim  # noqa: F401  (Utonia imports torch_scatter)
from segkit.probe import run_probe

DIAG = 30.0   # canonical building size (units) after normalisation
SCALE = 0.5   # Utonia transform scale (grid 0.01 / scale)


class UtoniaFeatures:
    def __init__(self):
        import utonia

        self.utonia = utonia
        self.model = utonia.load("utonia", repo_id="Pointcept/Utonia",
                                 custom_config=dict(enc_patch_size=[1024] * 5, enable_flash=False)).cuda().eval()
        self.transform = utonia.transform.default(SCALE)

    @torch.no_grad()
    def __call__(self, mesh, xyz, rgb, normal):
        lo, hi = xyz.min(0), xyz.max(0)
        coord = (xyz - (lo + hi) / 2) * (DIAG / max(np.linalg.norm(hi - lo), 1e-9))
        point = self.transform({"coord": coord.astype(np.float32), "color": rgb.astype(np.float32),
                                "normal": normal.astype(np.float32)})
        inverse = point["inverse"]
        point = self.utonia.data.collate_fn([point])
        for k in point.keys():
            if isinstance(point[k], torch.Tensor):
                point[k] = point[k].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):  # PTv3 supports AMP; ~2x faster on Turing
            point = self.model(point)
        point.feat = point.feat.float()
        if torch.isnan(point.feat).any():
            raise RuntimeError("NaN in Utonia features under fp16; rerun without autocast")
        for _ in range(2):  # upcast: concatenate the two finest levels (as in Utonia's demos)
            parent, inv = point.pop("pooling_parent"), point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inv]], dim=-1)
            point = parent
        while "pooling_parent" in point.keys():
            parent, inv = point.pop("pooling_parent"), point.pop("pooling_inverse")
            parent.feat = point.feat[inv]
            point = parent
        return point.feat[inverse.cuda() if isinstance(inverse, torch.Tensor) else torch.as_tensor(inverse).cuda()].half().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="annfass")
    ap.add_argument("--classes", default="annfass")
    args = ap.parse_args()
    run_probe("utonia_probe", UtoniaFeatures(), args.dataset, args.classes,
              cfg={"points": 80_000},  # PTv3 without FlashAttention is slow on Turing; 80k keeps a run ~1 min/building
              info={"backbone": "Pointcept/Utonia", "diag": DIAG, "scale": SCALE})


if __name__ == "__main__":
    main()
