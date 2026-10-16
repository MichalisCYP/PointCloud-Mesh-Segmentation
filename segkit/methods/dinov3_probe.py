"""DINO multi-view probe (supervised, appearance) for meshes and point clouds.

Renders each building / scene from the same 36 orbit views as sam3_multiview, runs frozen DINOv3
(DINOv3 ViT-L/16; DINOv2-L as fallback while DINOv3 access is pending) on every view, and averages each 3D point's patch features over the views that see it
(z-buffer lifting). A small classifier (segkit/probe.py) is trained on the train buildings and
applied to the test buildings.

    .venv\\Scripts\\python.exe mesh\\methods\\dinov3_probe\\segment.py         # ANNFASS (DINOv3, else DINOv2)
    .venv\\Scripts\\python.exe pointcloud\\methods\\dinov3_probe\\segment.py   # ArCH
    ... --backbone dinov2   # force DINOv2
"""
import argparse

import numpy as np
import torch
from scipy.spatial import cKDTree

from segkit.probe import run_probe
from segkit.render import make_cameras, point_spacing, render

BACKBONES = {"dinov3": "facebook/dinov3-vitl16-pretrain-lvd1689m", "dinov2": "facebook/dinov2-large"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DinoLifter:
    def __init__(self, backbone="dinov3", size=1008, azimuths=12):
        from transformers import AutoModel

        try:
            self.name = BACKBONES[backbone]
            self.model = AutoModel.from_pretrained(self.name, torch_dtype=torch.float16)
        except OSError as e:  # gated / not authorised
            if backbone != "dinov3":
                raise
            print(f"DINOv3 not accessible ({type(e).__name__}); using DINOv2-L")
            self.name = BACKBONES["dinov2"]
            self.model = AutoModel.from_pretrained(self.name, torch_dtype=torch.float16)
        self.model = self.model.cuda().eval()
        self.patch = self.model.config.patch_size
        self.skip = 1 + getattr(self.model.config, "num_register_tokens", 0)
        self.size, self.azimuths = size, azimuths

    @torch.no_grad()
    def __call__(self, mesh, xyz, rgb, normal):
        pts = xyz - xyz.mean(0)
        xyz_t = torch.as_tensor(pts, dtype=torch.float32, device="cuda")
        rgb_t = torch.as_tensor(rgb, device="cuda")
        spacing = point_spacing(pts)
        cams = make_cameras(pts, "orbit", 50.0, self.azimuths)
        g = self.size // self.patch
        acc = count = None
        for cam in cams:
            img, idmap = render(xyz_t, rgb_t, cam, self.size, spacing)
            x = torch.as_tensor(img, device="cuda").permute(2, 0, 1)[None].float() / 255
            x = ((x - MEAN.cuda()) / STD.cuda()).half()
            tokens = self.model(pixel_values=x).last_hidden_state[0, self.skip:]  # (g*g, D)
            feat = tokens.view(g, g, -1)
            if acc is None:
                acc = torch.zeros((len(pts), feat.shape[-1]), device="cuda")
                count = torch.zeros(len(pts), device="cuda")
            hit = idmap >= 0
            py, px = torch.nonzero(hit, as_tuple=True)
            p = idmap[hit]
            acc.index_add_(0, p, feat[py // self.patch, px // self.patch].float())
            count.index_add_(0, p, torch.ones_like(p, dtype=count.dtype))
        seen = (count > 0).cpu().numpy()
        out = (acc / count.clamp(min=1).unsqueeze(1)).half().cpu()
        if (~seen).any():  # points no view saw: copy the nearest seen point
            _, nn = cKDTree(pts[seen]).query(pts[~seen], workers=-1)
            out[torch.as_tensor(~seen)] = out[torch.as_tensor(np.flatnonzero(seen)[nn])]
        return out


def main(dataset="annfass", classes="annfass"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=dataset)
    ap.add_argument("--classes", default=classes)
    ap.add_argument("--backbone", choices=list(BACKBONES), default="dinov3")
    ap.add_argument("--cv", action="store_true", help="cross-validation folds instead of the official split")
    args = ap.parse_args()
    lifter = DinoLifter(args.backbone)
    run_probe("dinov3_probe", lifter, args.dataset, args.classes,
              info={"backbone": lifter.name, "views": 36, "render_size": 1008}, cv=args.cv)


if __name__ == "__main__":
    main()
