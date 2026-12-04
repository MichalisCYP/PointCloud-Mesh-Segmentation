"""Segment any mesh or point cloud with the fine-tuned Utonia models (one file in, one result folder out).

Used by tools/apply_finetuned.py (command line) and by the web service (service/). The models are loaded once,
so a long-running process can segment many files:

    seg = FinetunedSegmenter()
    summary = seg.segment_file("scan.e57", "out_dir", progress=lambda stage, frac: print(stage, frac))

Point clouds use the model fine-tuned on ArCH (10 classes), meshes the one fine-tuned on ANNFASS (16 classes).
Point clouds: a fixed random subset is predicted in one pass and spread to every point by nearest neighbour;
files without normals get normals estimated from 16 neighbours. Meshes: surface samples with face normals and
texture colour, voted onto faces. Same inputs as at test time in the benchmarks.

Must run in .venv-utonia (needs utonia + spconv).
"""
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import segkit.torch_scatter_shim  # noqa: F401  (before utonia)
from segkit import REPO_ROOT
from segkit.classes import class_names
from segkit.io import (base_plate_share, cut_base_plate, input_kind, load_mesh,
                       read_point_cloud, sample_mesh_points)  # noqa: F401 (input_kind re-exported)
from segkit.labels import spread_to_full
from segkit.methods.utonia_finetune import Net, normalise
from segkit.outputs import write_las, write_result, write_viewer_ply

MODELS = {  # kind -> (checkpoint, class list)
    "pointcloud": (REPO_ROOT / "pointcloud/methods/utonia_finetune/data/model_arch_arch.pt", "arch"),
    "mesh": (REPO_ROOT / "mesh/methods/utonia_finetune/data/model_annfass_annfass.pt", "annfass"),
}
GREY = 180


def estimate_normals(xyz, k=16):
    """PCA normals from k neighbours, pointed away from the cloud's centre and upwards on horizontal surfaces."""
    _, nn = cKDTree(xyz).query(xyz, k=k, workers=-1)
    nb = xyz[nn] - xyz[nn].mean(1, keepdims=True)
    _, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    n = vecs[:, :, 0]  # smallest eigenvalue = surface normal
    out = xyz - xyz.mean(0)
    out[:, 2] = np.ptp(xyz[:, 2]) + 1.0  # bias upwards so horizontal surfaces face up
    n[(n * out).sum(1) < 0] *= -1
    return n.astype(np.float32)


def load_model(checkpoint, n_classes, device="cuda"):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = Net(n_classes, ckpt["cfg"]["hidden"]).to(device)
    net.encoder.load_state_dict(ckpt["encoder"])
    net.build_head(ckpt["head"]["norm.weight"].shape[0])
    net.head.load_state_dict(ckpt["head"])
    return net.eval()


class FinetunedSegmenter:
    def __init__(self, kinds=("pointcloud", "mesh"), device="cuda"):
        self.device = device
        self.nets, self.names, self.models = {}, {}, {}
        for k in kinds:
            ckpt, classes = MODELS[k]
            self.names[k] = class_names(classes)
            self.nets[k] = load_model(ckpt, len(self.names[k]), device)
            self.models[k] = {"checkpoint": str(ckpt.relative_to(REPO_ROOT)).replace("\\", "/"), "classes": classes}

    @torch.no_grad()
    def _predict(self, kind, xyz, rgb, normal):
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.nets[kind](normalise(xyz, xyz.min(0), xyz.max(0)), rgb, normal)
        return out.argmax(1).cpu().numpy()

    def segment_file(self, path, out_dir, progress=None, points=200_000, mesh_points=120_000,
                     seed=0, kind=None, ground="keep"):
        """Segment one file into out_dir (standard result folder + LAS / viewer files). Returns a summary dict."""
        def step(stage, frac):
            if progress:
                progress(stage, frac)

        t0, timings = time.time(), {}

        def tick(name):
            timings[name] = round(time.time() - t0 - sum(timings.values()), 1)

        kind = kind or input_kind(path)
        names = self.names[kind]
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        info = {"method": "utonia_finetune", "kind": kind, **self.models[kind], "input": Path(path).name, "seed": seed}

        if kind == "pointcloud":
            step("reading", 0.05)
            full, rgb, normal, _ = read_point_cloud(path)
            tick("read")
            idx = np.sort(np.random.default_rng(seed).choice(len(full), min(points, len(full)), replace=False))
            xyz = full[idx]
            full_rgb = rgb
            rgb = rgb[idx] if rgb is not None else np.full((len(idx), 3), GREY, np.uint8)
            had_normals = normal is not None
            step("normals", 0.25)
            normal = normal[idx].astype(np.float32) if had_normals else estimate_normals(xyz)
            tick("normals")
            step("predicting", 0.45)
            pred = self._predict(kind, xyz, rgb, normal)
            tick("predict")
            step("spreading", 0.6)
            labels = spread_to_full(xyz, full, pred)
            tick("spread")
            step("writing", 0.75)
            info.update(points=int(len(full)), predicted_points=int(len(idx)),
                        normals="from file" if had_normals else "estimated (k=16)")
            write_result(out, full, labels, names, run_info=info)
            write_las(out / "points_labelled.laz", full, full_rgb, labels, names)
            write_viewer_ply(out / "viewer.ply", full, labels, seed=seed)
        else:
            step("reading", 0.05)
            mesh = load_mesh(path)
            plate = base_plate_share(mesh)
            ground_state = "none"
            if ground == "cut":
                mesh, cut = cut_base_plate(mesh)
                ground_state = "cut" if cut else "kept"
            tick("read")
            step("sampling", 0.25)
            xyz, face_index, rgb, normal = sample_mesh_points(mesh, mesh_points, seed=seed, grey=GREY)
            tick("sample")
            step("predicting", 0.45)
            labels = self._predict(kind, xyz, rgb, normal)
            tick("predict")
            step("writing", 0.7)
            up_from = mesh.metadata.get("up_from")
            info.update(faces=int(len(mesh.faces)), predicted_points=int(len(xyz)),
                        up="Z" if up_from is None else f"{'XYZ'[up_from]}->Z",
                        base_plate=round(100 * plate, 1), ground=ground_state)
            write_result(out, xyz, labels, names, mesh=mesh, face_index=face_index, run_info=info)
        tick("write")
        step("done", 1.0)
        # share of points (meshes: of surface samples, i.e. of surface area) per class
        shares = {n: round(100 * float((labels == c).mean()), 1) for c, n in enumerate(names)}
        return {**info, "class_names": names, "share_percent": shares, "seconds": round(time.time() - t0, 1),
                "timings": timings}
