"""Apply a fine-tuned Utonia model (segkit/methods/utonia_finetune.py) to any point cloud, e.g. our own scans.

    .venv-utonia\\Scripts\\python.exe tools\\apply_finetuned.py data\\raw\\scans\\AgiosSavvas.e57
        --model pointcloud\\methods\\utonia_finetune\\data\\model_arch_arch.pt --classes arch

Same input as at test time: a fixed random subset of --points points, normalised like the training
scenes, predicted in one pass, then spread to every point by nearest neighbour. Files without normals
(most E57 / LAS scans) get normals estimated from their 16 nearest neighbours, pointed away from the
cloud's centre and upwards on horizontal surfaces (right for roofs, ground and outer walls; inner
courtyard walls may end up flipped). No ground truth: the output is for visual checking.

Writes <modality>/methods/utonia_finetune/results/<name>_<classes>/ (standard result folder);
render it with tools/render_result.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import segkit.torch_scatter_shim  # noqa: F401
from segkit import results_dir
from segkit.classes import class_names
from segkit.io import read_point_cloud
from segkit.methods.utonia_finetune import Net, normalise
from segkit.outputs import write_result


def estimate_normals(xyz, k=16):
    _, nn = cKDTree(xyz).query(xyz, k=k, workers=-1)
    nb = xyz[nn] - xyz[nn].mean(1, keepdims=True)
    _, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    n = vecs[:, :, 0]  # smallest eigenvalue = surface normal
    out = xyz - xyz.mean(0)
    out[:, 2] = np.ptp(xyz[:, 2]) + 1.0  # bias upwards so horizontal surfaces face up
    n[(n * out).sum(1) < 0] *= -1
    return n.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cloud")
    ap.add_argument("--model", default="pointcloud/methods/utonia_finetune/data/model_arch_arch.pt")
    ap.add_argument("--classes", default="arch")
    ap.add_argument("--points", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    names = class_names(a.classes)
    full, rgb, normal, _ = read_point_cloud(a.cloud)
    print(f"read {len(full):,} points ({time.time() - t0:.0f}s)", flush=True)
    idx = np.sort(np.random.default_rng(a.seed).choice(len(full), min(a.points, len(full)), replace=False))
    xyz = full[idx]
    rgb = rgb[idx] if rgb is not None else np.full((len(idx), 3), 180, np.uint8)
    had_normals = normal is not None
    normal = normal[idx].astype(np.float32) if had_normals else estimate_normals(xyz)

    ckpt = torch.load(a.model, map_location="cpu", weights_only=False)
    net = Net(len(names), ckpt["cfg"]["hidden"]).cuda()
    net.encoder.load_state_dict(ckpt["encoder"])
    d_in = ckpt["head"]["norm.weight"].shape[0]
    net.build_head(d_in)
    net.head.load_state_dict(ckpt["head"])
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        pred = net(normalise(xyz, xyz.min(0), xyz.max(0)), rgb, normal).argmax(1).cpu().numpy()
    _, nn = cKDTree(xyz).query(full, workers=-1)
    labels = pred[nn]

    name = Path(a.cloud).stem
    out = results_dir("utonia_finetune", "pointcloud") / f"{name}_{a.classes}"
    counts = write_result(out, full, labels, names, run_info={
        "method": "utonia_finetune", "input": str(a.cloud).replace("\\", "/"), "classes": a.classes,
        "model": str(a.model).replace("\\", "/"), "points": a.points, "normals": "from file" if had_normals else "estimated (k=16)",
        "seconds": round(time.time() - t0, 1), "note": "no ground truth; visual check only"})
    share = {names[c]: round(100 * float((labels == c).mean()), 1) for c in range(len(names))}
    print(json.dumps(share), flush=True)
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
