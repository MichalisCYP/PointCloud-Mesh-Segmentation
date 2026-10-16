"""Feature probes: per-point features from a frozen model + one small classifier trained on the
labelled train buildings. Shared by the supervised methods so they differ only in the features.

    run_probe("dinov3_probe", extract_fn, dataset="annfass", classes="annfass")

extract_fn(mesh, xyz, rgb, normal) -> torch.Tensor (N, D) features for the N sampled points.

Meshes: points are sampled on the surface (with texture colour, face normals) and predictions are
voted back onto faces. Point clouds: a fixed random subset of the scan's own points is used and
predictions are spread to every point by nearest neighbour.

Pass 1, train items: sample points, extract features, keep a random subset with labels.
Then train an MLP (class-weighted cross-entropy). Pass 2, test items: extract features,
predict, write the standard result folder; finally score the split.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from plyfile import PlyData

from segkit import REPO_ROOT, dataset_modality, method_dir, results_dir
from segkit.classes import class_names
from scipy.spatial import cKDTree

from segkit.io import load_mesh, read_point_cloud, sample_mesh
from segkit.outputs import write_result

DEFAULTS = dict(points=300_000, train_points=40_000, hidden=256, epochs=30, lr=1e-3, batch=8192, seed=0)


def gt_face_labels(path):
    return np.asarray(PlyData.read(str(path))["face"].data["label"]).astype(np.int64)


def building_sample(gt_root, building, n, seed):
    """Mesh item: (mesh, xyz, face_index, rgb, normal, label) for n surface samples."""
    mesh = load_mesh(gt_root / building / f"{building}.glb")
    xyz, face_index, rgb = sample_mesh(mesh, n, seed=seed)
    if rgb is None:
        rgb = np.full((len(xyz), 3), 180, np.uint8)
    normal = np.asarray(mesh.face_normals[face_index], np.float32)
    label = gt_face_labels(gt_root / building / f"{building}_gt.ply")[face_index]
    return mesh, xyz, face_index, rgb, normal, label


def scene_sample(gt_root, scene, n, seed):
    """Point-cloud item: (full xyz, subset index, xyz, rgb, normal, label) for n random points."""
    full, rgb, normal, label = read_point_cloud(gt_root / scene / f"{scene}.npz")
    idx = np.sort(np.random.default_rng(seed).choice(len(full), min(n, len(full)), replace=False))
    rgb = rgb[idx] if rgb is not None else np.full((len(idx), 3), 180, np.uint8)
    if normal is None:
        raise SystemExit(f"{scene}: no normals in the scene file")
    return full, idx, full[idx], rgb, normal[idx].astype(np.float32), label[idx].astype(np.int64)


def load_item(gt_root, name, modality, n, seed):
    """Uniform view of a mesh building or a point-cloud scene for the probe."""
    if modality == "mesh":
        mesh, xyz, fi, rgb, normal, label = building_sample(gt_root, name, n, seed)
        return dict(mesh=mesh, face_index=fi, full=None, idx=None, xyz=xyz, rgb=rgb, normal=normal, label=label)
    full, idx, xyz, rgb, normal, label = scene_sample(gt_root, name, n, seed)
    return dict(mesh=None, face_index=None, full=full, idx=idx, xyz=xyz, rgb=rgb, normal=normal, label=label)


class MLP(nn.Module):
    def __init__(self, d_in, n_classes, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(self.norm(x))


def train_classifier(feats, labels, n_classes, cfg, log):
    dev = "cuda"
    x = torch.as_tensor(feats, dtype=torch.float16)
    y = torch.as_tensor(labels, dtype=torch.long)
    freq = torch.bincount(y, minlength=n_classes).float()
    w = torch.where(freq > 0, (freq.sum() / freq.clamp(min=1)) ** 0.5, torch.zeros_like(freq))  # sqrt inverse frequency
    w = w / w[freq > 0].mean()
    model = MLP(x.shape[1], n_classes, cfg["hidden"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    loss_fn = nn.CrossEntropyLoss(weight=w.to(dev))
    g = torch.Generator().manual_seed(cfg["seed"])
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(len(x), generator=g)
        total = 0.0
        model.train()
        for i in range(0, len(x), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            logits = model(x[idx].to(dev).float())
            loss = loss_fn(logits, y[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if ep % 5 == 0 or ep == cfg["epochs"] - 1:
            log(f"  epoch {ep + 1}/{cfg['epochs']}  loss {total / len(x):.3f}")
    return model.eval()


@torch.no_grad()
def predict(model, feats):
    out = []
    for i in range(0, len(feats), 65536):
        out.append(model(torch.as_tensor(feats[i:i + 65536]).cuda().float()).argmax(1).cpu())
    return torch.cat(out).numpy()


def run_probe(method, extract_fn, dataset="annfass", classes="annfass", cfg=None, info=None, cv=False):
    """Official split (train -> test), or with cv=True the dataset's cross-validation folds
    (<modality>/datasets/<dataset>/cv_folds.json): one classifier per fold, results tagged _cv."""
    cfg = {**DEFAULTS, **(cfg or {})}
    modality = dataset_modality(dataset)
    gt_root = REPO_ROOT / "data" / "ground_truth" / dataset
    split = json.loads((gt_root / "split.json").read_text())
    names = class_names(classes)
    work = method_dir(method, modality) / "data"
    work.mkdir(parents=True, exist_ok=True)
    tag = "_cv" if cv else ""
    log_path = results_dir(method, modality) / f"train_{dataset}_{classes}{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    if cv:
        folds_file = REPO_ROOT / modality / "datasets" / dataset / "cv_folds.json"
        everything = split["train"] + split["test"]
        folds = [(f["name"], [b for b in everything if b not in f["test"]], f["test"])
                 for f in json.loads(folds_file.read_text())["folds"]]
    else:
        folds = [("official", split["train"], split["test"])]
    log(f"== {method} on {dataset}{tag} ({time.strftime('%Y-%m-%d %H:%M')}) cfg={cfg}")
    torch.cuda.reset_peak_memory_stats()
    t_all, extract_times = time.time(), []

    def train_features(b):
        """Cached labelled subset of an item's features (same points whichever fold uses it)."""
        cache = work / f"train_{b}.npz"
        if not cache.exists():
            t = time.time()
            it = load_item(gt_root, b, modality, cfg["points"], cfg["seed"])
            feats, label = extract_fn(it["mesh"], it["xyz"], it["rgb"], it["normal"]), it["label"]
            extract_times.append(time.time() - t)
            keep = np.flatnonzero(label >= 0)
            keep = np.random.default_rng(cfg["seed"]).choice(keep, min(cfg["train_points"], len(keep)), replace=False)
            np.savez(cache, x=feats[keep].cpu().numpy().astype(np.float16), y=label[keep])
            log(f"[features] {b}: {feats.shape[1]}-d, {len(keep)} labelled points kept ({time.time() - t:.0f}s)")
        z = np.load(cache)
        return z["x"], z["y"]

    for fold_name, train, test in folds:
        if cv:
            log(f"-- fold '{fold_name}': train {len(train)}, test {len(test)}")
        xs, ys = zip(*(train_features(b) for b in train))
        x, y = np.concatenate(xs), np.concatenate(ys)
        log(f"training on {len(x)} points, {x.shape[1]}-d, classes present: {sorted(set(names[c] for c in np.unique(y)))}")
        model = train_classifier(x, y, len(names), cfg, log)
        if not cv:
            torch.save(model.state_dict(), work / f"classifier_{dataset}_{classes}.pt")

        for i, b in enumerate(test, 1):
            t = time.time()
            it = load_item(gt_root, b, modality, cfg["points"], cfg["seed"])
            t_ex = time.time()
            pred = predict(model, extract_fn(it["mesh"], it["xyz"], it["rgb"], it["normal"]))
            extract_times.append(time.time() - t_ex)
            xyz, mesh, fi = it["xyz"], it["mesh"], it["face_index"]
            if modality == "pointcloud":  # spread subset predictions to every point of the scan
                _, nn_ = cKDTree(it["xyz"]).query(it["full"], workers=-1)
                pred, xyz = pred[nn_], it["full"]
            out = results_dir(method, modality) / f"{b}_{classes}{tag}"
            write_result(out, xyz, pred, names, mesh=mesh, face_index=fi,
                         run_info={"method": method, "modality": modality, "dataset": dataset, "classes": classes,
                                   "fold": fold_name, "seconds": round(time.time() - t, 1),
                                   "input": f"data/ground_truth/{dataset}/{b}/{b}.{'glb' if modality == 'mesh' else 'npz'}",
                                   **cfg, **(info or {})})
            log(f"[test {i}/{len(test)}] {b}: done ({time.time() - t:.0f}s)")

    resources = {"method": method, "dataset": dataset + tag, "total_minutes": round((time.time() - t_all) / 60, 1),
                 "feature_seconds_per_item": round(float(np.mean(extract_times)), 1) if extract_times else None,
                 "items_extracted": len(extract_times),
                 "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "points_per_item": cfg["points"]}
    (results_dir(method, modality) / f"resources_{dataset}_{classes}{tag}.json").write_text(json.dumps(resources, indent=1))
    log(f"resources: {resources}")
    logf.close()

    subprocess.run([sys.executable, "-W", "ignore", str(REPO_ROOT / "tools" / "evaluate.py"), "--classes", classes,
                    "--dataset", dataset, "--method", method, "--split", "all" if cv else "test", "--tag", tag])
