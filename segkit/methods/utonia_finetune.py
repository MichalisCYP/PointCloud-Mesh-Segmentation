"""Utonia fine-tuned end to end (supervised, 3D geometry + colour) for meshes and point clouds.

Same inputs, normalisation, feature read-out and classifier head as utonia_probe, but the encoder is
trained too (lower learning rate than the head). Fair to the other methods: trains only on the
training split (or the cross-validation training folds), fixed number of steps, no tuning on test.

    .venv-utonia\\Scripts\\python.exe pointcloud\\methods\\utonia_finetune\\segment.py           # ArCH, official split
    .venv-utonia\\Scripts\\python.exe pointcloud\\methods\\utonia_finetune\\segment.py --cv      # ArCH, 5 folds
    .venv-utonia\\Scripts\\python.exe mesh\\methods\\utonia_finetune\\segment.py                 # ANNFASS

Training sample: each step takes one training item, draws a random subset with the same point count
used at test time (so the point density matches), then a sphere crop of --crop points around a
random point (to fit in GPU memory with gradients). Augmentation: rotation about z, flip, scale,
jitter, colour jitter. A crop that runs out of memory shrinks --crop by 20% and training continues.
"""
import argparse
import json
import math
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

import segkit.torch_scatter_shim  # noqa: F401  (Utonia imports torch_scatter)
from segkit import REPO_ROOT, dataset_modality, method_dir, results_dir
from segkit.classes import class_names
from segkit.methods.utonia_probe import DIAG, SCALE
from segkit.outputs import write_result
from segkit.probe import MLP, load_item

METHOD = "utonia_finetune"
DEFAULTS = dict(points=200_000, crop=16_000, steps=4000, accum=2, lr_head=1e-3, lr_enc=1e-4, weight_decay=0.02,
                warmup=200, hidden=256, pool_factor=4, seed=0)


def normalise(xyz, lo, hi):
    return (xyz - (lo + hi) / 2) * (DIAG / max(np.linalg.norm(hi - lo), 1e-9))


class Net(nn.Module):
    """Utonia encoder + the probe's MLP head on the upcast (two finest levels) features."""

    def __init__(self, n_classes, hidden):
        super().__init__()
        import utonia

        self.utonia = utonia
        self.encoder = utonia.load("utonia", repo_id="Pointcept/Utonia",
                                   custom_config=dict(enc_patch_size=[1024] * 5, enable_flash=False))
        self.transform = utonia.transform.default(SCALE)
        self.head = None
        self.n_classes, self.hidden = n_classes, hidden

    def features(self, coord, rgb, normal):
        point = self.transform({"coord": coord.astype(np.float32), "color": rgb.astype(np.float32),
                                "normal": normal.astype(np.float32)})
        inverse = torch.as_tensor(point["inverse"]).cuda()
        point = self.utonia.data.collate_fn([point])
        for k in point.keys():
            if isinstance(point[k], torch.Tensor):
                point[k] = point[k].cuda(non_blocking=True)
        point = self.encoder(point)
        for _ in range(2):
            parent, inv = point.pop("pooling_parent"), point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inv]], dim=-1)
            point = parent
        while "pooling_parent" in point.keys():
            parent, inv = point.pop("pooling_parent"), point.pop("pooling_inverse")
            parent.feat = point.feat[inv]
            point = parent
        return point.feat[inverse]

    def build_head(self, d_in):
        self.head = MLP(d_in, self.n_classes, self.hidden).cuda()

    def forward(self, coord, rgb, normal):
        f = self.features(coord, rgb, normal)
        return self.head(f.float())


def augment(xyz, rgb, normal, rng):
    a = rng.uniform(0, 2 * math.pi)
    c, s = math.cos(a), math.sin(a)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
    if rng.random() < 0.5:
        rot = rot @ np.diag([-1, 1, 1]).astype(np.float32)
    xyz = (xyz @ rot.T) * rng.uniform(0.9, 1.1)
    xyz = xyz + np.clip(rng.normal(0, 0.01, xyz.shape), -0.03, 0.03)
    normal = normal @ rot.T
    rgb = np.clip(rgb.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.normal(0, 8, 3), 0, 255)
    return xyz.astype(np.float32), rgb, normal.astype(np.float32)


class Pool:
    """A fixed random superset of points per training item, normalised like the test-time input."""

    def __init__(self, gt_root, names, modality, cfg, cache_dir, log):
        self.items = {}
        for b in names:
            f = cache_dir / f"pool_{b}_{cfg['points'] * cfg['pool_factor']}.npz"
            if not f.exists():
                t = time.time()
                it = load_item(gt_root, b, modality, cfg["points"] * cfg["pool_factor"], cfg["seed"] + 1)
                xyz = normalise(it["xyz"], it["xyz"].min(0), it["xyz"].max(0))
                np.savez(f, xyz=xyz.astype(np.float32), rgb=it["rgb"].astype(np.uint8),
                         normal=it["normal"].astype(np.float32), label=it["label"].astype(np.int64))
                log(f"[pool] {b}: {len(xyz)} points ({time.time() - t:.0f}s)")
            z = np.load(f)
            self.items[b] = {k: z[k] for k in z.files}
        self.names = list(names)

    def class_weights(self, n_classes):
        lab = np.concatenate([v["label"] for v in self.items.values()])
        freq = np.bincount(lab[lab >= 0], minlength=n_classes).astype(np.float64)
        w = np.where(freq > 0, np.sqrt(freq.sum() / np.maximum(freq, 1)), 0.0)
        return torch.tensor(w / w[freq > 0].mean(), dtype=torch.float32)

    def sample(self, rng, points, crop):
        it = self.items[self.names[rng.integers(len(self.names))]]
        n = len(it["xyz"])
        sub = rng.choice(n, min(points, n), replace=False)
        xyz = it["xyz"][sub]
        if crop < len(sub):
            _, nn_ = cKDTree(xyz).query(xyz[rng.integers(len(sub))], k=crop)
            sub = sub[nn_]
            xyz = it["xyz"][sub]
        xyz, rgb, normal = augment(xyz, it["rgb"][sub], it["normal"][sub], rng)
        return xyz, rgb, normal, it["label"][sub]


def train(pool, names, cfg, log):
    # On Windows the driver otherwise spills over-sized allocations into system RAM (100x slower);
    # with a cap PyTorch raises an out-of-memory error instead, and the crop shrinks.
    torch.cuda.set_per_process_memory_fraction(0.92)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    net = Net(len(names), cfg["hidden"]).cuda()
    xyz, rgb, normal, _ = pool.sample(rng, cfg["points"], 2048)
    with torch.no_grad():
        net.build_head(net.features(xyz, rgb, normal).shape[1])
    opt = torch.optim.AdamW([{"params": net.encoder.parameters(), "lr": cfg["lr_enc"]},
                             {"params": net.head.parameters(), "lr": cfg["lr_head"]}],
                            weight_decay=cfg["weight_decay"])
    base = [g["lr"] for g in opt.param_groups]
    loss_fn = nn.CrossEntropyLoss(weight=pool.class_weights(len(names)).cuda(), ignore_index=-1)
    scaler = torch.amp.GradScaler("cuda")
    crop, t0, run_loss, ooms = cfg["crop"], time.time(), [], 0
    net.train()
    for step in range(cfg["steps"]):
        f = (step + 1) / cfg["warmup"] if step < cfg["warmup"] else \
            0.5 * (1 + math.cos(math.pi * (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        opt.zero_grad(set_to_none=True)
        stepped = False
        for _ in range(cfg["accum"]):
            xyz, rgb, normal, label = pool.sample(rng, cfg["points"], crop)
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = net(xyz, rgb, normal)
                loss = loss_fn(logits.float(), torch.as_tensor(label).cuda())
                if not torch.isfinite(loss):
                    continue
                scaler.scale(loss / cfg["accum"]).backward()
                run_loss.append(loss.item())
                stepped = True
            except torch.OutOfMemoryError:
                ooms += 1
                logits = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                crop = int(crop * 0.8)
                stepped = False
                log(f"  out of memory at step {step}; crop now {crop} points")
                break
        if stepped:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        if (step + 1) % 50 == 0 or step == 0:
            el = time.time() - t0
            log(f"  step {step + 1}/{cfg['steps']}  loss {np.mean(run_loss[-100:]) if run_loss else float('nan'):.3f}  "
                f"{el / (step + 1):.2f} s/step  eta {el / (step + 1) * (cfg['steps'] - step - 1) / 60:.0f} min  "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB  crop {crop}")
    return net.eval(), {"final_crop": crop, "ooms": ooms, "train_minutes": round((time.time() - t0) / 60, 1)}


@torch.no_grad()
def predict(net, it):
    xyz = normalise(it["xyz"], it["xyz"].min(0), it["xyz"].max(0))
    with torch.autocast("cuda", dtype=torch.float16):
        return net(xyz, it["rgb"], it["normal"]).argmax(1).cpu().numpy()


def run(dataset, classes, cfg, cv=False, smoke=False):
    modality = dataset_modality(dataset)
    gt_root = REPO_ROOT / "data" / "ground_truth" / dataset
    split = json.loads((gt_root / "split.json").read_text())
    names = class_names(classes)
    work = method_dir(METHOD, modality) / "data"
    work.mkdir(parents=True, exist_ok=True)
    out_root = results_dir(METHOD, modality)
    out_root.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if smoke else ("_cv" if cv else "")
    logf = open(out_root / f"train_{dataset}_{classes}{tag}.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    if cv:
        everything = split["train"] + split["test"]
        folds = [(f["name"], [b for b in everything if b not in f["test"]], f["test"])
                 for f in json.loads((REPO_ROOT / modality / "datasets" / dataset / "cv_folds.json").read_text())["folds"]]
    else:
        folds = [("official", split["train"], split["test"])]
    if smoke:
        folds = [("smoke", folds[0][1][:2], folds[0][2][:1])]
    log(f"== {METHOD} on {dataset}{tag} ({time.strftime('%Y-%m-%d %H:%M')}) cfg={cfg}")
    torch.cuda.reset_peak_memory_stats()
    t_all, stats, test_secs = time.time(), [], []
    for fold_name, tr, te in folds:
        log(f"-- fold '{fold_name}': train {len(tr)}, test {len(te)}")
        pool = Pool(gt_root, tr, modality, cfg, work, log)
        net, st = train(pool, names, cfg, log)
        stats.append({"fold": fold_name, **st})
        if not cv and not smoke:
            torch.save({"encoder": net.encoder.state_dict(), "head": net.head.state_dict(), "cfg": cfg},
                       work / f"model_{dataset}_{classes}.pt")
        del pool
        for i, b in enumerate(te, 1):
            t = time.time()
            it = load_item(gt_root, b, modality, cfg["points"], cfg["seed"])
            pred = predict(net, it)
            test_secs.append(time.time() - t)
            xyz = it["xyz"]
            if modality == "pointcloud":
                _, nn_ = cKDTree(it["xyz"]).query(it["full"], workers=-1)
                pred, xyz = pred[nn_], it["full"]
            write_result(out_root / f"{b}_{classes}{tag}", xyz, pred, names, mesh=it["mesh"], face_index=it["face_index"],
                         run_info={"method": METHOD, "modality": modality, "dataset": dataset, "classes": classes,
                                   "fold": fold_name, "seconds": round(time.time() - t, 1),
                                   "backbone": "Pointcept/Utonia (fine-tuned)", "diag": DIAG, "scale": SCALE, **cfg})
            log(f"[test {i}/{len(te)}] {b}: done ({time.time() - t:.0f}s)")
        del net
        torch.cuda.empty_cache()
    res = {"method": METHOD, "dataset": dataset + tag, "total_minutes": round((time.time() - t_all) / 60, 1),
           "test_seconds_per_item": round(float(np.mean(test_secs)), 1) if test_secs else None,
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "points_per_item": cfg["points"],
           "folds": stats}
    (out_root / f"resources_{dataset}_{classes}{tag}.json").write_text(json.dumps(res, indent=1))
    log(f"resources: {res}")
    logf.close()
    if not smoke:
        subprocess.run([sys.executable, "-W", "ignore", str(REPO_ROOT / "tools" / "evaluate.py"), "--classes", classes,
                        "--dataset", dataset, "--method", METHOD, "--split", "all" if cv else "test", "--tag", tag])


def main(dataset="arch", classes="arch", points=200_000):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=dataset)
    ap.add_argument("--classes", default=classes)
    ap.add_argument("--points", type=int, default=points, help="points per item (same as the probe at test time)")
    ap.add_argument("--crop", type=int, default=DEFAULTS["crop"], help="points per training crop")
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--cv", action="store_true", help="cross-validation folds instead of the official split")
    ap.add_argument("--smoke", action="store_true", help="tiny run (2 train items, 1 test item, no scoring)")
    a = ap.parse_args()
    cfg = {**DEFAULTS, "points": a.points, "crop": a.crop, "steps": a.steps}
    run(a.dataset, a.classes, cfg, cv=a.cv, smoke=a.smoke)


if __name__ == "__main__":
    main()
