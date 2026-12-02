"""Run a method on every building of a prepared dataset split, then evaluate.

    python tools/run_dataset.py --method sam3_multiview --dataset annfass --classes annfass
    python tools/run_dataset.py --method sam3_multiview --dataset annfass --classes annfass --ids 14 -- --azimuths 8

Calls <modality>/methods/<method>/segment.py <building>.glb --classes <classes> [extra args after --] for each
building in data/ground_truth/<dataset>/split.json[<split>], skipping buildings that already have
results (unless --force), then runs tools/evaluate.py on the split. Logs go to
<modality>/methods/<method>/results/<building>_<classes>/run.log, where <modality> is the
folder holding the dataset (mesh/datasets/annfass -> mesh).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from segkit import REPO_ROOT, dataset_modality, method_dir, results_dir
from segkit.datasets import ground_truth_root, load_split


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ids", nargs="+", help="only these building numbers")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for result folders, e.g. _cv (keeps official results intact)")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)

    gt_root = ground_truth_root(args.dataset)
    sp = load_split(args.dataset)
    buildings = sp["train"] + sp["test"] if args.split == "all" else sp[args.split]
    if args.ids:
        buildings = [b for b in buildings if b[:2] in {f"{int(i):02d}" for i in args.ids}]
    modality = dataset_modality(args.dataset)
    script = method_dir(args.method, modality) / "segment.py"
    assert script.exists(), f"{script} not found: is {args.method} available for {modality}?"

    for i, b in enumerate(buildings, 1):
        glb = gt_root / b / (f"{b}.glb" if modality == "mesh" else f"{b}.npz")
        out = results_dir(args.method, modality) / f"{b}_{Path(args.classes).stem}{args.tag}"
        if not glb.exists():
            print(f"[{i}/{len(buildings)}] {b}: not prepared, skipping", flush=True)
            continue
        if (out / ("mesh_labelled.ply" if modality == "mesh" else "labels.npy")).exists() and not args.force:
            print(f"[{i}/{len(buildings)}] {b}: done already", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        t = time.time()
        print(f"[{i}/{len(buildings)}] {b} ...", flush=True)
        with open(out / "run.log", "w", encoding="utf-8") as log:
            r = subprocess.run([sys.executable, "-W", "ignore", str(script), str(glb), "--classes", args.classes,
                                "--out", str(out), *extra], stdout=log, stderr=subprocess.STDOUT)
        status = "ok" if r.returncode == 0 else f"FAILED (exit {r.returncode}), see {out / 'run.log'}"
        print(f"    {status} in {(time.time() - t) / 60:.1f} min", flush=True)

    if not args.no_eval:
        subprocess.run([sys.executable, "-W", "ignore", str(REPO_ROOT / "tools" / "evaluate.py"),
                        "--classes", args.classes, "--dataset", args.dataset, "--method", args.method,
                        "--split", args.split, "--tag", args.tag])


if __name__ == "__main__":
    main()
