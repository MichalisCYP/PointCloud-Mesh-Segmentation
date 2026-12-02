"""Turn a method's predictions on a whole scan into result folders for a dataset cut from that scan.

    .venv\\Scripts\\python.exe tools\\map_predictions.py --dataset paphos_bim --method utonia_finetune
        --run 51_030413_3235_Paphos_56_7_local_1Cm_merged_arch

Each ground-truth item (data/ground_truth/<dataset>/<item>/<item>.npz) stores source_index, its points'
indices in the full scan. The run's labels.npy (one label per scan point) is cut to those points and its
classes are mapped onto the dataset's class list (<modality>/datasets/<dataset>/mapping.json), giving
<modality>/methods/<method>/results/<item>_<classes>/labels.npy. Then score as usual:

    .venv\\Scripts\\python.exe tools\\evaluate.py --dataset paphos_bim --classes bim --method utonia_finetune
"""
import argparse
import json

import numpy as np

from segkit import REPO_ROOT, dataset_modality, results_dir
from segkit.classes import class_names
from segkit.datasets import ground_truth_root, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--run", required=True, help="result folder name of the whole-scan run, e.g. <scan>_<classes>")
    ap.add_argument("--classes", default="bim", help="target class list (the dataset's)")
    a = ap.parse_args()

    modality = dataset_modality(a.dataset)
    gt_root = ground_truth_root(a.dataset)
    run_dir = results_dir(a.method, modality) / a.run
    src_names = [v for _, v in sorted(json.loads((run_dir / "classes.json").read_text()).items(), key=lambda kv: int(kv[0]))]
    src_list = json.loads((run_dir / "run.json").read_text())["classes"]
    dst_names = class_names(a.classes)
    mapping = json.loads((REPO_ROOT / modality / "datasets" / a.dataset / "mapping.json").read_text())[src_list]
    lut = np.array([dst_names.index(mapping.get(n, "other")) for n in src_names] + [-1], np.int64)  # last: undetermined
    labels = np.load(run_dir / "labels.npy", mmap_mode="r")
    split = load_split(a.dataset)
    for item in split["train"] + split["test"]:
        idx = np.load(gt_root / item / f"{item}.npz")["source_index"]
        lab = np.asarray(labels[idx]).astype(np.int64)
        out = results_dir(a.method, modality) / f"{item}_{a.classes}"
        out.mkdir(parents=True, exist_ok=True)
        mapped = lut[np.where(lab < 0, len(src_names), lab)]
        np.save(out / "labels.npy", mapped)
        (out / "classes.json").write_text(json.dumps({i: n for i, n in enumerate(dst_names)}, indent=1))
        (out / "run.json").write_text(json.dumps({"method": a.method, "dataset": a.dataset, "classes": a.classes,
                                                  "from_run": a.run, "from_classes": src_list, "mapping": mapping}, indent=1))
        print(f"{item}: {len(idx):,} points -> {out}")


if __name__ == "__main__":
    main()
