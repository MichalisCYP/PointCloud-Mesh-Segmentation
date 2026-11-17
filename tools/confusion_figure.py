"""Confusion-matrix figures for the slides, from the saved eval files.

Writes to docs/figures/confusion/:
  <dataset>_<method>.png    one large, readable matrix per method
  <dataset>_all.png         one matrix per method (same as the notebooks)
  paphos_bim.png            SAM 3 and the fine-tuned model scored against the BIM ground truth

Rows are the ground truth, columns the prediction (last column: undetermined), row-normalised to %.

    .venv\\Scripts\\python.exe tools\\confusion_figure.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segkit import REPO_ROOT  # noqa: E402
from segkit import report as R  # noqa: E402

OUT = REPO_ROOT / "docs/figures/confusion"
SETS = {  # name -> (modality folder, eval file, class list)
    "annfass": ("mesh", "eval_annfass_annfass.json", "annfass"),
    "arch": ("pointcloud", "eval_arch_arch.json", "arch"),
    "paphos_bim": ("pointcloud", "eval_paphos_bim_bim.json", "bim"),
}


def class_names(name):
    return [c["name"].replace("door_window", "door/window") for c in
            json.loads((REPO_ROOT / f"classes/{name}.json").read_text(encoding="utf-8"))]


def load(modality, fname, methods):
    out = {}
    for m in methods:
        p = REPO_ROOT / modality / "methods" / m / "results" / fname
        if p.exists():
            e = json.loads(p.read_text(encoding="utf-8-sig"))
            if "confusion" in e:
                out[m] = e
    return out


def matrix(ax, cm, names, title, show_from=5, fs=10):
    cm = np.asarray(cm, float)
    n = len(names)
    pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(pct, cmap=R._seq_cmap(), vmin=0, vmax=100, aspect="auto")
    for i in range(n):
        if cm[i].sum() == 0:
            continue
        for j in range(pct.shape[1]):
            if pct[i, j] >= show_from or i == j:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=fs,
                        color="white" if pct[i, j] > 55 else R.INK)
    ax.set_xticks(range(pct.shape[1]), names + ["undet."][: pct.shape[1] - n], rotation=60, ha="right", fontsize=fs + 1)
    ax.set_yticks(range(n), names, fontsize=fs + 1)
    ax.set_xlabel("predicted", fontsize=fs + 1)
    ax.set_ylabel("ground truth", fontsize=fs + 1)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=fs + 3, color=R.INK)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for ds, (mod, fname, cls) in SETS.items():
        names = class_names(cls)
        methods = ["sam3_multiview", "utonia_finetune"] if ds == "paphos_bim" else list(R.METHODS)
        ev = load(mod, fname, methods)
        if ds == "paphos_bim":
            fig, axes = plt.subplots(1, len(ev), figsize=(7.2 * len(ev), 6.4))
            for ax, m in zip(np.atleast_1d(axes), ev):
                matrix(ax, ev[m]["confusion"], names, R.METHODS[m][0])
            fig.tight_layout()
            fig.savefig(OUT / "paphos_bim.png", dpi=170, facecolor="white")
            plt.close(fig)
            continue
        n = len(names)
        for m in ev:  # one readable image per method
            fig, ax = plt.subplots(figsize=(0.44 * n + 2.0, 0.34 * n + 1.6))
            matrix(ax, ev[m]["confusion"], names, None)
            fig.tight_layout()
            fig.savefig(OUT / f"{ds}_{m}.png", dpi=170, facecolor="white")
            plt.close(fig)
        fig = R.confusion_heatmaps(ev, names, "")
        fig.savefig(OUT / f"{ds}_all.png", dpi=170, facecolor="white")
        plt.close(fig)
    print("written:", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
