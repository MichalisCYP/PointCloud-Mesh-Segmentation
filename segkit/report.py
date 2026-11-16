"""Helpers for the benchmark notebooks: load scores, tables and consistent charts.

Colours follow one fixed categorical order (method identity), with the paper/published
reference in neutral grey. Text stays in ink colours; values are in percent.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from segkit import REPO_ROOT, dataset_modality, results_dir

METHODS = {  # folder -> (label, colour)  fixed order, never re-ordered by rank
    "sam3_multiview": ("SAM 3 multi-view (zero-shot)", "#2a78d6"),
    "dinov3_probe": ("DINO + classifier", "#eb6834"),
    "utonia_probe": ("Utonia + classifier", "#1baf7a"),
    "fusion_probe": ("Fusion: DINO + Utonia + classifier", "#eda100"),
    "utonia_finetune": ("Utonia fine-tuned", "#7b4fc9"),
}
REFERENCE_COLOR = "#52514e"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def load_evals(dataset, classes, tag=""):
    """{method: eval dict} for the methods that have been scored on this benchmark (tag "_cv": cross-validation)."""
    out = {}
    for m in METHODS:
        p = results_dir(m, dataset_modality(dataset)) / f"eval_{dataset}_{classes}{tag}.json"
        if p.exists():
            out[m] = json.loads(p.read_text(encoding="utf-8-sig"))
    return out


def summary_table(evals, metrics, reference=None):
    """Rows = methods (+ reference), columns = metrics in %."""
    rows = []
    for m, e in evals.items():
        rows.append({"method": METHODS[m][0], **{label: round(100 * e[key], 1) for key, label in metrics.items()}})
    if reference:
        rows.append({"method": reference["method"], **{label: reference.get(label) for label in metrics.values()}})
    return pd.DataFrame(rows).set_index("method")


def per_class_table(evals, class_names):
    return pd.DataFrame({METHODS[m][0]: [round(100 * e["per_part_iou"].get(c, np.nan), 1) for c in class_names]
                         for m, e in evals.items()}, index=class_names)


def per_item_table(evals, key="accuracy", strip=""):
    first = next(iter(evals.values()))
    items = [b.replace(strip, "") for b in first["buildings"]]
    return pd.DataFrame({METHODS[m][0]: [round(100 * b[key], 1) for b in e["per_building"]]
                         for m, e in evals.items()}, index=items)


def significance_table(evals, key="accuracy", n_boot=10_000, seed=0):
    """How sure are we? Uses the per-item scores (one value per test building / scene), no retraining.

    For each method: mean per-item score with a 95% bootstrap range (resampling test items), then a paired
    comparison with the best method on the same items: mean difference, its 95% bootstrap range, on how many
    items it is better, and a Wilcoxon signed-rank p-value. A range that excludes 0 / a small p-value means the
    gap is consistent across items rather than driven by one or two of them.
    """
    from scipy.stats import wilcoxon
    scores = {m: 100 * np.array([b[key] for b in e["per_building"]]) for m, e in evals.items()}
    n = len(next(iter(scores.values())))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    best = max(scores, key=lambda m: scores[m].mean())
    rows = []
    for m, s in scores.items():
        lo, hi = np.percentile(s[idx].mean(1), [2.5, 97.5])
        row = {"method": METHODS[m][0], "mean per item": round(s.mean(), 1), "95% range": f"{lo:.1f} to {hi:.1f}"}
        if m != best:
            d = scores[best] - s
            dlo, dhi = np.percentile(d[idx].mean(1), [2.5, 97.5])
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            row.update({f"{METHODS[best][0]} better by": round(d.mean(), 1), "difference 95% range": f"{dlo:.1f} to {dhi:.1f}",
                        "items where it is better": f"{int((d > 0).sum())} of {n}", "Wilcoxon p": round(float(p), 3)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("method").fillna("")


def grouped_hbar(table, title, xlabel, reference=None, reference_label=None, height_per_row=0.42):
    """Horizontal grouped bars: one group per row of `table`, one bar per method column."""
    n_rows, n_cols = table.shape
    fig, ax = plt.subplots(figsize=(8.5, 0.6 + height_per_row * n_rows * max(n_cols, 1) / 2.2))
    band = 0.8 / n_cols
    y = np.arange(n_rows)
    for j, col in enumerate(table.columns):
        colour = next(c for lab, c in METHODS.values() if lab == col)
        ax.barh(y + (j - (n_cols - 1) / 2) * band, table[col].fillna(0), height=band * 0.85,
                color=colour, label=col, edgecolor="white", linewidth=1)
    if reference is not None:
        ax.axvline(reference, color=REFERENCE_COLOR, linewidth=1.5)
        ax.text(reference, -0.9, f" {reference_label}", color=MUTED, va="bottom", fontsize=9)
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07 - 0.5 / max(n_rows, 1)), ncol=n_cols, frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def class_distribution(gt_root, items, key, class_names, title):
    """Single-series bar chart of how much of the test set each class covers (%)."""
    total = np.zeros(len(class_names))
    for it in items:
        meta = json.loads((gt_root / it / "meta.json").read_text(encoding="utf-8-sig"))[key]
        total += np.array([meta.get(c, 0) for c in class_names], float)
    share = 100 * total / max(total.sum(), 1)
    fig, ax = plt.subplots(figsize=(8.5, 0.5 + 0.28 * len(class_names)))
    ax.barh(class_names, share, color=METHODS["sam3_multiview"][1], height=0.6)
    ax.invert_yaxis()
    ax.set_xlabel("share of test set (%)")
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(share):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=8, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    return fig, pd.Series(share.round(2), index=class_names, name="share %")


def repo_root():
    return REPO_ROOT


def run_settings(method, modality, run):
    p = results_dir(method, modality) / run / "run.json"
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}


SEQ_CMAP = None


def _seq_cmap():
    """Sequential single-hue ramp (light -> dark blue) for magnitudes."""
    global SEQ_CMAP
    if SEQ_CMAP is None:
        from matplotlib.colors import LinearSegmentedColormap
        SEQ_CMAP = LinearSegmentedColormap.from_list("blue", ["#f7f7f5", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
    return SEQ_CMAP


def confusion_heatmaps(evals, class_names, title):
    """One row-normalised confusion matrix per method (rows: ground truth, cols: prediction, last col: undetermined)."""
    ms = [m for m in evals if "confusion" in evals[m]]
    if not ms:
        print("no confusion matrices in the eval files (re-run tools/evaluate.py)")
        return None
    n = len(class_names)
    cols = min(2, len(ms))
    rows = -(-len(ms) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 0.42 * n * rows + 1.2), squeeze=False)
    labels_x = class_names + ["undet."]
    for ax, m in zip(axes.flat, ms):
        cm = np.asarray(evals[m]["confusion"], float)
        pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(pct, cmap=_seq_cmap(), vmin=0, vmax=100, aspect="auto")
        for i in range(n):
            for j in range(n + 1):
                if pct[i, j] >= 15 or (i == j and cm[i].sum() > 0):
                    ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if pct[i, j] > 55 else INK)
        ax.set_xticks(range(n + 1), labels_x, rotation=90, fontsize=8)
        ax.set_yticks(range(n), class_names, fontsize=8)
        ax.grid(False)
        ax.set_title(METHODS[m][0], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("ground truth", fontsize=8)
    for ax in list(axes.flat)[len(ms):]:
        ax.axis("off")
    fig.suptitle(title + "  (row-normalised %, numbers shown for the diagonal and cells >= 15%)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def resources_table(dataset, classes, tags=("", "_cv")):
    """Runtime / GPU memory per method from resources_*.json (probes) and run.json (SAM 3 runs)."""
    import glob
    modality = dataset_modality(dataset)
    rows = []
    for m in METHODS:
        for tag in tags:
            p = results_dir(m, modality) / f"resources_{dataset}_{classes}{tag}.json"
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8-sig"))
                train_min = sum(f.get("train_minutes", 0) for f in r.get("folds", [])) or None
                rows.append({"method": METHODS[m][0], "run": "official split" if not tag else "cross-validation",
                             "total minutes": r.get("total_minutes"), "of which training (min)": train_min,
                             "feature extraction s/item": r.get("feature_seconds_per_item", r.get("test_seconds_per_item")),
                             "peak GPU memory (GB)": r.get("peak_vram_gb"), "points/item": r.get("points_per_item")})
        runs = [json.loads(Path(f).read_text(encoding="utf-8-sig")) for f in glob.glob(str(results_dir(m, modality) / f"*_{classes}*" / "run.json"))]
        timed = [r for r in runs if r.get("seconds") and r.get("method") == "sam3_multiview"]
        if timed:
            rows.append({"method": METHODS[m][0], "run": f"{len(timed)} timed runs (no training)",
                         "total minutes": round(sum(r["seconds"] for r in timed) / 60, 1),
                         "feature extraction s/item": round(float(np.mean([r["seconds"] for r in timed])), 1),
                         "peak GPU memory (GB)": max(r.get("peak_vram_gb") or 0 for r in timed),
                         "points/item": "up to 6 M rendered"})
    return pd.DataFrame(rows).set_index(["method", "run"]) if rows else pd.DataFrame()


def environment_table():
    rows = {}
    for p in sorted((REPO_ROOT / "docs" / "environment").glob("*.json")):
        e = json.loads(p.read_text(encoding="utf-8-sig"))
        pk = e.get("packages", {})
        rows[e["environment"]] = {
            "GPU": f"{e.get('gpu', {}).get('name')} ({e.get('gpu', {}).get('memory')}, compute {e.get('gpu_capability')})",
            "driver / CUDA": f"{e.get('gpu', {}).get('driver')} / {e.get('torch_cuda')}",
            "OS / RAM": f"{e.get('os')} / {e.get('ram_gb')} GB",
            "Python / PyTorch": f"{e.get('python')} / {pk.get('torch')}",
            "key packages": ", ".join(f"{k} {v}" for k, v in pk.items() if k not in ("torch", "torchvision")),
            "third-party commits": ", ".join(f"{k}@{v}" for k, v in e.get("third_party_commits", {}).items()),
            "checkpoints (HF snapshot)": ", ".join(f"{k}@{v[0]}" for k, v in e.get("checkpoints", {}).items() if v),
            "Blender": ", ".join(e.get("blender", [])),
        }
    return pd.DataFrame(rows)
