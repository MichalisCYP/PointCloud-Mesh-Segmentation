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
}
REFERENCE_COLOR = "#52514e"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def load_evals(dataset, classes):
    """{method: eval dict} for the methods that have been scored on this benchmark."""
    out = {}
    for m in METHODS:
        p = results_dir(m, dataset_modality(dataset)) / f"eval_{dataset}_{classes}.json"
        if p.exists():
            out[m] = json.loads(p.read_text())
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
        meta = json.loads((gt_root / it / "meta.json").read_text())[key]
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
    return json.loads(p.read_text()) if p.exists() else {}
