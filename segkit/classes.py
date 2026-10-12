"""Class lists live in classes/<name>.json: [{"name", "prompts", "weight"}, ...].

The order defines the label ids. "prompts" and "weight" are used by text-prompted
methods (e.g. sam3_multiview); other methods only need the names.
"""
import json
from pathlib import Path

from . import REPO_ROOT

CLASSES_DIR = REPO_ROOT / "classes"


def resolve(name_or_path):
    """'annfass' -> classes/annfass.json; a path is used as is."""
    p = Path(name_or_path)
    if p.suffix != ".json":
        p = CLASSES_DIR / f"{name_or_path}.json"
    if not p.exists():
        available = ", ".join(sorted(f.stem for f in CLASSES_DIR.glob("*.json")))
        raise SystemExit(f"class list {name_or_path!r} not found (available: {available})")
    return p


def load_classes(name_or_path):
    with open(resolve(name_or_path), encoding="utf-8") as f:
        return json.load(f)


def class_names(name_or_path):
    return [c["name"] for c in load_classes(name_or_path)]
