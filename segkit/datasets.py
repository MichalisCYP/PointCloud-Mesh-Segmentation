"""Dataset locations, splits and cross-validation folds under data/ground_truth/<dataset>."""
import json

from . import REPO_ROOT


def ground_truth_root(dataset):
    """data/ground_truth/<dataset>/ (prepared scenes and split.json)."""
    return REPO_ROOT / "data" / "ground_truth" / dataset


def load_split(dataset):
    return json.loads((ground_truth_root(dataset) / "split.json").read_text())


def folds(dataset, modality, cv=False):
    """[(name, train, test), ...]: the official split, or the dataset's cross-validation folds.

    Cross-validation folds live in <modality>/datasets/<dataset>/cv_folds.json and train on every
    item not in their test list (official train and test together).
    """
    split = load_split(dataset)
    if not cv:
        return [("official", split["train"], split["test"])]
    everything = split["train"] + split["test"]
    path = REPO_ROOT / modality / "datasets" / dataset / "cv_folds.json"
    return [(f["name"], [b for b in everything if b not in f["test"]], f["test"])
            for f in json.loads(path.read_text())["folds"]]
