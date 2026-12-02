"""segkit: shared building blocks for point cloud / mesh segmentation methods.

io        read point clouds (PLY/LAS/LAZ/E57/TXT) and meshes (OBJ/GLB/PLY, FBX via Blender)
classes   load class lists from classes/*.json
datasets  dataset roots, splits and cross-validation folds under data/ground_truth/
labels    colour palette, mesh face voting, label propagation
render    virtual cameras and a GPU point-splatting renderer
viz       legends and preview images
outputs   write the standard result folder every method produces
metrics   accuracy / part IoU / shape IoU (ANNFASS paper protocol)
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODALITIES = ("mesh", "pointcloud")
UNDETERMINED = -1  # label for points/faces with no class


def method_dir(method, modality):
    """<modality>/methods/<method>/ (modality: "mesh" or "pointcloud")."""
    assert modality in MODALITIES, modality
    return REPO_ROOT / modality / "methods" / method


def results_dir(method, modality):
    """<modality>/methods/<method>/results/: runs live next to the method, split by data type."""
    return method_dir(method, modality) / "results"


def dataset_modality(dataset):
    """Which modality folder holds <modality>/datasets/<dataset>/."""
    for m in MODALITIES:
        if (REPO_ROOT / m / "datasets" / dataset).is_dir():
            return m
    raise SystemExit(f"dataset {dataset!r} not found under mesh/datasets or pointcloud/datasets")
