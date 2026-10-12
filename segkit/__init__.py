"""segkit: shared building blocks for point cloud / mesh segmentation methods.

io        read point clouds (PLY/LAS/LAZ/E57/TXT) and meshes (OBJ/GLB/PLY, FBX via Blender)
classes   load class lists from classes/*.json
labels    colour palette, mesh face voting, label propagation
render    virtual cameras and a GPU point-splatting renderer
viz       legends and preview images
outputs   write the standard result folder every method produces
metrics   accuracy / part IoU / shape IoU (ANNFASS paper protocol)
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METHODS_DIR = REPO_ROOT / "methods"
UNDETERMINED = -1  # label for points/faces with no class


def results_dir(method):
    """methods/<method>/results/: every method keeps its runs next to its code."""
    return METHODS_DIR / method / "results"
