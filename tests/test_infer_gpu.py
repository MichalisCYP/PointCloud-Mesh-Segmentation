"""Real models on small inputs (GPU). Run with:  pytest tests -m gpu"""
import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from segkit import REPO_ROOT

pytestmark = pytest.mark.gpu
MESH = REPO_ROOT / "data/ground_truth/annfass/14_Stavros_tou_Misericou/14_Stavros_tou_Misericou.glb"
SCENE = REPO_ROOT / "data/ground_truth/arch/13_KAS_pavillion_2/13_KAS_pavillion_2.npz"


@pytest.fixture(scope="module")
def seg():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from segkit.infer import FinetunedSegmenter
    return FinetunedSegmenter()


@pytest.mark.skipif(not SCENE.exists(), reason="ArCH ground truth not prepared")
def test_point_cloud(seg, tmp_path):
    d = np.load(SCENE)
    idx = np.random.default_rng(0).choice(len(d["coord"]), 100_000, replace=False)
    v = np.empty(len(idx), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = d["coord"][idx].T
    v["red"], v["green"], v["blue"] = d["color"][idx].T
    src = tmp_path / "sample.ply"
    PlyData([PlyElement.describe(v, "vertex")]).write(str(src))
    stages = []
    s = seg.segment_file(src, tmp_path / "out", progress=lambda st, f: stages.append(st))
    labels = np.load(tmp_path / "out/labels.npy")
    assert s["kind"] == "pointcloud" and len(labels) == 100_000
    assert labels.min() >= 0 and labels.max() < len(s["class_names"]) == 10
    assert abs(sum(s["share_percent"].values()) - 100) < 0.5
    assert stages[-1] == "done" and "normals" in stages
    for f in ("points_labelled.laz", "viewer.ply", "preview.jpg", "run.json"):
        assert (tmp_path / "out" / f).is_file()


@pytest.mark.skipif(not MESH.exists(), reason="ANNFASS ground truth not prepared")
def test_mesh(seg, tmp_path):
    s = seg.segment_file(MESH, tmp_path / "out", mesh_points=20_000)
    assert s["kind"] == "mesh" and len(s["class_names"]) == 16 and s["faces"] > 0
    assert (tmp_path / "out/mesh_labelled.glb").is_file()
    assert len(np.load(tmp_path / "out/labels.npy")) == 20_000
