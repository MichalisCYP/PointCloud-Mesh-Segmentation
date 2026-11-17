import json

import numpy as np
from plyfile import PlyData

from segkit.outputs import LAS_CLASS_OFFSET, write_las, write_viewer_ply


def test_write_las_round_trip(tmp_path):
    import laspy

    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 50, (1000, 3)) + [500_000.0, 3_800_000.0, 10.0]  # UTM-like offsets
    rgb = rng.integers(0, 256, (1000, 3), dtype=np.uint8)
    labels = rng.integers(-1, 10, 1000)
    names = [f"c{i}" for i in range(10)]
    write_las(tmp_path / "x.laz", xyz, rgb, labels, names)

    las = laspy.read(tmp_path / "x.laz")
    assert len(las.points) == 1000
    assert np.allclose(np.c_[las.x, las.y, las.z], xyz, atol=1e-3)
    cls = np.asarray(las.classification)
    assert (cls[labels >= 0] == labels[labels >= 0] + LAS_CLASS_OFFSET).all()
    assert (cls[labels < 0] == 1).all()
    assert (np.asarray(las.segkit_label) == labels).all()
    assert (np.asarray(las.red) // 257 == rgb[:, 0]).all()
    vlr = [v for v in las.header.vlrs if v.user_id == "segkit"][0]
    assert json.loads(vlr.record_data)["3"] == "c3"


def test_write_las_without_colour(tmp_path):
    import laspy

    write_las(tmp_path / "x.laz", np.zeros((5, 3)), None, np.arange(5), list("abcde"))
    assert (np.asarray(laspy.read(tmp_path / "x.laz").red) == 180 * 257).all()


def test_viewer_ply_subsamples_and_centres(tmp_path):
    xyz = np.random.default_rng(1).uniform(1000, 1010, (5000, 3))
    labels = np.arange(5000) % 7
    write_viewer_ply(tmp_path / "v.ply", xyz, labels, max_points=1000)
    v = PlyData.read(str(tmp_path / "v.ply"))["vertex"]
    assert v.count == 1000
    assert abs(float(np.mean(v["x"]))) < 1.0  # centred
    assert set(np.unique(v["label"])) <= set(range(7))
