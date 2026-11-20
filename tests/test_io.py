import numpy as np

from segkit.io import read_point_cloud


def test_read_txt_xyzrgb_has_no_normals_or_label(tmp_path):
    path = tmp_path / "scan.txt"
    path.write_text("1 2 3 10 20 30\n4 5 6 40 50 60\n")
    xyz, rgb, normal, label = read_point_cloud(path)
    assert xyz.shape == (2, 3) and rgb.shape == (2, 3)
    assert normal is None and label is None
    assert np.allclose(rgb, [[10, 20, 30], [40, 50, 60]])


def test_read_txt_single_row(tmp_path):
    path = tmp_path / "one.txt"
    path.write_text("1 2 3\n")
    xyz, rgb, normal, label = read_point_cloud(path)
    assert xyz.shape == (1, 3) and rgb is None and normal is None and label is None
