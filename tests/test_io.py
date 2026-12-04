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


def test_read_csv_with_header_row(tmp_path):
    path = tmp_path / "scan.csv"
    path.write_text("x,y,z,r,g,b\n1,2,3,10,20,30\n4,5,6,40,50,60\n")
    xyz, rgb, normal, label = read_point_cloud(path)
    assert xyz.shape == (2, 3) and np.allclose(xyz[1], [4, 5, 6])
    assert np.allclose(rgb, [[10, 20, 30], [40, 50, 60]])


def test_read_csv_with_semicolons(tmp_path):
    path = tmp_path / "scan.csv"
    path.write_text("x;y;z\n1;2;3\n4;5;6\n")
    xyz, rgb, normal, label = read_point_cloud(path)
    assert xyz.shape == (2, 3) and np.allclose(xyz[0], [1, 2, 3])
    assert rgb is None


def test_read_txt_with_tabs(tmp_path):
    path = tmp_path / "scan.txt"
    path.write_text("x\ty\tz\n1\t2\t3\n4\t5\t6\n")
    xyz, rgb, normal, label = read_point_cloud(path)
    assert xyz.shape == (2, 3) and np.allclose(xyz[1], [4, 5, 6])


def test_read_txt_rejects_text_that_is_not_points(tmp_path):
    path = tmp_path / "scan.txt"
    path.write_text("name,description\ntower,north\n")
    try:
        read_point_cloud(path)
    except ValueError as error:
        assert "expected numeric XYZ" in str(error)
    else:
        raise AssertionError("a text file without numeric rows must be rejected")
