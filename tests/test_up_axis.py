import numpy as np
import trimesh

from segkit.io import detect_up_axis, load_mesh, orient_z_up


def _building(up="z"):
    """A wide ground plate with a wall standing on it, optionally turned to Y-up."""
    plate = trimesh.creation.box(extents=[10.0, 10.0, 0.2])
    wall = trimesh.creation.box(extents=[10.0, 0.4, 5.0])
    wall.apply_translation([0.0, 0.0, 2.7])
    mesh = trimesh.util.concatenate([plate, wall])
    if up == "y":
        # apply the inverse of the Y-up -> Z-up rotation: +Y ends up as the up axis
        mesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]))
    return mesh


def test_detect_up_axis_from_ground_plate():
    assert detect_up_axis(_building("z")) == 2
    assert detect_up_axis(_building("y")) == 1


def test_detect_up_axis_none_without_a_ground_plate():
    assert detect_up_axis(trimesh.creation.icosphere(radius=1.0)) is None


def test_load_mesh_turns_a_y_up_glb_to_z_up(tmp_path):
    path = tmp_path / "yup.glb"
    _building("y").export(path)
    mesh = load_mesh(path)
    assert mesh.metadata["up_from"] == 1
    assert np.isclose(mesh.extents[2], 5.3)  # height is now along Z


def test_load_mesh_leaves_a_z_up_mesh_alone(tmp_path):
    path = tmp_path / "zup.glb"
    _building("z").export(path)
    mesh = load_mesh(path)
    assert mesh.metadata["up_from"] is None
    assert np.allclose(mesh.extents, [10.0, 10.0, 5.3], atol=1e-6)


def test_orient_z_up_overrides():
    forced = orient_z_up(_building("y"), up="y")
    assert forced.metadata["up_from"] == 1
    assert np.isclose(forced.extents[2], 5.3)  # height is now along Z
    kept = orient_z_up(_building("y"), up="none")
    assert kept.metadata["up_from"] is None
    assert np.isclose(kept.extents[1], 5.3)  # still Y-up
