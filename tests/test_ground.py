import numpy as np
import trimesh

from segkit.io import base_plate_share, cut_base_plate


def _building():
    plate = trimesh.creation.box(extents=[10.0, 10.0, 0.2])
    wall = trimesh.creation.box(extents=[9.0, 0.4, 5.0])
    wall.apply_translation([0.0, 0.0, 2.7])
    return trimesh.util.concatenate([plate, wall])


def test_base_plate_share_finds_a_ground_plane():
    share = base_plate_share(_building())
    assert 0.2 < share < 0.9


def test_base_plate_share_ignores_a_free_shape():
    assert base_plate_share(trimesh.creation.icosphere(radius=1.0)) < 0.12


def test_cut_base_plate_removes_the_ground_and_keeps_the_wall():
    mesh = _building()
    faces_before = len(mesh.faces)
    cut, share = cut_base_plate(mesh)
    assert share > 0.12
    assert 0 < len(cut.faces) < faces_before
    # what is left stands tall instead of lying on a slab
    assert cut.extents[2] > 4.0
    assert base_plate_share(cut) < 0.12


def test_cut_base_plate_leaves_a_mesh_without_a_plate_alone():
    mesh = trimesh.creation.icosphere(radius=1.0)
    cut, share = cut_base_plate(mesh)
    assert share == 0.0
    assert len(cut.faces) == len(mesh.faces)
    assert np.allclose(cut.extents, mesh.extents)
