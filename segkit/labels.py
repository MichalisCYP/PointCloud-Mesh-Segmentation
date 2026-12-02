"""Label colours, mesh face voting and label propagation."""
import numpy as np
from scipy.spatial import cKDTree

from . import UNDETERMINED

PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [128, 128, 128],
    [0, 128, 128], [170, 110, 40], [128, 0, 0], [0, 0, 128], [255, 250, 200],
    [40, 40, 40], [170, 255, 195], [128, 128, 0], [255, 215, 180], [220, 190, 255],
], np.uint8)
UNDETERMINED_COLOR = 190  # light grey


def colors_for(labels):
    """RGB per label; undetermined (<0) is light grey."""
    labels = np.asarray(labels)
    c = PALETTE[labels % len(PALETTE)].copy()
    c[labels < 0] = UNDETERMINED_COLOR
    return c


def read_face_labels(path):
    """Per-face integer "label" array from a .ply written by write_labelled_mesh or as ground truth."""
    from plyfile import PlyData

    return np.asarray(PlyData.read(str(path))["face"].data["label"]).astype(np.int64)


def spread_to_full(sub_xyz, full_xyz, labels):
    """Copy labels predicted on a subset to every point, each taking its nearest subset neighbour."""
    _, nn = cKDTree(sub_xyz).query(full_xyz, workers=-1)
    return np.asarray(labels)[nn]


def fill_from_neighbours(xyz, labels, missing=UNDETERMINED):
    """Give points labelled `missing` the label of their nearest point that has a label."""
    labels = labels.copy()
    known = labels != missing
    if known.any() and (~known).any():
        _, nn = cKDTree(xyz[known]).query(xyz[~known], workers=-1)
        labels[~known] = labels[known][nn]
    return labels


def face_labels(mesh, face_index, point_labels):
    """Majority vote of point labels per face; faces without votes copy the nearest voted face.

    Returns (face labels, number of faces filled from neighbours).
    """
    pred = np.asarray(point_labels).astype(np.int64)
    ok = pred >= 0
    n_faces, n_cls = len(mesh.faces), max(int(pred.max()) + 1, 1)
    votes = np.zeros((n_faces, n_cls), np.int64)
    np.add.at(votes, (face_index[ok], pred[ok]), 1)
    label = votes.argmax(1)
    empty = votes.sum(1) == 0
    if empty.any() and (~empty).any():
        centers = mesh.triangles_center
        _, nn = cKDTree(centers[~empty]).query(centers[empty])
        label[empty] = label[~empty][nn]
    return label, int(empty.sum())
