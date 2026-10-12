"""Transfer per-point predictions onto mesh faces (majority vote), for methods that
predict on points sampled from a mesh.

    python tools/points_to_mesh.py building.obj face_index.npy pred.npy out.ply [--classes annfass]

Faces without a sample take the label of the nearest labelled face. Writes a .ply with
per-face "label" + colour, and with --classes also a per-class .glb next to it.
"""
import argparse
from pathlib import Path

import numpy as np

from segkit.classes import class_names
from segkit.io import load_mesh
from segkit.labels import face_labels
from segkit.outputs import write_class_glb, write_labelled_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("face_index")
    ap.add_argument("pred")
    ap.add_argument("output")
    ap.add_argument("--classes", default=None)
    args = ap.parse_args()

    mesh = load_mesh(args.mesh)
    face_index = np.load(args.face_index)
    pred = np.load(args.pred)
    if pred.ndim > 1:  # logits / probabilities
        pred = pred.argmax(1)
    assert len(pred) == len(face_index), "prediction count must match sampled points"
    label, filled = face_labels(mesh, face_index, pred)
    write_labelled_mesh(mesh, label, args.output)
    if args.classes:
        write_class_glb(mesh, label, class_names(args.classes), Path(args.output).with_suffix(".glb"))
    print(f"{len(label)} faces labelled ({filled} filled from neighbours) -> {args.output}")


if __name__ == "__main__":
    main()
