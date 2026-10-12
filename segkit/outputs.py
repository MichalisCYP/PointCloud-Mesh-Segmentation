"""The standard result folder every method writes, so tools work on any method.

<mesh|pointcloud>/methods/<method>/results/<run>/
    labels.npy           int, one label per input point (meshes: per sampled point); -1 = undetermined
    points_labelled.ply  points coloured by class, with a "label" property
    mesh_labelled.ply    meshes only: per-face "label" + colour
    mesh_labelled.glb    meshes only: one named object per class (Blender / viewers)
    classes.json         label id -> class name
    preview.jpg          labels from 4 angles + legend
    legend.png
    run.json             method, input, class list, options
"""
import json
from pathlib import Path

import numpy as np
import trimesh

from .labels import colors_for, face_labels
from .viz import write_preview


def write_points_ply(path, xyz, labels):
    from plyfile import PlyData, PlyElement

    pts = np.empty(len(xyz), dtype=[("x", "f8"), ("y", "f8"), ("z", "f8"), ("red", "u1"), ("green", "u1"),
                                    ("blue", "u1"), ("label", "i4")])
    pts["x"], pts["y"], pts["z"] = np.asarray(xyz).T
    pts["red"], pts["green"], pts["blue"] = colors_for(labels).T
    pts["label"] = labels
    PlyData([PlyElement.describe(pts, "vertex")]).write(str(path))


def write_labelled_mesh(mesh, label, path):
    from plyfile import PlyData, PlyElement

    vertex = np.empty(len(mesh.vertices), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    vertex["x"], vertex["y"], vertex["z"] = np.asarray(mesh.vertices, np.float32).T
    rgb = colors_for(label)
    face = np.empty(len(mesh.faces), dtype=[("vertex_indices", "i4", (3,)), ("label", "i4"),
                                            ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    face["vertex_indices"] = mesh.faces
    face["label"] = label
    face["red"], face["green"], face["blue"] = rgb.T
    PlyData([PlyElement.describe(vertex, "vertex"), PlyElement.describe(face, "face")]).write(str(path))


def write_class_glb(mesh, label, names, path):
    """GLB with one named, coloured object per class (orbit / toggle classes in Blender)."""
    scene = trimesh.Scene()
    for c in np.unique(label):
        name = names[c] if 0 <= c < len(names) else "undetermined"
        part = mesh.submesh([np.flatnonzero(label == c)], append=True, repair=False)
        rgb = colors_for([c])[0]
        part.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=name, baseColorFactor=[int(rgb[0]), int(rgb[1]), int(rgb[2]), 255], roughnessFactor=0.9))
        scene.add_geometry(part, geom_name=name)
    scene.export(str(path))


def write_result(out_dir, xyz, labels, class_names, mesh=None, face_index=None, up="z", run_info=None):
    """Write the standard result folder; returns {class: point count}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(labels).astype(np.int64)
    np.save(out / "labels.npy", labels)
    write_points_ply(out / "points_labelled.ply", xyz, labels)
    with open(out / "classes.json", "w") as f:
        json.dump({i: n for i, n in enumerate(class_names)}, f, indent=1)
    if mesh is not None:
        flab, _ = face_labels(mesh, face_index, labels)
        write_labelled_mesh(mesh, flab, out / "mesh_labelled.ply")
        write_class_glb(mesh, flab, class_names, out / "mesh_labelled.glb")
    if run_info is not None:
        with open(out / "run.json", "w") as f:
            json.dump(run_info, f, indent=1, default=str)
    return write_preview(out, xyz, labels, class_names, up=up)
