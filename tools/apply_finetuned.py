"""Apply a fine-tuned Utonia model (segkit/methods/utonia_finetune.py) to any point cloud or mesh, e.g. our own scans.

    .venv-utonia\\Scripts\\python.exe tools\\apply_finetuned.py data\\raw\\scans\\AgiosSavvas.e57

Point clouds use the model fine-tuned on ArCH, meshes the one fine-tuned on ANNFASS (see segkit/infer.py).
Point clouds: a fixed random subset of --points points, normalised like the training scenes, predicted in one pass,
then spread to every point by nearest neighbour. Files without normals (most E57 / LAS scans) get normals estimated
from their 16 nearest neighbours, pointed away from the cloud's centre and upwards on horizontal surfaces (right for
roofs, ground and outer walls; inner courtyard walls may end up flipped). No ground truth: the output is for visual
checking.

Writes <modality>/methods/utonia_finetune/results/<name>_<classes>/ (standard result folder, plus
points_labelled.las and viewer.ply for point clouds); render it with tools/render_result.py.
"""
import argparse
import json
from pathlib import Path

from segkit import results_dir
from segkit.infer import MODELS, FinetunedSegmenter, input_kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="point cloud (E57, LAS/LAZ, PLY, TXT, NPZ) or mesh (OBJ, GLB, PLY with faces, FBX)")
    ap.add_argument("--points", type=int, default=200_000, help="points predicted for a point cloud")
    ap.add_argument("--mesh-points", type=int, default=120_000, help="surface samples for a mesh")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    kind = input_kind(a.input)
    classes = MODELS[kind][1]
    out = results_dir("utonia_finetune", kind) / f"{Path(a.input).stem}_{classes}"
    seg = FinetunedSegmenter(kinds=(kind,))
    summary = seg.segment_file(a.input, out, progress=lambda s, f: print(f"[{f:4.0%}] {s}", flush=True),
                               points=a.points, mesh_points=a.mesh_points, seed=a.seed, kind=kind)
    print(json.dumps(summary["share_percent"]), flush=True)
    print(f"wrote {out} ({summary['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
