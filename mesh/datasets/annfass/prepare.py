"""Build ANNFASS ground truth for evaluation.

    python mesh/datasets/annfass/prepare.py                 # the 10 test buildings
    python mesh/datasets/annfass/prepare.py --split all     # all 30
    python mesh/datasets/annfass/prepare.py --ids 14 25     # by number

For each building, picks the labelled FBX version in data/raw/annfass (binary FBX, preferring
_F > _F01 > _01F/_02F > _B > others), and writes data/ground_truth/annfass/<id>/:

    <id>.glb        textured mesh to run methods on (all parts joined, triangulated, Z-up)
    <id>_gt.ply     the same faces, in the order segkit.io.load_mesh returns them, with a
                    per-face "label" in classes/annfass.json order (-1 = undetermined)
    meta.json       source file, object-label mapping, class face counts, unmapped names

Labels are transferred by triangle centroid, so they match the faces methods see even if
the glTF loader reorders them. Uses Blender 5.1, falling back to 4.2 (5.1 crashes on some files).
"""
import argparse
import glob
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from segkit import REPO_ROOT
from segkit.classes import class_names
from segkit.io import load_mesh
from segkit.outputs import write_labelled_mesh

HERE = Path(__file__).resolve().parent
RAW = REPO_ROOT / "data" / "raw" / "annfass"
OUT = REPO_ROOT / "data" / "ground_truth" / "annfass"
PREFERENCE = [r"_F\.fbx$", r"_F01\.fbx$", r"_0\dF\.fbx$", r"_B\.fbx$", r"\.fbx$"]


def blenders():
    found = sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"),
                   key=lambda p: [int(x) for x in re.findall(r"\d+", Path(p).parent.name)], reverse=True)
    return found or ["blender"]


def pick_source(number):
    files = [f for f in RAW.rglob(f"{number}_*.fbx") if f.open("rb").read(18).startswith(b"Kaydara FBX Binary")]
    for pat in PREFERENCE:
        hits = sorted(f for f in files if re.search(pat, f.name))
        if hits:
            return hits[0]
    raise SystemExit(f"no binary FBX for building {number}")


def normalise(obj_name):
    """'Column__Venetian_.003' -> 'column'; 'Door_Frame_2' -> 'door_frame'."""
    s = re.sub(r"\.\d+$", "", obj_name).split("__")[0]
    s = re.sub(r"(_\d+)+$", "", s).strip("_ ")
    return s.lower()


def map_label(label, rules, names):
    for pattern, cls in rules:
        if re.search(pattern, label):
            return -1 if cls == "undetermined" else names.index(cls)
    return None  # unmapped


def export(src, prefix):
    for exe in blenders():
        r = subprocess.run([exe, "-b", "--factory-startup", "--python", str(HERE / "blender_export.py"), "--",
                            str(src), str(prefix)], capture_output=True, text=True, errors="replace")
        if r.returncode == 0 and Path(f"{prefix}.glb").exists():
            return Path(exe).parent.name
        print(f"  {Path(exe).parent.name} failed (exit {r.returncode}), trying next Blender")
    raise SystemExit(f"Blender export failed for {src}")


def prepare(building, rules, names, force=False):
    number = building[:2]
    out = OUT / building
    gt_path = out / f"{building}_gt.ply"
    if gt_path.exists() and not force:
        print(f"{building}: exists, skipping (--force to redo)")
        return
    out.mkdir(parents=True, exist_ok=True)
    src = pick_source(number)
    print(f"{building}: {src.relative_to(RAW)}")
    blender = export(src, out / building)

    faces = np.load(out / f"{building}_faces.npz")
    obj_names = [str(n) for n in faces["names"]]
    obj_label = [normalise(n) for n in obj_names]
    obj_class = [map_label(lab, rules, names) for lab in obj_label]
    unmapped = sorted({lab for lab, c in zip(obj_label, obj_class) if c is None})
    tri_class = np.array([-1 if c is None else c for c in obj_class])[faces["src_obj"]]

    mesh = load_mesh(out / f"{building}.glb")  # exactly as methods load it
    dist, nn = cKDTree(faces["centers"]).query(mesh.triangles_center, workers=-1)
    label = tri_class[nn]
    diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    bad = dist > 1e-4 * diag
    write_labelled_mesh(mesh, label, gt_path)

    counts = Counter(label.tolist())
    meta = {
        "building": building, "source": str(src.relative_to(REPO_ROOT)).replace("\\", "/"), "blender": blender,
        "faces": len(mesh.faces), "objects": len(obj_names),
        "face_counts": {(names[c] if c >= 0 else "undetermined"): int(n) for c, n in sorted(counts.items())},
        "label_map": dict(sorted(Counter(f"{lab} -> {names[c] if c is not None and c >= 0 else ('undetermined' if c == -1 else 'UNMAPPED')}"
                                         for lab, c in zip(obj_label, obj_class)).items())),
        "unmapped": unmapped,
        "centroid_match": {"max_rel_dist": float(dist.max() / diag), "faces_over_tolerance": int(bad.sum())},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"  {len(mesh.faces)} faces, {len(obj_names)} objects, unmapped: {unmapped or 'none'}, "
          f"centroid mismatches: {int(bad.sum())}")
    print("  ", {k: v for k, v in meta["face_counts"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "train", "all"], default="test")
    ap.add_argument("--ids", nargs="+", help="building numbers, e.g. 14 25")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    split = json.loads((HERE / "split.json").read_text())
    rules = json.loads((HERE / "label_map.json").read_text())["rules"]
    names = class_names("annfass")
    buildings = split["train"] + split["test"] if args.split == "all" else split[args.split]
    if args.ids:
        buildings = [b for b in split["train"] + split["test"] if b[:2] in {f"{int(i):02d}" for i in args.ids}]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text((HERE / "split.json").read_text())
    for b in sorted(buildings):
        prepare(b, rules, names, args.force)


if __name__ == "__main__":
    main()
