"""Reading point clouds and meshes into numpy / trimesh."""
import glob
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

POINT_CLOUD_EXTS = {".las", ".laz", ".e57", ".txt", ".csv", ".npz"}
BLENDER_EXTS = {".fbx", ".dae", ".usd", ".usda", ".usdc", ".usdz", ".abc"}
MESH_EXTS = {".obj", ".glb", ".gltf", ".stl", ".off"} | BLENDER_EXTS
INPUT_EXTS = POINT_CLOUD_EXTS | MESH_EXTS | {".ply"}


# ----------------------------------------------------------------------------- point clouds
def is_point_cloud(path):
    """True for point cloud files; a .ply counts as a mesh only if it has faces."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".ply":
        from plyfile import PlyData

        ply = PlyData.read(str(path))
        return not ("face" in ply and ply["face"].count > 0)
    return ext in POINT_CLOUD_EXTS


def read_point_cloud(path, label_field=None, txt_cols="x,y,z,r,g,b,label"):
    """Return (coord float64 (N,3), color uint8 (N,3) or None, normal or None, label or None)."""
    path = Path(path)
    ext = path.suffix.lower()
    reader = {".las": _read_las, ".laz": _read_las, ".e57": _read_e57,
              ".txt": _read_txt, ".csv": _read_txt, ".npz": _read_npz}.get(ext, _read_ply)
    coord, color, normal, label = reader(path, label_field, txt_cols)
    if color is not None:
        color = np.asarray(color).astype(np.uint8)
    return np.asarray(coord, np.float64), color, normal, label


def _read_ply(path, label_field, _):
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"].data
    names = set(v.dtype.names)
    coord = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    color = np.stack([v["red"], v["green"], v["blue"]], 1) if {"red", "green", "blue"} <= names else None
    normal = np.stack([v["nx"], v["ny"], v["nz"]], 1) if {"nx", "ny", "nz"} <= names else None
    label = np.asarray(v[label_field]) if label_field and label_field in names else None
    return coord, color, normal, label


def _read_las(path, label_field, _):
    import laspy

    las = laspy.read(str(path))
    coord = np.stack([las.x, las.y, las.z], 1)
    color = None
    if {"red", "green", "blue"} <= set(las.point_format.dimension_names):
        rgb = np.stack([las.red, las.green, las.blue], 1)
        color = (rgb >> 8) if rgb.max() > 255 else rgb  # LAS colour is often 16-bit
    label = np.asarray(las[label_field]) if label_field else None
    return coord, color, None, label


def _read_e57(path, *_):
    """All scans of an E57, moved into one coordinate frame with their poses."""
    import pye57

    e57 = pye57.E57(str(path))
    coords, colors = [], []
    for i in range(e57.scan_count):
        d = e57.read_scan(i, transform=True, colors=True, intensity=True, ignore_missing_fields=True)
        xyz = np.stack([d["cartesianX"], d["cartesianY"], d["cartesianZ"]], 1)
        if "colorRed" in d:
            rgb = np.stack([d["colorRed"], d["colorGreen"], d["colorBlue"]], 1)
        elif "intensity" in d:  # no RGB: grey from intensity
            it = d["intensity"].astype(np.float64)
            it = (it - np.percentile(it, 1)) / max(np.ptp(np.percentile(it, [1, 99])), 1e-9)
            rgb = np.repeat((np.clip(it, 0, 1) * 255)[:, None], 3, 1)
        else:
            rgb = np.full((len(xyz), 3), 180)
        ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0)  # drop invalid/zero returns
        coords.append(xyz[ok])
        colors.append(rgb[ok])
        print(f"  scan {i + 1}/{e57.scan_count}: {ok.sum()} points")
    rgb = np.concatenate(colors)
    if rgb.max() > 255:
        rgb = rgb / (256.0 if rgb.max() > 255 * 16 else rgb.max() / 255)
    return np.concatenate(coords), rgb, None, None


def _read_npz(path, *_):
    """Prepared benchmark scene (e.g. data/ground_truth/arch/<scene>/<scene>.npz)."""
    z = np.load(path)
    get = lambda k: z[k] if k in z.files else None
    return z["coord"], get("color"), get("normal"), get("label")


def _split(line, delimiter):
    return line.split(delimiter) if delimiter else line.split()


def _is_numeric_row(line, delimiter):
    fields = [f for f in _split(line, delimiter) if f.strip()]
    if len(fields) < 3:
        return False
    try:
        [float(f) for f in fields]
    except ValueError:
        return False
    return True


def _text_rows(path, limit=50):
    """Non-empty, non-comment lines: enough to sniff a delimiter and a header."""
    rows = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            rows.append(text)
            if len(rows) >= limit:
                break
    return rows


def _sniff_text(path):
    """(delimiter, skiprows) for a CSV/TXT point file: comma, semicolon, tab or spaces.

    Scanner exports vary: comma-separated with a header row, semicolon (European
    locales), tab, or plain whitespace. One header line is skipped when the first
    row is not numeric; anything else that does not parse is rejected with the
    offending line instead of numpy's bare conversion error.
    """
    rows = _text_rows(path)
    if not rows:
        raise ValueError(f"{path.name}: no point rows found")
    for delimiter in (",", ";", "\t", None):
        if all(_is_numeric_row(row, delimiter) for row in rows):
            return delimiter, 0
        if len(rows) > 1 and not _is_numeric_row(rows[0], delimiter) and all(
            _is_numeric_row(row, delimiter) for row in rows[1:]
        ):
            return delimiter, 1
    raise ValueError(f"{path.name}: expected numeric XYZ columns, got {rows[0][:60]!r}")


def _read_txt(path, _, cols):
    cols = cols.split(",")
    delimiter, skiprows = _sniff_text(path)
    data = np.atleast_2d(
        np.loadtxt(path, delimiter=delimiter, skiprows=skiprows, comments="#")
    )

    def get(*names):
        idx = [cols.index(n) for n in names if n in cols]
        return np.stack([data[:, i] for i in idx], 1) if len(idx) == len(names) and max(idx) < data.shape[1] else None

    label = data[:, cols.index("label")] if "label" in cols and cols.index("label") < data.shape[1] else None
    return get("x", "y", "z"), get("r", "g", "b"), get("nx", "ny", "nz"), label


# ----------------------------------------------------------------------------- meshes
GROUND_BAND = 0.12       # bottom slice of the bounding box that can hold a base plate
GROUND_FLAT = 0.7        # |normal . axis| above this counts as horizontal
GROUND_MIN_SHARE = 0.12  # share of the total area a base plate must cover to count

# Rotations that put X or Y up: rows are the new axes in terms of the old ones.
UP_ROTATIONS = {
    0: [[0, 0, -1], [0, 1, 0], [1, 0, 0]],   # X up -> +X becomes +Z
    1: [[1, 0, 0], [0, 0, -1], [0, 1, 0]],   # Y up -> +Y becomes +Z
}


def _base_plate_area(mesh, axis):
    """Area of horizontal faces inside the bottom slice along `axis` (a ground plate)."""
    low = mesh.bounds[0][axis]
    height = max(float(mesh.bounds[1][axis] - low), 1e-12)
    centre = mesh.triangles_center[:, axis]
    flat = np.abs(mesh.face_normals[:, axis]) > GROUND_FLAT
    return float(mesh.area_faces[flat & (centre < low + GROUND_BAND * height)].sum())


def base_plate_share(mesh, axis=2):
    """Share of the total area taken by a horizontal plate at the bottom of the box.

    ANNFASS buildings were cut out of the ground, so a large base here is terrain
    the models never saw; they label it with whatever class fits, usually roof.
    """
    total = float(mesh.area_faces.sum())
    if total <= 0:
        return 0.0
    return float(_base_plate_area(mesh, axis) / total)


def cut_base_plate(mesh, axis=2):
    """Remove the ground plate if there is one. Returns (mesh, removed share).

    Only horizontal faces inside the bottom slice go, and never more than three
    quarters of the mesh: a building that is mostly flat (a terrace, a ruin)
    keeps its geometry instead of being hollowed out.
    """
    share = base_plate_share(mesh, axis)
    if share < GROUND_MIN_SHARE:
        return mesh, 0.0
    low = mesh.bounds[0][axis]
    height = max(float(mesh.bounds[1][axis] - low), 1e-12)
    centre = mesh.triangles_center[:, axis]
    flat = np.abs(mesh.face_normals[:, axis]) > GROUND_FLAT
    keep = ~(flat & (centre < low + GROUND_BAND * height))
    if keep.sum() < 0.25 * len(mesh.faces):
        return mesh, 0.0
    out = mesh.copy()
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    return out, share


def detect_up_axis(mesh):
    """0/1/2 for the axis a mesh stands on, or None when nothing looks like a base plate.

    A building rests on a large, near-horizontal surface at the bottom of its bounding
    box; the axis with the biggest such surface is "up". Roofs are ignored because they
    sit at the top, and buildings cut out of the ground return None (nothing to rotate).
    """
    total = float(mesh.area_faces.sum())
    if total <= 0:
        return None
    areas = [_base_plate_area(mesh, axis) for axis in range(3)]
    best = int(np.argmax(areas))
    return best if areas[best] >= GROUND_MIN_SHARE * total else None


def orient_z_up(mesh, up="auto"):
    """Turn a mesh so +Z is up. Returns the mesh; `mesh.metadata["up_from"]` holds the
    axis that was rotated (0/1) or None when nothing changed.

    Z-up is what the datasets, the renderer and the models assume, but glTF/GLB files
    from Sketchfab and most web tools follow the glTF convention of +Y up, and nothing
    else in the pipeline converts them. `up` may be "auto", "x", "y", "z" or "none".
    """
    requested = {"x": 0, "y": 1, "z": 2, "none": 2}.get(str(up).lower())
    if str(up).lower() == "auto":
        axis = detect_up_axis(mesh)
    elif requested is None:
        raise ValueError(f"unknown up axis {up!r}: use auto, x, y, z or none")
    else:
        axis = requested
    mesh.metadata["up_from"] = axis if axis in (0, 1) else None
    if axis in (0, 1):
        matrix = np.eye(4)
        matrix[:3, :3] = np.asarray(UP_ROTATIONS[axis], dtype=np.float64)
        mesh.apply_transform(matrix)
    return mesh


def load_mesh(path, up="auto"):
    """trimesh.Trimesh (all parts merged), turned so +Z is up. FBX & co. go through Blender."""
    import trimesh

    path = Path(path)
    if path.suffix.lower() in BLENDER_EXTS:
        path = convert_with_blender(path)
    mesh = trimesh.load(path, force="mesh", process=False)
    material = getattr(mesh.visual, "material", None)
    if material is not None and not hasattr(material, "image") and hasattr(material, "to_simple"):
        mesh.visual.material = material.to_simple()  # glTF PBR -> texture trimesh can sample
    return orient_z_up(mesh, up)


def sample_mesh(mesh, n, seed=0):
    """(xyz, face_index, rgb-or-None) for n surface points. Fixed seed: same points every run."""
    import trimesh

    try:
        xyz, face_index, rgb = trimesh.sample.sample_surface(mesh, n, sample_color=True, seed=seed)
        rgb = np.asarray(rgb)[:, :3].astype(np.uint8)
    except Exception:  # no usable texture or vertex colours
        xyz, face_index = trimesh.sample.sample_surface(mesh, n, seed=seed)
        rgb = None
    return np.asarray(xyz, np.float64), face_index, rgb


def sample_mesh_points(mesh, n, seed=0, grey=180):
    """Surface samples with texture colour (grey if none) and the face normal at each sample."""
    xyz, face_index, rgb = sample_mesh(mesh, n, seed=seed)
    if rgb is None:
        rgb = np.full((len(xyz), 3), grey, np.uint8)
    normal = np.asarray(mesh.face_normals[face_index], np.float32)
    return xyz, face_index, rgb, normal


def find_blender():
    cands = [os.environ.get("BLENDER"), shutil.which("blender")]
    cands += sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"),
                    key=lambda p: [int(x) for x in re.findall(r"\d+", Path(p).parent.name)], reverse=True)
    cands += ["/usr/bin/blender", "/snap/bin/blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
    for c in cands:
        if c and Path(c).exists():
            return c
    raise SystemExit("FBX needs Blender: install it or set the BLENDER environment variable to blender.exe")


def convert_with_blender(path):
    """FBX & co. -> cached Z-up GLB next to the input (reused while newer than the source)."""
    path = Path(path)
    out = path.with_name(path.stem + ".converted.glb")
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        print(f"using cached conversion {out.name}")
        return out
    print(f"converting {path.name} -> {out.name} with Blender ...")
    script = Path(__file__).with_name("blender_convert.py")
    subprocess.run([find_blender(), "-b", "--factory-startup", "--python", str(script), "--",
                    str(path.resolve()), str(out.resolve())], check=True)
    return out


# File types the segmentation service and tools/apply_finetuned.py accept.
POINT_EXT = {".e57", ".las", ".laz", ".ply", ".txt", ".csv", ".npz"}
MESH_EXT = {".ply", ".obj", ".glb", ".gltf", ".stl", ".off", ".fbx", ".dae"}  # .gltf/.obj with sidecar files: upload as .zip


def input_kind(path):
    """'pointcloud' or 'mesh' from the extension (a .ply is a mesh only if it has faces)."""
    ext = Path(path).suffix.lower()
    if ext == ".ply":
        return "pointcloud" if is_point_cloud(path) else "mesh"
    if ext in POINT_EXT:
        return "pointcloud"
    if ext in MESH_EXT:
        return "mesh"
    raise ValueError(f"unsupported file type: {ext}")
