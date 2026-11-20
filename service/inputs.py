"""What an upload may be, and how a received upload becomes the input file of a job.

A model often comes as several files (a .gltf with .bin buffers and textures, an .obj with its .mtl and
images). Those are uploaded as one .zip: it is unpacked in the job folder and the main model or point
cloud inside it is used, with its companion files next to it.
"""
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

from segkit.io import MESH_EXT, POINT_EXT, input_kind

ARCHIVE_EXT = {".zip"}
UPLOAD_EXT = POINT_EXT | MESH_EXT | ARCHIVE_EXT
# which file in a zip is "the model": earlier extensions win; among equals, the largest file
MAIN_ORDER = [".glb", ".gltf", ".fbx", ".obj", ".dae", ".stl", ".off", ".e57", ".las", ".laz", ".ply", ".txt",
              ".csv", ".npz"]
MAX_ZIP_FILES = 5000


class InputError(ValueError):
    """The upload cannot be used; the message is shown to the user."""


def accepted_text():
    return (f"point clouds {' '.join(sorted(POINT_EXT))}; meshes {' '.join(sorted(MESH_EXT))}; "
            f"or a .zip of a model with its files (.gltf + .bin + textures, .obj + .mtl + textures)")


def check_filename(filename):
    """Return the lower-case extension of an allowed upload name, or raise InputError."""
    ext = Path(filename or "").suffix.lower()
    if ext not in UPLOAD_EXT:
        raise InputError(f"unsupported file type {ext or '(none)'!r}; accepted: {accepted_text()}")
    return ext


def missing_gltf_files(path):
    """Files a .gltf refers to (buffers, images) that are not next to it."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise InputError(f"not a valid .gltf file: {e}") from e
    missing = []
    for item in doc.get("buffers", []) + doc.get("images", []):
        uri = item.get("uri")
        if uri and not uri.startswith("data:") and not (Path(path).parent / unquote(uri)).is_file():
            missing.append(unquote(uri))
    return missing


def _unzip(archive, dest, max_bytes):
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as e:
        raise InputError("not a valid .zip file") from e
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > MAX_ZIP_FILES:
            raise InputError(f"the zip holds more than {MAX_ZIP_FILES} files")
        if sum(i.file_size for i in infos) > max_bytes:
            raise InputError(f"the zip unpacks to more than {max_bytes / 2**30:.0f} GB")
        for info in infos:
            rel = PurePosixPath(info.filename.replace("\\", "/"))
            if rel.is_absolute() or ".." in rel.parts or rel.parts[0] == "__MACOSX" or rel.name.startswith("._"):
                continue  # unsafe paths and macOS metadata are skipped
            target = (dest / Path(*rel.parts)).resolve()
            if root not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 8 << 20)


def _main_file(folder):
    cands = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in MAIN_ORDER
             and ".converted." not in p.name]
    if not cands:
        raise InputError(f"no model or point cloud found in the zip; accepted: {accepted_text()}")
    best = min(MAIN_ORDER.index(p.suffix.lower()) for p in cands)
    return max((p for p in cands if MAIN_ORDER.index(p.suffix.lower()) == best), key=lambda p: p.stat().st_size)


def prepare(job_dir, received, max_unpacked_bytes):
    """Turn the received upload (job_dir/input<ext>) into the job input.

    Returns (input path relative to job_dir, kind). Raises InputError with a message for the user.
    """
    job_dir, received = Path(job_dir), Path(received)
    ext = received.suffix.lower()
    if ext in ARCHIVE_EXT:
        model_dir = job_dir / "model"
        _unzip(received, model_dir, max_unpacked_bytes)
        received.unlink()
        main = _main_file(model_dir)
    else:
        main = received
    if main.suffix.lower() == ".gltf":
        missing = missing_gltf_files(main)
        if missing:
            shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
            raise InputError(f"this .gltf needs files that were not uploaded ({shown}). Upload one .zip with the "
                             f".gltf and those files, or export the model as a single .glb")
    try:
        kind = input_kind(main)
    except Exception as e:  # noqa: BLE001
        raise InputError(f"could not read the file: {e}") from e
    return main.relative_to(job_dir).as_posix(), kind
