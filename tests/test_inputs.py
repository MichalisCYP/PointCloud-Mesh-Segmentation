import zipfile

import pytest
import trimesh

from service.inputs import InputError, check_filename, prepare


def box_files(tmp_path, fmt):
    """A small textured-less box exported as gltf (with .bin) or obj (with .mtl)."""
    out = tmp_path / "src"
    out.mkdir()
    m = trimesh.creation.box()
    m.export(out / f"box.{fmt}")
    return out


def make_zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_check_filename():
    assert check_filename("Model.GLTF") == ".gltf"
    assert check_filename("scan.zip") == ".zip"
    with pytest.raises(InputError, match="unsupported"):
        check_filename("plan.dwg")


def test_zip_with_obj_and_mtl(tmp_path):
    src = box_files(tmp_path, "obj")
    job = tmp_path / "job"
    job.mkdir()
    files = {f"house/{p.name}": p.read_bytes() for p in src.iterdir()}
    files["readme.txt"] = b"not a point cloud, but also a candidate of lower priority"
    make_zip(job / "input.zip", files)
    rel, kind = prepare(job, job / "input.zip", 10**9)
    assert kind == "mesh" and rel == "model/house/box.obj"
    assert not (job / "input.zip").exists()


def test_zip_with_gltf_and_bin(tmp_path):
    src = box_files(tmp_path, "gltf")
    job = tmp_path / "job"
    job.mkdir()
    make_zip(job / "input.zip", {p.name: p.read_bytes() for p in src.iterdir()})
    rel, kind = prepare(job, job / "input.zip", 10**9)
    assert kind == "mesh" and rel.endswith("box.gltf")
    trimesh.load(job / rel, force="mesh")  # really loads with its buffers


def test_gltf_alone_reports_missing_files(tmp_path):
    src = box_files(tmp_path, "gltf")
    job = tmp_path / "job"
    job.mkdir()
    (job / "input.gltf").write_bytes((src / "box.gltf").read_bytes())
    with pytest.raises(InputError, match=r"\.zip"):
        prepare(job, job / "input.gltf", 10**9)


def test_gltf_with_embedded_buffers_is_fine(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "input.gltf").write_bytes(_embedded_gltf())
    rel, kind = prepare(job, job / "input.gltf", 10**9)
    assert kind == "mesh" and rel == "input.gltf"


def _embedded_gltf():
    import base64
    import json
    exported = trimesh.creation.box().export(file_type="gltf")  # {name: bytes}
    doc = json.loads(exported["model.gltf"])
    for b in doc["buffers"]:
        b["uri"] = "data:application/octet-stream;base64," + base64.b64encode(exported[b["uri"]]).decode()
    return json.dumps(doc).encode()


def test_zip_unsafe_paths_are_skipped(tmp_path):
    src = box_files(tmp_path, "obj")
    job = tmp_path / "job"
    job.mkdir()
    files = {"../evil.obj": (src / "box.obj").read_bytes(), "ok/box.obj": (src / "box.obj").read_bytes()}
    make_zip(job / "input.zip", files)
    rel, _ = prepare(job, job / "input.zip", 10**9)
    assert rel == "model/ok/box.obj"
    assert not (tmp_path / "evil.obj").exists()


def test_zip_without_a_model(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    make_zip(job / "input.zip", {"notes.docx": b"x", "photo.jpg": b"y"})
    with pytest.raises(InputError, match="no model"):
        prepare(job, job / "input.zip", 10**9)


def test_bad_zip_and_too_big(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "input.zip").write_bytes(b"not a zip")
    with pytest.raises(InputError, match="valid .zip"):
        prepare(job, job / "input.zip", 10**9)
    make_zip(job / "input.zip", {"a.obj": b"0" * 5000})
    with pytest.raises(InputError, match="unpacks"):
        prepare(job, job / "input.zip", 1000)
