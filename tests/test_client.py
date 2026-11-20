"""service/client.py against the real API app (fake segmenter, in-process)."""
import time

import pytest
import trimesh
from fastapi.testclient import TestClient

from service.app import create_app
from service.client import SegkitClient, SegkitError

TOKEN = "test-token"


class FakeSegmenter:
    def segment_file(self, path, out_dir, progress=None, kind=None, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "classes.json").write_text('{"0": "wall"}')
        return {"kind": kind, "class_names": ["wall"], "share_percent": {"wall": 100.0}, "seconds": 0.1}


@pytest.fixture()
def seg(tmp_path):
    app = create_app(data_root=tmp_path / "svc", token=TOKEN, segmenter_factory=FakeSegmenter)
    with TestClient(app, headers={"X-Token": TOKEN}) as tc:
        c = SegkitClient("http://testserver", token=TOKEN)
        c.http = tc
        yield c


def test_single_file_and_download(seg, tmp_path):
    src = tmp_path / "pts.txt"
    src.write_text("1 2 3 10 20 30\n4 5 6 40 50 60\n")
    job = seg.create_job(src.name, src)
    done = seg.wait(job["id"], timeout=10, poll=0.05)
    assert done["result"]["share_percent"] == {"wall": 100.0}
    out = seg.download(job["id"], "classes.json", tmp_path / "dl" / "classes.json")
    assert out.read_text() == '{"0": "wall"}'
    with pytest.raises(SegkitError) as e:
        seg.download(job["id"], "nope.bin", tmp_path / "x")
    assert e.value.status == 404


def test_model_in_several_files(seg, tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    trimesh.creation.box().export(folder / "house.gltf")
    files = sorted(folder.iterdir())
    assert len(files) > 1  # .gltf + .bin
    job = seg.create_job_files(files)
    assert job["kind"] == "mesh"
    done = seg.wait(job["id"], timeout=10, poll=0.05)
    assert done["input"].endswith("house.gltf") and done["filename"] == "house.zip"


def test_gltf_without_its_files_is_refused(seg, tmp_path):
    trimesh.creation.box().export(tmp_path / "house.gltf")
    with pytest.raises(SegkitError) as e:
        seg.create_job("house.gltf", tmp_path / "house.gltf")
    assert e.value.status == 400 and ".zip" in str(e.value.detail)
