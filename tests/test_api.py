"""The service API with a fake segmenter (no GPU, no model)."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from service.app import create_app

TOKEN = "test-token"
H = {"X-Token": TOKEN}


class FakeSegmenter:
    def segment_file(self, path, out_dir, progress=None, kind=None, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        if "boom" in path.read_text(errors="ignore"):
            raise RuntimeError("fake failure")
        progress("predicting", 0.5)
        (out_dir / "labels.npy").write_bytes(b"x")
        (out_dir / "classes.json").write_text(json.dumps({"0": "wall"}))
        (out_dir / "secret.txt").write_text("not downloadable")
        return {"kind": kind, "class_names": ["wall"], "share_percent": {"wall": 100.0}, "seconds": 0.1}


@pytest.fixture()
def client(tmp_path):
    app = create_app(data_root=tmp_path, token=TOKEN, segmenter_factory=FakeSegmenter)
    with TestClient(app) as c:
        yield c


def wait(client, job_id, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/jobs/{job_id}", headers=H).json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def xyz_txt(text="1 2 3 10 20 30\n4 5 6 40 50 60\n"):
    return text.encode()


def test_token_required(client):
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs", headers={"X-Token": "wrong"}).status_code == 401
    assert client.get(f"/api/jobs?token={TOKEN}").status_code == 200


def test_upload_run_download(client):
    r = client.post("/api/jobs?filename=scan.txt", content=xyz_txt(), headers=H)
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["kind"] == "pointcloud" and job["size"] > 0
    j = wait(client, job["id"])
    assert j["status"] == "done", j
    assert j["result"]["share_percent"] == {"wall": 100.0}
    assert "labels.npy" in j["result"]["files"]
    f = client.get(f"/api/jobs/{job['id']}/files/classes.json", headers=H)
    assert f.status_code == 200 and f.json() == {"0": "wall"}
    assert client.get(f"/api/jobs/{job['id']}/files/secret.txt", headers=H).status_code == 404
    assert client.get(f"/api/jobs/{job['id']}/files/..%2Fjobs.db", headers=H).status_code == 404
    assert [x["id"] for x in client.get("/api/jobs", headers=H).json()] == [job["id"]]


def test_failure_is_reported(client):
    job = client.post("/api/jobs?filename=bad.txt", content=b"boom", headers=H).json()
    j = wait(client, job["id"])
    assert j["status"] == "failed" and "fake failure" in j["error"]


def test_rejects_bad_uploads(client):
    assert client.post("/api/jobs?filename=x.docx", content=b"abc", headers=H).status_code == 415
    assert client.post("/api/jobs?filename=x.txt", content=b"", headers=H).status_code == 400


def test_upload_size_limit(tmp_path):
    app = create_app(data_root=tmp_path, token=TOKEN, segmenter_factory=FakeSegmenter, max_upload_gb=1e-6)
    with TestClient(app) as c:
        assert c.post("/api/jobs?filename=x.txt", content=b"0" * 5000, headers=H).status_code == 413
        assert c.get("/api/jobs", headers=H).json() == []


def test_unknown_job_and_delete(client):
    assert client.get("/api/jobs/nope", headers=H).status_code == 404
    job = client.post("/api/jobs?filename=scan.txt", content=xyz_txt(), headers=H).json()
    wait(client, job["id"])
    assert client.delete(f"/api/jobs/{job['id']}", headers=H).status_code == 200
    assert client.get(f"/api/jobs/{job['id']}", headers=H).status_code == 404


def test_info_and_page(client):
    i = client.get("/api/info", headers=H).json()
    assert i["models"]["pointcloud"]["classes"] == "arch" and len(i["models"]["mesh"]["names"]) == 16
    assert ".e57" in i["accepted"]["pointcloud"]
    assert client.get("/").status_code == 200 and "Building segmentation" in client.get("/").text


def test_health_is_unauthenticated(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["service"] == "segkit"
    assert "worker" in body and "current_job" in body


def test_docs_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGKIT_DOCS", "0")
    app = create_app(data_root=tmp_path, token=TOKEN, segmenter_factory=FakeSegmenter)
    with TestClient(app) as c:
        assert c.get("/docs").status_code == 404
        assert c.get("/openapi.json").status_code == 404
        assert c.get("/health").status_code == 200


def test_restart_requeues_running(tmp_path):
    from service.jobs import JobStore

    s = JobStore(tmp_path)
    s.create("abc", "a.txt", "pointcloud", 3)
    (s.job_dir("abc")).mkdir(parents=True)
    s.input_path("abc").write_bytes(xyz_txt())
    s.update("abc", status="running", stage="predicting", progress=0.5)
    app = create_app(data_root=tmp_path, token=TOKEN, segmenter_factory=FakeSegmenter)
    with TestClient(app) as c:
        assert wait(c, "abc")["status"] == "done"


def test_chunked_upload(client):
    r = client.post("/api/uploads?filename=scan.txt", headers=H)
    assert r.status_code == 201
    uid, chunk = r.json()["id"], r.json()["chunk_size"]
    assert chunk > 0
    assert client.put(f"/api/uploads/{uid}?index=1", content=b"x", headers=H).status_code == 409
    part = xyz_txt().split(b"\n")[0] + b"\n"
    r = client.put(f"/api/uploads/{uid}?index=0", content=part, headers=H)
    assert r.json()["received"] == len(part)
    r = client.put(f"/api/uploads/{uid}?index=1", content=b"4 5 6 40 50 60\n", headers=H)
    assert r.status_code == 200
    r = client.post(f"/api/uploads/{uid}/complete", headers=H)
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["kind"] == "pointcloud" and job["size"] == len(xyz_txt())
    assert wait(client, job["id"])["status"] == "done"


def test_chunked_upload_rejects_and_aborts(client):
    assert client.post("/api/uploads?filename=x.docx", headers=H).status_code == 415
    uid = client.post("/api/uploads?filename=x.txt", headers=H).json()["id"]
    assert client.put(f"/api/uploads/{uid}?index=0", content=b"", headers=H).status_code == 400
    assert client.post(f"/api/uploads/{uid}/complete", headers=H).status_code == 400
    assert client.delete(f"/api/uploads/{uid}", headers=H).status_code == 200
    assert client.delete(f"/api/uploads/{uid}", headers=H).status_code == 404


def test_websocket_upload(client):
    from starlette.websockets import WebSocketDisconnect

    with client.websocket_connect(f"/api/ws/upload?token={TOKEN}&filename=scan.txt") as ws:
        ws.send_bytes(b"1 2 3 10 20 30\n")
        assert ws.receive_json()["received"] == 15
        ws.send_bytes(b"4 5 6 40 50 60\n")
        assert ws.receive_json()["received"] == 30
        ws.send_text('{"done": true}')
        job = ws.receive_json()
    assert job["kind"] == "pointcloud" and job["size"] == 30
    assert wait(client, job["id"])["status"] == "done"

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/ws/upload?token=wrong&filename=x.txt"):
            pass


def test_zip_upload_runs_on_the_model_inside(client):
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("scan/points.txt", xyz_txt())
        z.writestr("scan/notes.md", b"field notes")
    job = client.post("/api/jobs?filename=survey.zip", content=buf.getvalue(), headers=H).json()
    assert job["kind"] == "pointcloud"
    j = wait(client, job["id"])
    assert j["status"] == "done" and j["input"] == "model/scan/points.txt"


def test_upload_errors_explain_what_to_do(client):
    r = client.post("/api/jobs?filename=plan.dwg", content=b"x", headers=H)
    assert r.status_code == 415 and ".zip" in r.json()["detail"]
    gltf = b'{"asset": {"version": "2.0"}, "buffers": [{"uri": "model.bin", "byteLength": 4}]}'
    r = client.post("/api/jobs?filename=model.gltf", content=gltf, headers=H)
    assert r.status_code == 400 and "model.bin" in r.json()["detail"]
    assert client.get("/api/jobs", headers=H).json() == []  # rejected uploads leave no job
    uid = client.post("/api/uploads?filename=model.gltf", headers=H).json()["id"]
    client.put(f"/api/uploads/{uid}?index=0", content=gltf, headers=H)
    r = client.post(f"/api/uploads/{uid}/complete", headers=H)
    assert r.status_code == 400 and "model.bin" in r.json()["detail"]
