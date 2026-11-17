"""Segmentation web service (CyI internal): upload a mesh or point cloud, get it back segmented.

    tools\\serve.bat            (or: .venv-utonia\\Scripts\\python.exe -m uvicorn service.app:app --host 0.0.0.0 --port 8000)

API (every /api call needs the header  X-Token: <token>  or the query parameter ?token=<token>):
    POST   /api/jobs?filename=scan.e57     body = the raw file  -> {"id": ...}
    GET    /api/jobs                       recent jobs
    GET    /api/jobs/{id}                  status, stage, progress, summary
    GET    /api/jobs/{id}/files/{name}     a result file (points_labelled.laz, mesh_labelled.glb, preview.jpg, ...)
    DELETE /api/jobs/{id}
    GET    /api/info                       models, class lists and colours, worker state
The web page is served at /.

Settings (environment variables): SEGKIT_TOKEN (default: generated once, saved in data/service/token.txt),
SEGKIT_DATA (default data/service), SEGKIT_MAX_UPLOAD_GB (10), SEGKIT_KEEP_DAYS (14).
"""
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from segkit import REPO_ROOT
from segkit.io import MESH_EXT, POINT_EXT, input_kind

from .jobs import JobStore
from .worker import Worker

STATIC = Path(__file__).with_name("static")
RESULT_FILES = {"points_labelled.laz", "points_labelled.ply", "mesh_labelled.glb", "mesh_labelled.ply", "viewer.ply",
                "labels.npy", "classes.json", "preview.jpg", "legend.png", "run.json"}
CHUNK = 8 << 20


def default_token(root):
    path = Path(root) / "token.txt"
    if path.exists():
        return path.read_text().strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_urlsafe(16)
    path.write_text(tok)
    return tok


def real_segmenter():
    from segkit.infer import FinetunedSegmenter  # imported here so the API itself starts without torch
    return FinetunedSegmenter()


def model_info():
    from segkit.classes import class_names
    from segkit.labels import colors_for

    out = {}
    for kind, classes in (("pointcloud", "arch"), ("mesh", "annfass")):
        names = class_names(classes)
        out[kind] = {"classes": classes, "names": names,
                     "colors": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in colors_for(range(len(names)))]}
    return out


def create_app(data_root=None, token=None, segmenter_factory=real_segmenter, max_upload_gb=None, keep_days=None):
    data_root = Path(data_root or os.environ.get("SEGKIT_DATA", REPO_ROOT / "data" / "service"))
    token = token or os.environ.get("SEGKIT_TOKEN") or default_token(data_root)
    max_bytes = int(float(max_upload_gb or os.environ.get("SEGKIT_MAX_UPLOAD_GB", 10)) * 2**30)
    keep_days = float(keep_days or os.environ.get("SEGKIT_KEEP_DAYS", 14))
    store = JobStore(data_root)

    @asynccontextmanager
    async def lifespan(app):
        store.requeue_running()
        worker = Worker(store, segmenter_factory, keep_days=keep_days)
        app.state.worker = worker
        worker.start()
        print(f"segkit service: data in {data_root}, token in {data_root / 'token.txt'} (or SEGKIT_TOKEN)", flush=True)
        yield
        worker.stop()

    app = FastAPI(title="segkit segmentation service", version="1.0", lifespan=lifespan)
    app.state.store = store

    def auth(x_token: str = Header(default=""), token_q: str = Query(default="", alias="token")):
        # header for API calls; ?token= also accepted so the web page can use plain download links
        if not secrets.compare_digest(x_token or token_q, token):
            raise HTTPException(401, "missing or wrong X-Token")

    def job_or_404(job_id):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.get("/api/info", dependencies=[Depends(auth)])
    def info(request: Request):
        w = request.app.state.worker
        return {"models": model_info(), "worker": w.state, "worker_error": w.error, "current_job": w.current,
                "accepted": {"pointcloud": sorted(POINT_EXT), "mesh": sorted(MESH_EXT)},
                "max_upload_gb": max_bytes / 2**30}

    @app.post("/api/jobs", dependencies=[Depends(auth)], status_code=201)
    async def create_job(request: Request, filename: str):
        ext = Path(filename).suffix.lower()
        if ext not in POINT_EXT | MESH_EXT:
            raise HTTPException(415, f"unsupported file type {ext!r}; accepted: {sorted(POINT_EXT | MESH_EXT)}")
        job_id = store.new_id()
        folder = store.job_dir(job_id)
        folder.mkdir(parents=True)
        dst = folder / ("input" + ext)
        size = 0
        try:
            with open(dst, "wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > max_bytes:
                        raise HTTPException(413, f"file larger than {max_bytes / 2**30:.0f} GB")
                    f.write(chunk)
            if size == 0:
                raise HTTPException(400, "empty upload")
            try:
                kind = input_kind(dst)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(400, f"could not read the file: {e}") from e
        except HTTPException:
            import shutil
            shutil.rmtree(folder, ignore_errors=True)
            raise
        store.create(job_id, Path(filename).name, kind, size)
        request.app.state.worker.wake()
        return {"id": job_id, "kind": kind, "size": size}

    @app.get("/api/jobs", dependencies=[Depends(auth)])
    def list_jobs(limit: int = 100):
        return store.list(limit)

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    def get_job(job_id: str):
        return job_or_404(job_id)

    @app.get("/api/jobs/{job_id}/files/{name}", dependencies=[Depends(auth)])
    def get_file(job_id: str, name: str):
        job = job_or_404(job_id)
        path = store.result_dir(job_id) / name
        if job["status"] != "done" or name not in RESULT_FILES or not path.is_file():
            raise HTTPException(404, "no such result file")
        stem = Path(job["filename"]).stem
        return FileResponse(path, filename=f"{stem}_{name}")

    @app.delete("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    def delete_job(job_id: str, request: Request):
        job_or_404(job_id)
        if request.app.state.worker.current == job_id:
            raise HTTPException(409, "job is running")
        store.delete(job_id)
        return {"deleted": job_id}

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


app = create_app()
