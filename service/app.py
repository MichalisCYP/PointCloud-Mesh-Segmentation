"""Segmentation web service (CyI internal): upload a mesh or point cloud, get it back segmented.

    tools\\serve.bat            (or: .venv-utonia\\Scripts\\python.exe -m service.launch)

API (every /api call needs the header  X-Token: <token>  or the query parameter ?token=<token>;
/health is unauthenticated):
    GET    /health                         liveness, worker state and current job (no model call)
    POST   /api/jobs?filename=scan.e57     body = the raw file  -> {"id": ...}
                                           (a .zip holds a model with its files: .gltf + .bin + textures, .obj + .mtl)
    POST   /api/uploads?filename=scan.e57  start a chunked upload -> {"id", "chunk_size"}
    PUT    /api/uploads/{id}?index=0       one chunk, in order (retryable)
    POST   /api/uploads/{id}/complete      assemble and queue -> {"id": job id, ...}
    DELETE /api/uploads/{id}               abort a chunked upload
    WS     /api/ws/upload?token=&filename= binary chunks -> {"received"}, then {"done": true} -> job
    GET    /api/jobs                       recent jobs
    GET    /api/jobs/{id}                  status, stage, progress, summary
    GET    /api/jobs/{id}/files/{name}     a result file (points_labelled.laz, mesh_labelled.glb, preview.jpg, ...)
    DELETE /api/jobs/{id}
    GET    /api/info                       models, class lists and colours, worker state
The web page is served at /.

Settings (environment variables): SEGKIT_TOKEN (default: generated once, saved in data/service/token.txt),
SEGKIT_DATA (default data/service), SEGKIT_MAX_UPLOAD_GB (10), SEGKIT_KEEP_DAYS (14),
SEGKIT_DOCS (default on; set 0/false/no/off to disable /docs, /redoc and /openapi.json).
Host/port are read by service/launch.py: SEGKIT_HOST (127.0.0.1), SEGKIT_PORT (8000).
"""
import json
import os
import secrets
import shutil
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from segkit import REPO_ROOT
from segkit.io import MESH_EXT, POINT_EXT

from .inputs import ARCHIVE_EXT, InputError, accepted_text, check_filename, prepare
from .jobs import JobStore
from .worker import Worker

STATIC = Path(__file__).with_name("static")
RESULT_FILES = {"points_labelled.laz", "points_labelled.ply", "mesh_labelled.glb", "mesh_labelled.ply",
                "viewer.ply", "labels.npy", "classes.json", "preview.jpg", "legend.png", "run.json"}
CHUNK = 8 << 20
UPLOAD_CHUNK = 4 << 20
UPLOAD_KEEP_HOURS = 24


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


def docs_enabled():
    """SEGKIT_DOCS=0/false/no/off hides the interactive docs in headless deployments."""
    return os.environ.get("SEGKIT_DOCS", "1").strip().lower() not in {"0", "false", "no", "off"}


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
    uploads_root = data_root / "uploads"
    uploads_root.mkdir(parents=True, exist_ok=True)
    upload_lock = threading.Lock()

    def upload_dir(uid):
        return uploads_root / uid

    def upload_meta(uid):
        path = upload_dir(uid) / "meta.json"
        if not path.is_file():
            raise HTTPException(404, "no such upload")
        return json.loads(path.read_text())

    def save_meta(uid, meta):
        (upload_dir(uid) / "meta.json").write_text(json.dumps(meta))

    def new_upload(filename):
        name = Path(filename).name
        try:
            ext = check_filename(name)
        except InputError as e:
            raise HTTPException(415, str(e)) from e
        uid = store.new_id()
        upload_dir(uid).mkdir(parents=True)
        save_meta(uid, {"filename": name, "ext": ext, "chunks": 0, "size": 0, "created": time.time()})
        return uid

    def queue_job(job_id, received, filename, worker, ground="keep"):
        """received = <job folder>/input<ext>, fully written. Unpack/check it and queue the job."""
        folder = store.job_dir(job_id)
        size = received.stat().st_size if received.is_file() else 0
        try:
            if size == 0:
                raise InputError("empty upload")
            rel, kind = prepare(folder, received, max_bytes * 2)
        except InputError as e:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(400, str(e)) from e
        store.create(job_id, Path(filename).name, kind, size, input=rel, ground=ground)
        worker.wake()
        return {"id": job_id, "kind": kind, "size": size}

    def finish_upload(uid, worker):
        """Turn a fully received upload (uploads/<id>/input<ext>) into a queued job."""
        meta = upload_meta(uid)
        src = upload_dir(uid) / ("input" + meta["ext"])
        if not src.is_file() or src.stat().st_size == 0:
            shutil.rmtree(upload_dir(uid), ignore_errors=True)
            raise HTTPException(400, "empty upload")
        job_id = store.new_id()
        folder = store.job_dir(job_id)
        folder.mkdir(parents=True)
        os.replace(src, folder / src.name)
        shutil.rmtree(upload_dir(uid), ignore_errors=True)
        return queue_job(job_id, folder / src.name, meta["filename"], worker)

    def purge_uploads():
        cutoff = time.time() - UPLOAD_KEEP_HOURS * 3600
        for d in uploads_root.iterdir():
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)

    @asynccontextmanager
    async def lifespan(app):
        store.requeue_running()
        purge_uploads()
        worker = Worker(store, segmenter_factory, keep_days=keep_days)
        app.state.worker = worker
        worker.start()
        print(f"segkit service: data in {data_root}, token in {data_root / 'token.txt'} (or SEGKIT_TOKEN)", flush=True)
        yield
        worker.stop()

    docs = docs_enabled()
    app = FastAPI(title="segkit segmentation service", version="1.0", lifespan=lifespan,
                  docs_url="/docs" if docs else None,
                  redoc_url="/redoc" if docs else None,
                  openapi_url="/openapi.json" if docs else None)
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

    @app.get("/health")
    def health(request: Request):
        # Liveness only: no auth and no model/inference work, safe for tunnel/task probes.
        w = getattr(request.app.state, "worker", None)
        return {"status": "ok", "service": "segkit",
                "worker": w.state if w else "starting",
                "current_job": w.current if w else None}

    @app.get("/api/info", dependencies=[Depends(auth)])
    def info(request: Request):
        w = request.app.state.worker
        return {"models": model_info(), "worker": w.state, "worker_error": w.error, "current_job": w.current,
                "accepted": {"pointcloud": sorted(POINT_EXT), "mesh": sorted(MESH_EXT), "archive": sorted(ARCHIVE_EXT)},
                "accepted_text": accepted_text(),
                "max_upload_gb": max_bytes / 2**30}

    @app.post("/api/jobs", dependencies=[Depends(auth)], status_code=201)
    async def create_job(request: Request, filename: str, ground: str = "keep"):
        if ground not in ("keep", "cut"):
            raise HTTPException(400, "ground must be keep or cut")
        try:
            ext = check_filename(filename)
        except InputError as e:
            raise HTTPException(415, str(e)) from e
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
        except HTTPException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return queue_job(job_id, dst, filename, request.app.state.worker, ground=ground)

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

    # -- chunked uploads: many small requests, then one job (for tunnels/proxies that drop big POSTs)
    @app.post("/api/uploads", dependencies=[Depends(auth)], status_code=201)
    def create_upload(filename: str):
        return {"id": new_upload(filename), "chunk_size": UPLOAD_CHUNK}

    @app.put("/api/uploads/{uid}", dependencies=[Depends(auth)])
    async def put_chunk(uid: str, request: Request, index: int):
        with upload_lock:
            meta = upload_meta(uid)
            if index != meta["chunks"]:
                raise HTTPException(409, f"expected chunk {meta['chunks']}, got {index}")
            received = meta["size"]
        part = upload_dir(uid) / f"part_{index:06d}"
        n = 0
        try:
            with open(part, "wb") as f:
                async for data in request.stream():
                    n += len(data)
                    if received + n > max_bytes:
                        raise HTTPException(413, f"file larger than {max_bytes / 2**30:.0f} GB")
                    f.write(data)
            if n == 0:
                raise HTTPException(400, "empty chunk")
        except HTTPException:
            part.unlink(missing_ok=True)
            raise
        with upload_lock:
            meta = upload_meta(uid)
            if index != meta["chunks"]:
                part.unlink(missing_ok=True)
                raise HTTPException(409, "chunks arrived out of order")
            meta["chunks"] += 1
            meta["size"] += n
            save_meta(uid, meta)
        return {"received": meta["size"], "chunks": meta["chunks"]}

    @app.post("/api/uploads/{uid}/complete", dependencies=[Depends(auth)], status_code=201)
    def complete_upload(uid: str, request: Request):
        meta = upload_meta(uid)
        if meta["chunks"] == 0:
            raise HTTPException(400, "no chunks uploaded")
        for i in range(meta["chunks"]):
            if not (upload_dir(uid) / f"part_{i:06d}").is_file():
                raise HTTPException(409, f"missing chunk {i}")
        src = upload_dir(uid) / ("input" + meta["ext"])
        with open(src, "wb") as out:
            for i in range(meta["chunks"]):
                with open(upload_dir(uid) / f"part_{i:06d}", "rb") as part:
                    shutil.copyfileobj(part, out)
        try:
            return finish_upload(uid, request.app.state.worker)
        except HTTPException:
            shutil.rmtree(upload_dir(uid), ignore_errors=True)
            raise

    @app.delete("/api/uploads/{uid}", dependencies=[Depends(auth)])
    def abort_upload(uid: str):
        if not upload_dir(uid).is_dir():
            raise HTTPException(404, "no such upload")
        shutil.rmtree(upload_dir(uid), ignore_errors=True)
        return {"deleted": uid}

    @app.websocket("/api/ws/upload")
    async def ws_upload(ws: WebSocket):
        token_q = ws.query_params.get("token", "")
        if not secrets.compare_digest(token_q, token):
            await ws.close(code=4401)
            return
        try:
            uid = new_upload(ws.query_params.get("filename", ""))
        except HTTPException as e:
            await ws.accept()
            await ws.send_json({"error": e.detail})
            await ws.close(code=4400)
            return
        await ws.accept()
        dst = upload_dir(uid) / ("input" + upload_meta(uid)["ext"])
        size, done = 0, False
        try:
            with open(dst, "wb") as f:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        shutil.rmtree(upload_dir(uid), ignore_errors=True)
                        return
                    data = msg.get("bytes")
                    if data is not None:
                        size += len(data)
                        if size > max_bytes:
                            await ws.send_json({"error": f"file larger than {max_bytes / 2**30:.0f} GB"})
                            await ws.close(code=4413)
                            shutil.rmtree(upload_dir(uid), ignore_errors=True)
                            return
                        f.write(data)
                        await ws.send_json({"received": size})
                    elif '"done"' in (msg.get("text") or ""):
                        done = True
                        break
            if not done:
                return
            result = finish_upload(uid, ws.app.state.worker)
        except (WebSocketDisconnect, RuntimeError):
            shutil.rmtree(upload_dir(uid), ignore_errors=True)
            return
        except HTTPException as e:
            shutil.rmtree(upload_dir(uid), ignore_errors=True)
            try:
                await ws.send_json({"error": e.detail})
                await ws.close(code=4400)
            except RuntimeError:
                pass
            return
        await ws.send_json(result)
        await ws.close()

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


app = create_app()
