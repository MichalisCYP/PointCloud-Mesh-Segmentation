r"""Reference server-side proxy: your platform's API forwards uploads to segkit and streams results back.
The browser talks only to your platform, so the segkit token stays on the server.

    set SEGKIT_URL=http://segkit-workstation:8000
    set SEGKIT_TOKEN=<token from data\service\token.txt>
    .venv-utonia\Scripts\python.exe -m uvicorn service.proxy_example:app --port 9000

Then adapt the auth dependency to your platform's login and mount the routes on your app. The
endpoints mirror segkit but are namespaced under /segment, so they can sit next to your own API.
"""
from __future__ import annotations

import os
from itertools import chain
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from .client import SegkitClient, SegkitError, SegkitJobFailed

SEGKIT_URL = os.environ.get("SEGKIT_URL", "http://localhost:8000")
SEGKIT_TOKEN = os.environ.get("SEGKIT_TOKEN", "")
MEDIA_TYPES = {".laz": "application/octet-stream", ".ply": "application/octet-stream",
               ".glb": "model/gltf-binary", ".npy": "application/octet-stream",
               ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png"}

app = FastAPI(title="segmentation proxy")
_client = None


def segkit():
    global _client
    if _client is None:
        _client = SegkitClient(SEGKIT_URL, token=SEGKIT_TOKEN)
    return _client


def current_user():
    """TODO: replace with your platform's auth (session, JWT, ...)."""
    return "internal"


def _http_error(e: SegkitError):
    if isinstance(e, SegkitJobFailed):
        return HTTPException(422, {"message": "segmentation failed", "detail": e.job.get("error")})
    return HTTPException(e.status if e.status >= 400 else 502, e.detail)


@app.get("/segment/info")
def info(user=Depends(current_user)):
    try:
        return segkit().info()
    except SegkitError as e:
        raise _http_error(e) from e


@app.post("/segment", status_code=202)
def create(file: list[UploadFile] = File(...), user=Depends(current_user)):
    """One file, or all files of one model under the same field "file" (.gltf + .bin + textures, ...)."""
    if len(file) > 1:
        try:
            return segkit().create_job_files([(f.filename or "file", f.file) for f in file])
        except SegkitError as e:
            raise _http_error(e) from e
    file = file[0]
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    try:
        accepted = segkit().info()["accepted"]
    except SegkitError as e:
        raise _http_error(e) from e
    allowed = accepted["pointcloud"] + accepted["mesh"] + accepted.get("archive", [])
    if ext not in allowed:
        raise HTTPException(415, f"unsupported file type {ext!r}; accepted: {sorted(allowed)}")
    try:
        return segkit().create_job(name, file.file)
    except SegkitError as e:
        raise _http_error(e) from e


@app.get("/segment/{job_id}")
def status(job_id: str, user=Depends(current_user)):
    try:
        return segkit().get_job(job_id)
    except SegkitError as e:
        raise _http_error(e) from e


@app.get("/segment/{job_id}/files/{name}")
def result(job_id: str, name: str, user=Depends(current_user)):
    try:
        chunks = segkit().iter_download(job_id, name)
        first = next(chunks, b"")
    except SegkitError as e:
        raise _http_error(e) from e
    except StopIteration:
        raise HTTPException(404, "empty result file") from None
    stream = (chunk for chunk in chain([first], chunks) if chunk)
    return StreamingResponse(stream, media_type=MEDIA_TYPES.get(Path(name).suffix.lower(),
                                                                 "application/octet-stream"))


@app.delete("/segment/{job_id}")
def delete(job_id: str, user=Depends(current_user)):
    try:
        return segkit().delete_job(job_id)
    except SegkitError as e:
        raise _http_error(e) from e
