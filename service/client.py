"""Client for the segkit segmentation API, for a server-side proxy on your web platform.

The platform backend keeps the token and forwards uploads; browsers never talk to segkit directly.

    from service.client import SegkitClient

    seg = SegkitClient("http://segkit-workstation:8000", token="...")
    job = seg.create_job("scan.e57", open("scan.e57", "rb"))
    job = seg.create_job_files(["house.gltf", "house.bin", "roof.png"])   # a model in several files
    done = seg.wait(job["id"], on_progress=lambda j: print(j["stage"], j["progress"]))
    seg.download(job["id"], "points_labelled.laz", "scan_labelled.laz")

Only needs httpx (already in .venv-utonia). Copy this file into your platform if it does not import
the segkit package.
"""
from __future__ import annotations

import os
import tempfile
import time
import zipfile
from pathlib import Path

import httpx

CHUNK = 1 << 20
DONE = ("done", "failed")
# the file in a multi-file model that names the job (same preference as the service uses inside a .zip)
MAIN_ORDER = [".glb", ".gltf", ".fbx", ".obj", ".dae", ".stl", ".off", ".e57", ".las", ".laz", ".ply", ".txt",
              ".csv", ".npz"]


class SegkitError(Exception):
    """The service answered with an error status."""

    def __init__(self, status: int, detail):
        self.status = status
        self.detail = detail
        super().__init__(f"{status}: {detail}")


class SegkitJobFailed(SegkitError):
    """The job ran but the segmentation failed (the service reports the reason)."""

    def __init__(self, job):
        self.job = job
        super().__init__(500, job.get("error") or "segmentation failed")


def _chunks(source, chunk=CHUNK):
    if isinstance(source, (bytes, bytearray)):
        yield bytes(source)
        return
    if isinstance(source, (str, Path)):
        with open(source, "rb") as f:
            while data := f.read(chunk):
                yield data
        return
    while data := source.read(chunk):
        yield data


class SegkitClient:
    def __init__(self, base_url="http://localhost:8000", token=None, timeout=60.0):
        self.base_url = base_url.rstrip("/")
        self.token = token or os.environ.get("SEGKIT_TOKEN") or ""
        if not self.token:
            raise ValueError("no token: pass token=... or set SEGKIT_TOKEN")
        self.http = httpx.Client(base_url=self.base_url, timeout=timeout,
                                 headers={"X-Token": self.token})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.http.close()

    # -- API
    def info(self):
        """Models, class names and colours, accepted extensions, worker state."""
        return self._json(self.http.get("/api/info"))

    def create_job(self, filename, source, timeout=1800.0):
        """Upload a file and queue it. source: a path, bytes, or a binary file object."""
        headers = {"Content-Type": "application/octet-stream"}
        upload_timeout = httpx.Timeout(connect=10.0, read=timeout, write=timeout, pool=10.0)
        r = self.http.post("/api/jobs", params={"filename": Path(filename).name},
                           content=_chunks(source), headers=headers, timeout=upload_timeout)
        return self._json(r)

    def create_job_files(self, files, name=None, timeout=1800.0):
        """Upload a model made of several files (a .gltf with its .bin and textures, an .obj with its .mtl) as one
        job. files: paths, or (filename, binary file object or bytes) pairs. They are packed into one .zip (on disk,
        so large files are fine); the service unpacks it and segments the main model inside."""
        items = [(Path(f).name, f) if isinstance(f, (str, Path)) else (Path(f[0]).name, f[1]) for f in files]
        if not items:
            raise ValueError("no files")
        if len(items) == 1:
            return self.create_job(items[0][0], items[0][1], timeout=timeout)
        if name is None:
            models = [n for n, _ in items if Path(n).suffix.lower() in MAIN_ORDER]
            main = min(models, key=lambda n: MAIN_ORDER.index(Path(n).suffix.lower())) if models else items[0][0]
            name = Path(main).stem + ".zip"
        with tempfile.TemporaryFile() as tmp:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
                for fname, src in items:
                    with z.open(fname, "w", force_zip64=True) as out:
                        for data in _chunks(src):
                            out.write(data)
            tmp.seek(0)
            return self.create_job(name, tmp, timeout=timeout)

    def get_job(self, job_id):
        return self._json(self.http.get(f"/api/jobs/{job_id}"))

    def list_jobs(self, limit=100):
        return self._json(self.http.get("/api/jobs", params={"limit": limit}))

    def delete_job(self, job_id):
        return self._json(self.http.delete(f"/api/jobs/{job_id}"))

    def download(self, job_id, name, dest):
        """Save one result file (points_labelled.laz, mesh_labelled.glb, preview.jpg, ...)."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.http.stream("GET", f"/api/jobs/{job_id}/files/{name}") as r:
            self._raise(r)
            with open(dest, "wb") as f:
                for data in r.iter_bytes(CHUNK):
                    f.write(data)
        return dest

    def iter_download(self, job_id, name, chunk=CHUNK):
        """Yield a result file in chunks, for streaming straight through a proxy."""
        with self.http.stream("GET", f"/api/jobs/{job_id}/files/{name}") as r:
            self._raise(r)
            yield from r.iter_bytes(chunk)

    def wait(self, job_id, timeout=3600.0, poll=1.0, on_progress=None):
        """Poll until the job is done; returns the finished job. Raises SegkitJobFailed on failure."""
        deadline = time.time() + timeout
        while True:
            job = self.get_job(job_id)
            if on_progress:
                on_progress(job)
            if job["status"] == "done":
                return job
            if job["status"] == "failed":
                raise SegkitJobFailed(job)
            if time.time() > deadline:
                raise TimeoutError(f"job {job_id} still {job['status']} after {timeout:.0f} s")
            time.sleep(poll)

    # -- helpers
    @staticmethod
    def _raise(r):
        if r.status_code >= 400:
            r.read()  # streamed responses (downloads) must be read before the error body is parsed
            try:
                detail = r.json().get("detail")
            except Exception:  # noqa: BLE001
                detail = r.text
            raise SegkitError(r.status_code, detail)

    @classmethod
    def _json(cls, r):
        cls._raise(r)
        return r.json()
