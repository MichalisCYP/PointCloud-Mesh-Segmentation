# Integrating segmentation into your web platform

Your platform's backend receives the model from the user, forwards it to the segmentation service,
and serves the result back. The segkit token stays on the server; browsers never see it.

```
browser ──upload──> your platform backend ──upload──> segkit (:8000)
        <─result──                     <─result──
```

The reference pieces in this repo:

| File | What |
|---|---|
| `service/client.py` | `SegkitClient`: upload, poll, download, stream (httpx only) |
| `service/proxy_example.py` | FastAPI proxy you can copy/adapt (`/segment...` routes) |

## 1. Start the service (on the workstation)

```bat
tools\serve.bat
```

It listens on `0.0.0.0:8000`; the token is in `data\service\token.txt` (or set `SEGKIT_TOKEN`).
The first `/api/info` may report `"worker": "loading model"` for a while; jobs queue until it is `"ready"`.
Open port 8000 to your platform server only (same LAN/VPN), e.g.:

```powershell
New-NetFirewallRule -DisplayName "segkit" -Direction Inbound -Protocol TCP -LocalPort 8000 `
  -RemoteAddress <platform-server-ip> -Action Allow
```

Do not expose port 8000 to the internet: the token is a shared secret and the API has no per-user
auth or TLS.

## 2. Wire your backend

Install the client dependency (`httpx`) and set two variables on the platform server:

```
SEGKIT_URL=http://<workstation>:8000
SEGKIT_TOKEN=<contents of data\service\token.txt>
```

FastAPI: copy `service/proxy_example.py` routes into your app (or mount the whole app) and replace
`current_user` with your real auth dependency.

```python
from service.client import SegkitClient

seg = SegkitClient(SEGKIT_URL, token=SEGKIT_TOKEN)
job = seg.create_job(upload.filename, upload.file)   # path, bytes or binary file object
job = seg.create_job_files([(f.filename, f.file) for f in uploads])   # a model in several files -> one .zip job
# job -> {"id": "22411121588a", "kind": "mesh", "size": 1917120}
```

Flask:

```python
from flask import Blueprint, jsonify, request, Response, abort
from service.client import SegkitClient, SegkitError

bp = Blueprint("seg", __name__)
seg = SegkitClient(SEGKIT_URL, token=SEGKIT_TOKEN)

@bp.post("/segment")
def create():
    f = request.files["file"]
    try:
        return jsonify(seg.create_job(f.filename, f.stream)), 202
    except SegkitError as e:
        abort(e.status if e.status >= 400 else 502, e.detail)

@bp.get("/segment/<job_id>")
def status(job_id):
    return jsonify(seg.get_job(job_id))

@bp.get("/segment/<job_id>/files/<name>")
def result(job_id, name):
    return Response(seg.iter_download(job_id, name))
```

Django: the same calls inside a `View`/`ViewSet`; use `HttpResponseStream(seg.iter_download(...))`
for downloads and return `JsonResponse` for the rest.

## 3. Browser side

Your frontend calls only your backend:

```js
const r = await fetch("/segment", { method: "POST", body: formData });   // formData with "file"
// a model in several files: append each one under the same name, e.g. for (const f of input.files) formData.append("file", f)
const { id } = await r.json();
let job;
do {
  await new Promise((ok) => setTimeout(ok, 2000));
  job = await (await fetch(`/segment/${id}`)).json();
} while (job.status === "queued" || job.status === "running");
if (job.status === "failed") throw new Error(job.error);
// job.result.files lists what exists; the 3D files are mesh_labelled.glb and viewer.ply
const glb = await (await fetch(`/segment/${id}/files/mesh_labelled.glb`)).arrayBuffer();
```

Poll every 1–3 s. Jobs run one at a time (one GPU), so show queue position/state rather than a
spinner that never changes: `status`, `stage` and `progress` come from the job endpoint.

## If uploads fail through a tunnel or proxy

Some VPNs, corporate proxies and tunnel providers reset large POST bodies (the browser shows
`upload failed (connection)` and nothing appears in the service log). The service has two paths
that avoid a single big POST:

- **Chunked HTTP:** `POST /api/uploads?filename=...` → `PUT /api/uploads/{id}?index=0` per 4 MB
  chunk → `POST /api/uploads/{id}/complete`. Chunks are retried by the page and abortable.
- **WebSocket:** `/api/ws/upload?token=<token>&filename=...`, send binary chunks and wait for a
  `{"received": n}` ack after each, then send `{"done": true}` to get the job id.

The bundled page tries chunked HTTP first and falls back to the WebSocket automatically. Your own
frontend can do the same; both produce an ordinary job id that you poll and download as above.
Uploads that never arrive are a network middlebox problem, not the service — the same tiny file
failing from `curl` confirms it.

## Service contract (what the proxy forwards)

| Call | Body | Returns |
|---|---|---|
| `POST /api/jobs?filename=scan.e57` | raw file bytes | `201 {"id", "kind", "size"}` |
| `GET /api/jobs/{id}` | — | `{status, stage, progress, error, result, ...}` |
| `GET /api/jobs/{id}/files/{name}` | — | that result file |
| `GET /api/jobs` | — | recent jobs |
| `DELETE /api/jobs/{id}` | — | deletes job and files |
| `GET /api/info` | — | models, classes, colours, accepted extensions, worker state |

Every call needs `X-Token: <token>` or `?token=<token>`. Status goes
`queued → running → done|failed`. When done, `result` holds `kind`, `class_names`,
`share_percent`, `seconds`, and `files`; the usual downloads:

| File | Use |
|---|---|
| `mesh_labelled.glb` | coloured mesh, one object per class — show in three.js/`<model-viewer>` or return for download |
| `points_labelled.laz` | point cloud, `classification = 64 + class id` (CloudCompare) |
| `points_labelled.ply` / `viewer.ply` | point cloud with per-point label |
| `mesh_labelled.ply` | original mesh with a `label` per face |
| `labels.npy`, `classes.json`, `run.json` | labels and metadata for your own processing |
| `preview.jpg` | 4-view preview image |

Limits and behaviour to respect:

- Accepted: point clouds `.e57 .las .laz .ply .txt .csv .npz`; meshes `.glb .gltf .obj .ply .stl .off .fbx .dae`;
  and `.zip` for a model that comes as several files (`.gltf` + `.bin` + textures, `.obj` + `.mtl` + textures).
  The service unpacks the zip and segments the main model inside (preferring `.glb`, `.gltf`, `.fbx`, `.obj`, ...).
  A `.gltf` uploaded on its own must have its buffers embedded; otherwise the upload is refused with a message
  naming the missing files. `/api/info` returns the lists (`accepted.pointcloud`, `.mesh`, `.archive`) and a
  sentence for users (`accepted_text`).
- Default max upload 10 GB (`SEGKIT_MAX_UPLOAD_GB`); the service also rejects empty and unreadable files.
- Results are deleted after 14 days (`SEGKIT_KEEP_DAYS`). Copy anything you need to keep.
- Upload timeouts: allow minutes for GB-scale scans; `serve.bat` keeps connections alive for 600 s.
- A job that was running when the service restarted is queued again automatically.
- If the worker state is `failed`, `/api/info` carries `worker_error` — surface that as a 503 to users.
- Keep the platform's own per-user auth in front: segkit job ids are random but shareable, and
  anyone with the token can list/delete all jobs.

## Production notes (LAN/VPN is fine; public needs more)

- Public deployment: terminate TLS in nginx/IIS, add per-user auth, rate limiting and an upload-size
  cap at your proxy, and never expose `:8000` directly. There is no CORS on segkit by design, since
  browser traffic goes through your platform.
- One GPU means serial jobs; add a per-user job quota if many people will use it.
- The point-cloud model is trained on ArCH (CC BY-NC-SA): internal, non-commercial use only.
- Rotate the token by setting `SEGKIT_TOKEN` and restarting both service and platform.
