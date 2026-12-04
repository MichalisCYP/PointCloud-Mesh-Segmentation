# Segmentation web service (CyI internal)

Upload a point cloud or a mesh; every point or face comes back with an architectural class. A web page for people,
a small HTTP API for scripts. It runs on the segmentation workstation with the fine-tuned Utonia models:

| Input | Model | Classes |
|---|---|---|
| Point cloud: `.e57 .las .laz .ply .txt .csv .npz` | Utonia fine-tuned on ArCH | 10 (arch, column, moldings, floor, door/window, wall, stairs, vault, roof, other) |
| Mesh: `.glb .gltf .obj .ply` (with faces) `.stl .off .fbx .dae` | Utonia fine-tuned on ANNFASS | 16 (arch, beams, buttress, ..., wall, window) |
| `.zip` of a model with its files (`.gltf` + `.bin` + textures, `.obj` + `.mtl` + textures) | the main model inside is used | as above |

**Internal use only.** The point cloud model is trained on ArCH, which is licensed CC BY-NC-SA (non-commercial).

## Start and stop

```bat
tools\serve.bat
```

Open <http://127.0.0.1:8000>. `serve.bat` binds loopback by default; set `SEGKIT_HOST=0.0.0.0` only when LAN
access is intentional. Stop it with Ctrl+C. **Stop it before an overnight fine-tune**
(`tools\overnight_finetune.ps1`): both need the GPU.

The first start writes an access token to `data\service\token.txt`. Give it to colleagues, or send them a link
that saves it in their browser: `http://<host>:8000/?token=<token>`. Set `SEGKIT_TOKEN` to choose your own.

Settings (environment variables, set before `tools\serve.bat`):

| Variable | Default | Meaning |
|---|---|---|
| `SEGKIT_TOKEN` | generated, in `data\service\token.txt` | access token |
| `SEGKIT_HOST` | `127.0.0.1` | bind address (read by `service/launch.py`) |
| `SEGKIT_PORT` | 8000 | port |
| `SEGKIT_MAX_UPLOAD_GB` | 10 | largest upload |
| `SEGKIT_KEEP_DAYS` | 14 | finished jobs older than this are deleted |
| `SEGKIT_DATA` | `data\service` | job database and job folders |
| `SEGKIT_DOCS` | on | set `0`/`false`/`no`/`off` to disable `/docs`, `/redoc`, `/openapi.json` |

## Headless mode and the reverse tunnel

For a loopback-only service behind a tunnel, do not use an interactive console:

```bat
tools\serve-service.ps1
```

The wrapper runs `.venv-utonia\Scripts\python.exe -m service.launch`, defaults to `127.0.0.1:8000`, disables
the docs unless `SEGKIT_DOCS` says otherwise, and writes logs to `data\service\logs\service-<timestamp>.{out,err}.log`.
`GET /health` is unauthenticated and does not load or call the model, so it is safe for tunnel/task probes.

The tunnel is a separate process: it forwards remote `127.0.0.1:18000` to local `127.0.0.1:8000` and reconnects
with backoff. It uses `%USERPROFILE%\.ssh\segkit_tunnel` when that key exists, otherwise ssh's normal config:

```powershell
.\tools\tunnel.ps1
```

`HERIFORGE_HOST` (default `10.20.111.140`), `HERIFORGE_USER` (default `root`) and `SEGKIT_TUNNEL_KEY` can be
overridden in the environment. The tunnel must preserve `/` because the web page uses root-absolute `/api/...` URLs.

To start both at boot, run an elevated PowerShell. It registers `segkit-service` and `segkit-tunnel` as AtStartup
tasks with S4U logon, so they run whether the user is logged on or not and no password is stored:

```powershell
.\service\tasks\install-scheduled-task.ps1 -All
.\service\tasks\install-scheduled-task.ps1 -All -Uninstall
```

Both tasks start 30 s after boot so the network is up before the tunnel dials out, and retry three times a minute
after a failure. Service logs go to `data\service\logs\service-<timestamp>.{out,err}.log`, the tunnel's to
`data\service\logs\tunnel-<date>.log`.

## What you get back

| File | For |
|---|---|
| `points_labelled.laz` | point clouds: LAZ 1.4 with colour; `classification = 64 + class id` (ASPRS user range), raw id in the extra field `segkit_label`, class names in the header (VLR `segkit`). Opens in CloudCompare. |
| `mesh_labelled.glb` | meshes: one named, coloured object per class (Blender, any glTF viewer) |
| `mesh_labelled.ply` | meshes: the original mesh with a `label` per face |
| `points_labelled.ply`, `labels.npy` | labels per point (meshes: per surface sample) |
| `classes.json`, `run.json`, `preview.jpg` | class names, run details, a 4-view picture |

Timing on the Quadro RTX 6000: a 300 K-point cloud or a small mesh takes under 10 s; the 2.8 GB Paphos 56-7 E57
(85 M points) took 23 s to upload and 81 s to segment, most of it reading the E57 and writing the results.

## Putting it on a web platform

Use a server-side proxy so the token never reaches browsers: `service/client.py` (upload, poll,
download) and `service/proxy_example.py` (FastAPI routes), with the full guide in
`docs/INTEGRATION.md`.

## API

Every call needs the header `X-Token: <token>` (or `?token=<token>`). Interactive docs: `/docs`.

```bash
T="X-Token: $(cat data/service/token.txt)"
# upload: the raw file as the request body, the name as a query parameter
curl -H "$T" -H "Content-Type: application/octet-stream" --data-binary @scan.e57 "http://localhost:8000/api/jobs?filename=scan.e57"
# -> {"id": "f965568dfff1", "kind": "pointcloud", "size": 2787605504}
curl -H "$T" http://localhost:8000/api/jobs/f965568dfff1          # status, stage, progress; summary when done
curl -H "$T" -O -J http://localhost:8000/api/jobs/f965568dfff1/files/points_labelled.laz
curl -H "$T" http://localhost:8000/api/jobs                       # recent jobs
curl -H "$T" -X DELETE http://localhost:8000/api/jobs/f965568dfff1
curl -H "$T" http://localhost:8000/api/info                       # models, class names and colours, worker state
```

The web page uploads in 4 MB chunks (with retries) and falls back to a WebSocket if HTTP POST bodies are
blocked by a tunnel or proxy. The endpoints behind that, usable from your own frontend:

```bash
curl -H "$T" -X POST "http://localhost:8000/api/uploads?filename=scan.e57"          # -> {"id", "chunk_size"}
curl -H "$T" -H "Content-Type: application/octet-stream" -X PUT --data-binary @part0 \
     "http://localhost:8000/api/uploads/<id>?index=0"                               # -> {"received", "chunks"}
curl -H "$T" -X POST "http://localhost:8000/api/uploads/<id>/complete"              # -> {"id": job id, ...}
curl -H "$T" -X DELETE "http://localhost:8000/api/uploads/<id>"                     # abort
# WebSocket: /api/ws/upload?token=<token>&filename=scan.e57, send binary chunks,
# receive {"received": n} per chunk, then send {"done": true} and receive the job.
```

Jobs run one at a time (one GPU). A job that was running when the service stopped starts again on the next start.

## How it works

- `segkit/infer.py`: `FinetunedSegmenter` loads both models once; `segment_file(path, out_dir, progress)` reads
  the file, predicts (point clouds: 200 K random points, normals estimated if the file has none, labels spread to
  every point by nearest neighbour; meshes: 120 K surface samples voted onto faces) and writes the result folder.
  `tools/apply_finetuned.py` is the same thing on the command line.
- `service/app.py` (FastAPI): upload streamed to disk, job API, static web page.
- `service/worker.py`: one background thread that owns the models and runs queued jobs.
- `service/jobs.py`: SQLite job table, one folder per job under `data\service\jobs\`.
- `service/static/`: the web page; three.js 0.160.0 is vendored in `static/vendor/` (MIT licence), so it works
  without internet.

Runs in `.venv-utonia`; the extra packages are `fastapi uvicorn[standard] python-multipart` (and `pytest httpx` for
the tests):

```bat
uv pip install --python .venv-utonia\Scripts\python.exe fastapi "uvicorn[standard]" python-multipart pytest httpx
```

## Tests

```bat
.venv-utonia\Scripts\python.exe -m pytest              :: outputs + API with a fake model (CPU, seconds)
.venv-utonia\Scripts\python.exe -m pytest -m gpu       :: the real models on a mesh and a point cloud (GPU)
```
