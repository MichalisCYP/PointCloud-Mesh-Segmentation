"""Headless launcher for the segmentation service.

    .venv-utonia\\Scripts\\python.exe -m service.launch

Host/port come from SEGKIT_HOST (default 127.0.0.1) and SEGKIT_PORT (default 8000).
It always runs one uvicorn worker: the job worker owns the GPU models and the
SQLite job store, so multiple processes must not share the data directory.
"""
import os

import uvicorn

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def main():
    host = os.environ.get("SEGKIT_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST
    port_text = os.environ.get("SEGKIT_PORT", str(DEFAULT_PORT)).strip() or str(DEFAULT_PORT)
    try:
        port = int(port_text)
    except ValueError as e:
        raise SystemExit(f"SEGKIT_PORT must be an integer, got {port_text!r}") from e
    if not 0 < port < 65536:
        raise SystemExit(f"SEGKIT_PORT out of range: {port}")

    uvicorn.run("service.app:app", host=host, port=port, workers=1,
                timeout_keep_alive=600, proxy_headers=True)


if __name__ == "__main__":
    main()
