"""Record the software/hardware environment for reproducibility.

    .venv\\Scripts\\python.exe tools\\env_report.py          -> docs/environment/venv.json
    .venv-utonia\\Scripts\\python.exe tools\\env_report.py   -> docs/environment/venv-utonia.json

Captures OS, CPU, RAM, GPU + driver, Python and key package versions, git commits of the
third-party checkouts, and the Hugging Face snapshot ids of the model checkpoints in the cache.
"""
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from pathlib import Path

from segkit import REPO_ROOT

PACKAGES = ["torch", "torchvision", "numpy", "scipy", "trimesh", "plyfile", "pye57", "laspy", "pandas", "transformers",
            "huggingface_hub", "timm", "spconv-cu126", "triton-windows", "sam3", "utonia", "matplotlib",
            "fastapi", "uvicorn", "pytest"]
CHECKPOINTS = ["facebook/sam3", "facebook/dinov2-large", "facebook/dinov3-vitl16-pretrain-lvd1689m", "Pointcept/Utonia"]


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def main():
    env = Path(sys.prefix).name
    info = {"environment": env, "python": sys.version.split()[0], "os": platform.platform(),
            "cpu": platform.processor(), "packages": {}}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30)
    except ImportError:
        pass
    q = sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if q:
        name, driver, mem = [x.strip() for x in q.splitlines()[0].split(",")]
        info["gpu"] = {"name": name, "driver": driver, "memory": mem}
    try:
        import torch
        info["torch_cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0))) if torch.cuda.is_available() else None
    except ImportError:
        pass
    for p in PACKAGES:
        try:
            info["packages"][p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    info["third_party_commits"] = {d.name: sh(["git", "-C", str(d), "rev-parse", "--short", "HEAD"])
                                   for d in (REPO_ROOT / "external").iterdir() if (d / ".git").exists()}
    info["repo_commit"] = sh(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"])
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    info["checkpoints"] = {}
    for repo in CHECKPOINTS:
        snaps = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
        if snaps.exists():
            info["checkpoints"][repo] = sorted(p.name[:12] for p in snaps.iterdir())
    blender = sorted(p.name for p in Path(r"C:\Program Files\Blender Foundation").glob("Blender *")) \
        if Path(r"C:\Program Files\Blender Foundation").exists() else []
    info["blender"] = blender
    out = REPO_ROOT / "docs" / "environment" / f"{env.lstrip('.')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
