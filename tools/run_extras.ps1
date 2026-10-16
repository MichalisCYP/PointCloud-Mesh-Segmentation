# One-off chain for the report extras (2026-10-16): ArCH cross-validation of the probes, fusion runs.
# Runs sequentially; each step scores itself. Log: pointcloud\methods\extras.log
$ErrorActionPreference = "Continue"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "pointcloud\methods\extras.log"
function Say($m) { "$(Get-Date -Format 'HH:mm') $m" | Tee-Object -FilePath $log -Append }
function Step($name, $exe, $arguments) {
    Say "${name}: start"
    & $exe @arguments *>> $log
    Say "${name}: exit $LASTEXITCODE"
}

Step "utonia CV (ArCH)" ".venv-utonia\Scripts\python.exe" @("-W", "ignore", "pointcloud\methods\utonia_probe\segment.py", "--cv")
Step "dino CV (ArCH)"   ".venv\Scripts\python.exe"        @("-W", "ignore", "pointcloud\methods\dinov3_probe\segment.py", "--cv")
Step "fusion (ArCH)"    ".venv-utonia\Scripts\python.exe" @("-W", "ignore", "pointcloud\methods\fusion_probe\segment.py")
Step "fusion CV (ArCH)" ".venv-utonia\Scripts\python.exe" @("-W", "ignore", "pointcloud\methods\fusion_probe\segment.py", "--cv")
Step "fusion (ANNFASS)" ".venv-utonia\Scripts\python.exe" @("-W", "ignore", "mesh\methods\fusion_probe\segment.py")
Say "extras done"
