# Overnight ANNFASS run of the two supervised probes, one after the other (no GPU sharing).
#   powershell -ExecutionPolicy Bypass -File tools\overnight_annfass.ps1
# Waits for any running ground-truth preparation, then runs dino (DINOv3 if accessible, else DINOv2)
# and Utonia. Each writes its results + scores under mesh\methods\<method>\results\.
$ErrorActionPreference = "Continue"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "mesh\methods\overnight_annfass.log"

function Say($m) { "$(Get-Date -Format 'HH:mm') $m" | Tee-Object -FilePath $log -Append }

while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'prepare\.py' }) {
    Start-Sleep 30
}
Say "ground truth ready: $((Get-ChildItem data\ground_truth\annfass -Recurse -Filter *_gt.ply).Count) buildings"

Say "dino probe: start"
& .venv\Scripts\python.exe -W ignore mesh\methods\dinov3_probe\segment.py *>> $log
Say "dino probe: exit $LASTEXITCODE"

Say "utonia probe: start"
& .venv-utonia\Scripts\python.exe -W ignore mesh\methods\utonia_probe\segment.py *>> $log
Say "utonia probe: exit $LASTEXITCODE"
