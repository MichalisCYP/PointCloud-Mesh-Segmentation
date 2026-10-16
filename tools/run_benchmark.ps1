# Run the three methods on one benchmark, one after the other (no GPU sharing), each scored at the end.
#   powershell -ExecutionPolicy Bypass -File tools\run_benchmark.ps1 -Dataset arch -Classes arch
#   powershell -ExecutionPolicy Bypass -File tools\run_benchmark.ps1 -Dataset annfass -Classes annfass
# Log: <modality>\methods\benchmark_<dataset>.log
param([string]$Dataset = "arch", [string]$Classes = "arch", [string]$Sam3Args = "--views both")
$ErrorActionPreference = "Continue"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$modality = if (Test-Path "mesh\datasets\$Dataset") { "mesh" } else { "pointcloud" }
$log = "$modality\methods\benchmark_$Dataset.log"
function Say($m) { "$(Get-Date -Format 'HH:mm') $m" | Tee-Object -FilePath $log -Append }

while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'prepare\.py' }) { Start-Sleep 20 }

Say "sam3_multiview: start"
& .venv\Scripts\python.exe -W ignore tools\run_dataset.py --method sam3_multiview --dataset $Dataset --classes $Classes -- --save-views $Sam3Args.Split(' ') *>> $log
Say "sam3_multiview: exit $LASTEXITCODE"

Say "dinov3_probe: start"
& .venv\Scripts\python.exe -W ignore "$modality\methods\dinov3_probe\segment.py" --dataset $Dataset --classes $Classes *>> $log
Say "dinov3_probe: exit $LASTEXITCODE"

Say "utonia_probe: start"
& .venv-utonia\Scripts\python.exe -W ignore "$modality\methods\utonia_probe\segment.py" --dataset $Dataset --classes $Classes *>> $log
Say "utonia_probe: exit $LASTEXITCODE"
