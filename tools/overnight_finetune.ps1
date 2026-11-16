# Overnight end-to-end fine-tuning of Utonia (segkit/methods/utonia_finetune.py), one job after another.
#   powershell -ExecutionPolicy Bypass -File tools\overnight_finetune.ps1
# Jobs, in priority order (about 10 h in total on the Quadro RTX 6000):
#   1. ArCH official split   5000 steps      ~2 h    -> pointcloud\methods\utonia_finetune\results\eval_arch_arch.json
#   2. ANNFASS official      5000 steps      ~2.5 h  -> mesh\methods\utonia_finetune\results\eval_annfass_annfass.json
#   3. ArCH 5-fold CV        3000 steps/fold ~5.5 h  -> pointcloud\methods\utonia_finetune\results\eval_arch_arch_cv.json
# Progress: pointcloud\methods\overnight_finetune.log (plus a train_*.log per job in each results folder).
# Keeps the PC awake while it runs. A failed job is logged and the next one starts.
$ErrorActionPreference = "Continue"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "pointcloud\methods\overnight_finetune.log"
function Say($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $m" | Out-File -FilePath $log -Append -Encoding utf8 }

# Stop Windows sleeping while this script runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

# Wait for any other GPU job from this repo to finish first.
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'segment\.py|run_dataset\.py' }) {
    Start-Sleep 60
}

$py = ".venv-utonia\Scripts\python.exe"
$jobs = @(
    @{ name = "ArCH official";   args = @("pointcloud\methods\utonia_finetune\segment.py", "--steps", "5000") },
    @{ name = "ANNFASS official"; args = @("mesh\methods\utonia_finetune\segment.py", "--steps", "5000", "--crop", "10000") },
    @{ name = "ArCH 5-fold CV";  args = @("pointcloud\methods\utonia_finetune\segment.py", "--cv", "--steps", "3000") }
)
Say "overnight fine-tuning: start"
foreach ($j in $jobs) {
    Say "$($j.name): start"
    & $py -W ignore @($j.args) *>> "pointcloud\methods\overnight_finetune.out"
    Say "$($j.name): exit $LASTEXITCODE"
}
Say "overnight fine-tuning: all done"
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
