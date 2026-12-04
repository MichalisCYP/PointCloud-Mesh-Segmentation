# Headless service wrapper for the Windows Scheduled Task.
# Run tools\serve-service.ps1 directly to test it; it never prompts.
# Logs go to data\service\logs\service-<timestamp>.{out,err}.log.

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

if ([string]::IsNullOrWhiteSpace($env:SEGKIT_HOST)) { $env:SEGKIT_HOST = "127.0.0.1" }
if ([string]::IsNullOrWhiteSpace($env:SEGKIT_PORT)) { $env:SEGKIT_PORT = "8000" }
# Headless deployments are usually behind the tunnel: docs are opt-in there.
if ([string]::IsNullOrWhiteSpace($env:SEGKIT_DOCS)) { $env:SEGKIT_DOCS = "0" }

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

$python = Join-Path $root ".venv-utonia\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error "Python not found: $python (recreate .venv-utonia first)"
    exit 1
}

$logDir = Join-Path $root "data\service\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$outLog = Join-Path $logDir "service-$stamp.out.log"
$errLog = Join-Path $logDir "service-$stamp.err.log"
"[$(Get-Date -Format o)] starting service host=$($env:SEGKIT_HOST) port=$($env:SEGKIT_PORT) docs=$($env:SEGKIT_DOCS)" |
    Out-File -FilePath $outLog -Encoding utf8 -Append

# uvicorn logs to stderr, which PowerShell 5.1 turns into a terminating
# NativeCommandError while $ErrorActionPreference is "Stop". Keep it "Stop" for
# the checks above, then let the server's output go to the logs untouched.
$ErrorActionPreference = "Continue"
& $python -m service.launch 1>> $outLog 2>> $errLog
exit $LASTEXITCODE
