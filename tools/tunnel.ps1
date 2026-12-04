# Reverse tunnel for the headless service: remote 127.0.0.1:18000 -> local 127.0.0.1:8000.
#
#   .\tools\tunnel.ps1
#
# Environment (all optional):
#   SEGKIT_TUNNEL_KEY  path to the SSH private key; defaults to %USERPROFILE%\.ssh\segkit_tunnel
#                      when that file exists, otherwise ssh's normal agent/config is used
#   HERIFORGE_HOST     default 10.20.111.140
#   HERIFORGE_USER     default root
#
# The loop reconnects with exponential backoff (5 s, capped at 60 s). Stop with Ctrl+C.
# Every line is also appended to data\service\logs\tunnel-<date>.log so a Scheduled
# Task (which has no console) leaves a trace.

param([string]$KeyPath = $env:SEGKIT_TUNNEL_KEY)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $root "data\service\logs"
$logFile = Join-Path $logDir ("tunnel-{0}.log" -f (Get-Date -Format "yyyyMMdd"))

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format o), $Message
    Write-Host $line
    try {
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
        Add-Content -LiteralPath $logFile -Value $line -Encoding utf8
    }
    catch {
        # Logging must never take the tunnel down.
    }
}

$hostName = if ([string]::IsNullOrWhiteSpace($env:HERIFORGE_HOST)) { "10.20.111.140" } else { $env:HERIFORGE_HOST }
$userName = if ([string]::IsNullOrWhiteSpace($env:HERIFORGE_USER)) { "root" } else { $env:HERIFORGE_USER }

if ([string]::IsNullOrWhiteSpace($KeyPath)) {
    $candidate = Join-Path $env:USERPROFILE ".ssh\segkit_tunnel"
    if (Test-Path -LiteralPath $candidate) { $KeyPath = $candidate }
}

$sshArgs = @(
    "-N",
    "-R", "127.0.0.1:18000:127.0.0.1:8000",
    "-o", "ExitOnForwardFailure=yes",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3"
)

if (-not [string]::IsNullOrWhiteSpace($KeyPath)) {
    if (-not (Test-Path -LiteralPath $KeyPath)) {
        throw "SEGKIT_TUNNEL_KEY not found: $KeyPath"
    }
    $sshArgs += @("-i", $KeyPath, "-o", "IdentitiesOnly=yes")
}

$destination = "$userName@$hostName"
$delay = 5

Write-Log "tunnel starting: 127.0.0.1:18000 -> 127.0.0.1:8000 via $destination (key: $(if ($KeyPath) { $KeyPath } else { 'ssh default' }))"

while ($true) {
    Write-Log "ssh -N -R 127.0.0.1:18000:127.0.0.1:8000 $destination"
    $started = Get-Date
    & ssh @sshArgs $destination
    $code = $LASTEXITCODE

    if ($code -eq 0) {
        Write-Log "ssh exited cleanly; stopping"
        exit 0
    }
    if (((Get-Date) - $started).TotalSeconds -ge 60) {
        $delay = 5
    }
    Write-Log "ssh exited with code $code; reconnecting in $delay s"
    Start-Sleep -Seconds $delay
    $delay = [Math]::Min($delay * 2, 60)
}
