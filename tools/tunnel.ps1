# Reverse tunnel for the headless service: remote 127.0.0.1:18000 -> local 127.0.0.1:8000.
#
#   .\tools\tunnel.ps1
#
# Environment (all optional):
#   SEGKIT_TUNNEL_KEY  path to the SSH private key; if unset, ssh uses its normal agent/config
#   HERIFORGE_HOST     default 10.20.111.140
#   HERIFORGE_USER     default root
#
# The loop reconnects with exponential backoff (5 s, capped at 60 s). Stop with Ctrl+C.

$ErrorActionPreference = "Stop"

$hostName = if ([string]::IsNullOrWhiteSpace($env:HERIFORGE_HOST)) { "10.20.111.140" } else { $env:HERIFORGE_HOST }
$userName = if ([string]::IsNullOrWhiteSpace($env:HERIFORGE_USER)) { "root" } else { $env:HERIFORGE_USER }
$keyPath = $env:SEGKIT_TUNNEL_KEY

$sshArgs = @(
    "-N",
    "-R", "127.0.0.1:18000:127.0.0.1:8000",
    "-o", "ExitOnForwardFailure=yes",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3"
)

if (-not [string]::IsNullOrWhiteSpace($keyPath)) {
    if (-not (Test-Path -LiteralPath $keyPath)) {
        throw "SEGKIT_TUNNEL_KEY not found: $keyPath"
    }
    $sshArgs += @("-i", $keyPath, "-o", "IdentitiesOnly=yes")
}

$destination = "$userName@$hostName"
$delay = 5

while ($true) {
    Write-Host "[$(Get-Date -Format o)] ssh -N -R 127.0.0.1:18000:127.0.0.1:8000 $destination"
    $started = Get-Date
    & ssh @sshArgs $destination
    $code = $LASTEXITCODE

    if ($code -eq 0) {
        exit 0
    }
    if (((Get-Date) - $started).TotalSeconds -ge 60) {
        $delay = 5
    }
    Write-Warning "ssh exited with code $code; reconnecting in $delay s"
    Start-Sleep -Seconds $delay
    $delay = [Math]::Min($delay * 2, 60)
}
