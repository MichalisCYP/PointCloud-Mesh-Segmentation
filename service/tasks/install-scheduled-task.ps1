# Register/unregister the headless segkit service as a Windows Scheduled Task.
#
# Run from an elevated PowerShell:
#   .\service\tasks\install-scheduled-task.ps1 -User "DOMAIN\user"
#   .\service\tasks\install-scheduled-task.ps1 -User "DOMAIN\user" -Uninstall
#
# An AtStartup task using LogonType Password needs the account password. If
# -Password is omitted, the script prompts for it securely; it is only passed to
# Register-ScheduledTask and is not written to this repo. The account must be
# allowed to run batch jobs and must have access to the GPU, .venv-utonia and
# data\service.

[CmdletBinding()]
param(
    [string]$TaskName = "segkit-service",
    [string]$User = "$env:USERDOMAIN\$env:USERNAME",
    [string]$Password = "",
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$windowsPrincipal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $windowsPrincipal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this script from an elevated PowerShell (Register-ScheduledTask needs administrator)."
}

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Removed Scheduled Task '$TaskName'."
    exit 0
}

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$wrapper = Join-Path $root "tools\serve-service.ps1"
if (-not (Test-Path -LiteralPath $wrapper)) {
    throw "Wrapper not found: $wrapper"
}

if ([string]::IsNullOrEmpty($Password)) {
    $secure = Read-Host -AsSecureString "Password for $User (needed to store the AtStartup task)"
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $Password = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

$arguments = '-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $wrapper
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -User $User -Password $Password -Force `
    -Description "segkit segmentation service on 127.0.0.1:8000 (loopback; expose through the tunnel)." | Out-Null

Write-Host "Registered Scheduled Task '$TaskName' at startup for $User."
Write-Host "Wrapper: $wrapper"
Write-Host "Logs:    $root\data\service\logs"
