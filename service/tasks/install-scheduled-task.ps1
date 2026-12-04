# Register/unregister the headless segkit service and tunnel as Windows Scheduled Tasks.
#
# Run from an elevated PowerShell:
#   .\service\tasks\install-scheduled-task.ps1 -All
#   .\service\tasks\install-scheduled-task.ps1 -All -Uninstall
#
# -All registers two AtStartup tasks that run whether the user is logged on or not:
#   segkit-service  tools\serve-service.ps1  (API on 127.0.0.1:8000)
#   segkit-tunnel   tools\tunnel.ps1         (reverse SSH tunnel to heriforge)
#
# Without -All only one task is written, named -TaskName and running -Wrapper
# (default tools\serve-service.ps1), which keeps the older single-task usage working.
#
# The tasks use S4U logon: they run in the user's context at boot without storing the
# password. S4U needs the "Log on as a batch job" right (Administrators have it) and
# loads the user profile, so the SSH key under %USERPROFILE%\.ssh stays readable.
# Pass -UsePassword to fall back to a stored-password logon instead (prompts once).

[CmdletBinding()]
param(
    [string]$TaskName = "segkit-service",
    [string]$User = "$env:USERDOMAIN\$env:USERNAME",
    [string]$Password = "",
    [switch]$UsePassword,
    [string]$Wrapper = "",
    [switch]$All,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$windowsPrincipal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $windowsPrincipal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this script from an elevated PowerShell (Register-ScheduledTask needs administrator)."
}

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

if ($All) {
    $targets = @(
        @{
            Name        = "segkit-service"
            Wrapper     = Join-Path $root "tools\serve-service.ps1"
            Description = "segkit segmentation service on 127.0.0.1:8000 (loopback; expose through the tunnel)."
        },
        @{
            Name        = "segkit-tunnel"
            Wrapper     = Join-Path $root "tools\tunnel.ps1"
            Description = "Reverse SSH tunnel: heriforge 127.0.0.1:18000 -> this host 127.0.0.1:8000."
        }
    )
}
else {
    $wrapperPath = if ([string]::IsNullOrWhiteSpace($Wrapper)) {
        Join-Path $root "tools\serve-service.ps1"
    }
    elseif (Test-Path -LiteralPath $Wrapper) {
        (Resolve-Path -LiteralPath $Wrapper).Path
    }
    else {
        Join-Path $root $Wrapper
    }
    $targets = @(
        @{
            Name        = $TaskName
            Wrapper     = $wrapperPath
            Description = "segkit task ($TaskName)."
        }
    )
}

if ($Uninstall) {
    foreach ($target in $targets) {
        Unregister-ScheduledTask -TaskName $target.Name -Confirm:$false -ErrorAction SilentlyContinue
        Write-Host "Removed Scheduled Task '$($target.Name)'."
    }
    exit 0
}

foreach ($target in $targets) {
    if (-not (Test-Path -LiteralPath $target.Wrapper)) {
        throw "Wrapper not found: $($target.Wrapper)"
    }
}

if ($UsePassword -and [string]::IsNullOrEmpty($Password)) {
    $secure = Read-Host -AsSecureString "Password for $User (stored by the task scheduler)"
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $Password = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

$principal = $null
if ([string]::IsNullOrEmpty($Password)) {
    $principal = New-ScheduledTaskPrincipal -UserId $User -LogonType S4U -RunLevel Highest
}

foreach ($target in $targets) {
    $arguments = '-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $target.Wrapper
    $action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments -WorkingDirectory $root
    # Delayed by 30 s so the network stack is up before the tunnel dials out.
    $trigger = New-ScheduledTaskTrigger -AtStartup
    $trigger.Delay = "PT30S"
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -DontStopOnIdleEnd
    $common = @{
        TaskName    = $target.Name
        Action      = $action
        Trigger     = $trigger
        Settings    = $settings
        Description = $target.Description
        Force       = $true
    }
    if ($principal) {
        Register-ScheduledTask @common -Principal $principal | Out-Null
    }
    else {
        Register-ScheduledTask @common -User $User -Password $Password | Out-Null
    }
    Write-Host "Registered Scheduled Task '$($target.Name)' at startup for $User."
    Write-Host "  Wrapper: $($target.Wrapper)"
}

Write-Host "Logs: $root\data\service\logs"
