param(
    [Parameter(Mandatory = $true)]
    [string]$HostName,
    [string]$User = "root",
    [int]$LocalPort = 8000,
    [int]$RemotePort = 8000,
    [string]$IdentityFile = ""
)

$ErrorActionPreference = "Stop"

$target = "${User}@${HostName}"
$forward = "${LocalPort}:127.0.0.1:${RemotePort}"
$args = @("-N", "-L", $forward)

if ($IdentityFile) {
    $args += @("-i", $IdentityFile)
}

$args += $target

Write-Host "Starting SSH tunnel: localhost:$LocalPort -> $target:127.0.0.1:$RemotePort"
Write-Host "Keep this window open while the experiment is running."
ssh @args
