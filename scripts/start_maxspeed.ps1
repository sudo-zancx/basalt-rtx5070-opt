param(
    [string]$EngineRoot = ".",
    [string]$ConfigPath = ".\configs\experimental_maxspeed.json",
    [string]$HostAddr   = "127.0.0.1",
    [int]$Port          = 8089
)
$ErrorActionPreference = "Stop"
Get-Process -Name "basalt*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1
& (Join-Path $EngineRoot "bin\basalt.exe") serve --config $ConfigPath --host $HostAddr --port $Port
