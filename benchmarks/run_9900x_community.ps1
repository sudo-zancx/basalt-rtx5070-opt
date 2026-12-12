<#
.SYNOPSIS
    One-command Ryzen 9 9900X (Zen 5 AVX-512) + PCIe 5.0 benchmark & upstream community-1 runner.
.DESCRIPTION
    1. Runs upstream `basalt-bench --community` against a clean jesdga95/basalt build and writes
       the verified JSON row into `<UpstreamForkDir>\docs\community\runs\qwen4-35b-a3b\` for an
       official upstream leaderboard PR.
    2. Runs the 5-run head-to-head `basalt-rtx5070-opt` comparison (`upstream` vs `exact_prod`
       vs `maxspeed_exp`) tuned for 12-core Zen 5 (`--pool-workers 10`).
.EXAMPLE
    .\benchmarks\run_9900x_community.ps1 `
      -UpstreamBinDir ".\upstream-build\bin" `
      -ReleaseExe ".\dist\basalt-v0.7.3-opt.1-windows-x64-sm120\bin\basalt.exe" `
      -ModelPath ".\models\Qwen4-35B-A3B-NVFP4.gguf" `
      -FixturesDir ".\fixtures" `
      -UpstreamForkDir ".\basalt-fork" `
      -Submitter "sudo-zancx"
#>
param(
    [Parameter(Mandatory=$true)][string]$UpstreamBinDir,
    [Parameter(Mandatory=$true)][string]$ReleaseExe,
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [Parameter(Mandatory=$true)][string]$FixturesDir,
    [string]$UpstreamForkDir = "",
    [string]$Submitter = "sudo-zancx",
    [string]$ExpertProfile = "",
    [string]$OutDir = ".\bench_out_9900x",
    [int]$Reps = 5,
    [int]$PoolWorkers = 10,
    [double]$ResidentBudgetGib = 10.5,
    [switch]$SkipCommunity,
    [switch]$SkipReleaseSuite
)

$ErrorActionPreference = "Stop"

# Ensure no stray inference process holds VRAM or steals CPU threads
Get-Process -Name "basalt*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$upstreamExe = Join-Path $UpstreamBinDir "basalt.exe"
$benchExe    = Join-Path $UpstreamBinDir "basalt-bench.exe"

if (-not (Test-Path $benchExe)) {
    throw "basalt-bench.exe not found at $benchExe"
}

if (-not $SkipCommunity) {
    Write-Host "`n=== [1/2] Running Official Upstream --community Benchmark ===" -ForegroundColor Cyan
    $commArgs = @(
        "--community",
        "--submitter", $Submitter,
        "--engine", $upstreamExe,
        "--model", $ModelPath,
        "--fixtures", $FixturesDir,
        "--logs", (Join-Path $OutDir "logs_community")
    )
    if ($UpstreamForkDir -ne "") {
        $commDir = Join-Path $UpstreamForkDir "docs\community"
        $commArgs += @("--community-dir", $commDir)
        Write-Host "  Output community dir: $commDir"
    }
    & $benchExe @commArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "basalt-bench --community exited with code $LASTEXITCODE (note: --community requires a clean git-checkout build of basalt-bench.exe)"
    } else {
        Write-Host "  Official community-1 run complete!" -ForegroundColor Green
    }
    Start-Sleep -Seconds 3
}

if (-not $SkipReleaseSuite) {
    Write-Host "`n=== [2/2] Running 5-Run Zen 5 Release Suite (pool_workers=$PoolWorkers) ===" -ForegroundColor Cyan
    $upstreamRoot = Split-Path -Parent $UpstreamBinDir
    $runner = Join-Path $PSScriptRoot "run_benchmarks.ps1"
    $suiteArgs = @{
        UpstreamDir       = $upstreamRoot
        ReleaseExe        = $ReleaseExe
        ModelPath         = $ModelPath
        FixturesDir       = $FixturesDir
        OutDir            = (Join-Path $OutDir "release_suite")
        Reps              = $Reps
        PoolWorkers       = $PoolWorkers
        ResidentBudgetGib = $ResidentBudgetGib
    }
    if ($ExpertProfile -ne "") {
        $suiteArgs["ExpertProfile"] = $ExpertProfile
    }
    & $runner @suiteArgs
}

Write-Host "`nDone! Results saved under: $OutDir" -ForegroundColor Green
