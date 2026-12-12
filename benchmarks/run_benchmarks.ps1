param(
    [Parameter(Mandatory=$true)][string]$UpstreamDir,
    [Parameter(Mandatory=$true)][string]$ReleaseExe,
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [Parameter(Mandatory=$true)][string]$FixturesDir,
    [string]$ExpertProfile = "",
    [string]$OutDir = ".\bench_out",
    [int]$Reps = 5,
    [int]$PoolWorkers = 4,
    [double]$ResidentBudgetGib = 10.5
)
$ErrorActionPreference = "Continue"
Get-Process -Name "basalt*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

$origExe = Join-Path $UpstreamDir "bin\basalt.exe"
$bench   = Join-Path $UpstreamDir "bin\basalt-bench.exe"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$common = @(
    "--max-context", "262144", "--kv", "nvfp4", "--max-running", "2",
    "--vram-reserve-mib", "700", "--ple-io", "direct", "--ple-row-cache", "262144",
    "--resident-budget-gib", "$ResidentBudgetGib", "--pool-workers", "$PoolWorkers",
    "--spec", "16", "--reproducible", "--decode-timing", "--wait-stats"
)
if ($ExpertProfile -ne "") {
    $common += @("--expert-profile", $ExpertProfile)
}

$arms = @(
    @{ name="upstream_v073_default"; exe=$origExe;    extra=@("--adapt-every", "1", "--adapt-swaps", "24", "--adapt-decay", "0.85") },
    @{ name="release_exact_prod";    exe=$ReleaseExe; extra=@("--adapt-every", "4", "--adapt-swaps", "16", "--adapt-decay", "0.92") },
    @{ name="release_maxspeed_exp";  exe=$ReleaseExe; extra=@("--adapt-every", "4", "--adapt-swaps", "16", "--adapt-decay", "0.92", "--route-tail-skip", "2", "--exp", "prune_renorm=1") }
)

Push-Location $UpstreamDir
try {
    foreach ($a in $arms) {
        Write-Host "`n=== RUNNING $($a.name) (-r $Reps) ==="
        & $bench --engine $a.exe --model $ModelPath --fixtures $FixturesDir -t conv,struct,prose -r $Reps --seed 42 -o json --logs "$OutDir\logs_$($a.name)" -- @common @($a.extra) > "$OutDir\$($a.name).json" 2> "$OutDir\$($a.name).err"
        Write-Host "  exit=$LASTEXITCODE"
        Start-Sleep -Seconds 3
    }
} finally {
    Pop-Location
}

python (Join-Path $PSScriptRoot "parse_benchmarks.py") --out-dir $OutDir
