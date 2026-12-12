param(
    [Parameter(Mandatory=$true)][string]$Version,
    [Parameter(Mandatory=$true)][string]$ReleaseBinDir,
    [string]$OutDir = ".\dist",
    [switch]$PublishGitHub
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$StageDir = Join-Path $OutDir "basalt-$Version-windows-x64-sm120"
$ZipPath  = Join-Path $OutDir "basalt-$Version-windows-x64-sm120.zip"

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path "$StageDir\bin", "$StageDir\configs", "$StageDir\patches", "$StageDir\scripts" | Out-Null

# Copy compiled release binary + runtime metadata (exclude huge models/caches)
Copy-Item (Join-Path $ReleaseBinDir "basalt.exe") "$StageDir\bin\basalt.exe" -Force
Copy-Item (Join-Path $RepoRoot "configs\*.json") "$StageDir\configs\" -Force
Copy-Item (Join-Path $RepoRoot "patches\*.patch") "$StageDir\patches\" -Force
Copy-Item (Join-Path $RepoRoot "scripts\start_*.ps1") "$StageDir\scripts\" -Force
foreach ($f in @("README.md", "CHANGELOG.md", "LICENSE", "THIRD_PARTY_LICENSES", "SHA256SUMS.txt")) {
    Copy-Item (Join-Path $RepoRoot $f) "$StageDir\$f" -Force
}

if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path "$StageDir\*" -DestinationPath $ZipPath -CompressionLevel Optimal
$zipHash = (Get-FileHash $ZipPath -Algorithm SHA256).Hash
Write-Host "Packaged: $ZipPath"
Write-Host "ZIP SHA256: $zipHash"

if ($PublishGitHub) {
    Push-Location $RepoRoot
    try {
        git tag -f $Version
        git push origin $Version --force
        gh release create $Version $ZipPath (Join-Path $RepoRoot "SHA256SUMS.txt") `
            --title "Basalt RTX 5070 + Zen 3/5 Optimization Release ($Version)" `
            --notes-file (Join-Path $RepoRoot "CHANGELOG.md")
    } finally {
        Pop-Location
    }
}
