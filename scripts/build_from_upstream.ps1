param(
    [Parameter(Mandatory=$true)][string]$UpstreamRepo,
    [string]$BuildDir     = ".\build",
    [string]$CudaToolkit  = $env:CUDA_PATH,
    [string]$CudaArch     = "120",
    [int]$Jobs            = 6
)
$ErrorActionPreference = "Stop"
$PatchFile = Join-Path $PSScriptRoot "..\patches\combined-release.patch"

if (-not $CudaToolkit) { throw "Set -CudaToolkit or CUDA_PATH environment variable." }
Write-Host "Applying combined-release.patch cleanly to $UpstreamRepo..."
git -C $UpstreamRepo checkout -- .
git -C $UpstreamRepo apply $PatchFile

$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmd /c "call `"$vcvars`" >nul && cmake -S `"$UpstreamRepo`" -B `"$BuildDir`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_CUDA_ARCHITECTURES=$CudaArch -DCUDAToolkit_ROOT=`"$CudaToolkit`" -DCMAKE_CUDA_COMPILER=`"$CudaToolkit\bin\nvcc.exe`" && cmake --build `"$BuildDir`" --target basalt -j $Jobs"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Build complete: $UpstreamRepo\bin\basalt.exe"
