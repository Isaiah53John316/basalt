$ErrorActionPreference = 'Stop'
$config = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'basalt_config.json') -Raw | ConvertFrom-Json
$port = if ($config.server.port) { $config.server.port } else { 8081 }
if (Get-NetTCPConnection -State Listen | Where-Object LocalPort -eq $port) {
    Write-Host "Port $port is already in use. If Basalt is running, use Restart-Basalt.bat to apply edits."
    exit 1
}
# Removing the shared KV option selects the original all-model runtime.
$runtime = Join-Path $PSScriptRoot 'runtime/basalt-v0.7.3-windows-x64'
if ($null -ne $config.engine.'kv-vram-mib' -or @($config.models | Where-Object { $null -ne $_.'kv-vram-mib' }).Count -gt 0) {
    $runtime = Join-Path $PSScriptRoot 'runtime/basalt-v0.7.3-live'
}
$cuda = Join-Path $PSScriptRoot 'cuda13'
$runtimeDlls = Join-Path $PSScriptRoot 'venv/Lib/site-packages/nvidia/cu13/bin/x86_64'
foreach ($library in 'cublas64_13.dll', 'cublasLt64_13.dll') {
    if (!(Test-Path -LiteralPath (Join-Path $cuda $library) -PathType Leaf)) {
        throw "Basalt's local CUDA libraries are missing $library under $cuda"
    }
}
# Basalt loads the shared FFmpeg libraries for video from its own process PATH.
$ffmpegDlls = Join-Path $PSScriptRoot 'ffmpeg/9.1/bin'
$env:Path = "$(Join-Path $PSScriptRoot 'venv/Scripts');$runtimeDlls;$cuda;$ffmpegDlls;$env:Path"
Push-Location $runtime
try {
    & (Join-Path $runtime 'bin/basalt.exe') serve --python (Join-Path $PSScriptRoot 'venv/Scripts/python.exe') --config (Join-Path $PSScriptRoot 'basalt_config.json')
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
