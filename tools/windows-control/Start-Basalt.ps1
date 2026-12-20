param([switch]$CheckSettings, [switch]$Integration)
$ErrorActionPreference = 'Stop'
$config = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'basalt_config.json') -Raw | ConvertFrom-Json
$port = if ($config.server.port) { $config.server.port } else { 8081 }
if (!$CheckSettings -and (Get-NetTCPConnection -State Listen | Where-Object LocalPort -eq $port)) {
    Write-Host "Port $port is already in use. If Basalt is running, use Restart-Basalt.bat to apply edits."
    exit 1
}
# Removing the shared KV option selects the original all-model runtime.
$runtime = Join-Path $PSScriptRoot 'runtime/basalt-v0.7.3-windows-x64'
if ($null -ne $config.engine.'kv-vram-mib' -or @($config.models | Where-Object { $null -ne $_.'kv-vram-mib' }).Count -gt 0) {
    $runtime = Join-Path $PSScriptRoot 'runtime/basalt-v0.7.3-live'
}
$candidate = Join-Path $PSScriptRoot 'runtime/basalt-v0.10.0-integration'
if (!(Test-Path -LiteralPath "$candidate/bin/basalt.exe")) { $candidate = Join-Path $PSScriptRoot 'runtime/basalt-v0.8.0-integration' }
if (!(Test-Path -LiteralPath "$candidate/bin/basalt.exe")) { $candidate = Join-Path $PSScriptRoot 'runtime/basalt-v0.7.3-integration' }
if ($Integration -or (($runtime -like '*-live') -and (Test-Path -LiteralPath "$candidate/bin/basalt.exe"))) {
    $runtime = $candidate
}
# The engine reads gdn_fold through --exp. Map the other panel choices to its process environment.
$knob_args = @()
if ($runtime -notlike '*-windows-x64') {
    $switches = @{draft_cost='BASALT_EXP_DRAFT_COST'; expert_cost='BASALT_EXP_EXPERT_COST'; direct_nvfp4='BASALT_EXP_DIRECT_NVFP4'; kv_prefetch='BASALT_EXP_KV_PREFETCH'; kv_locality='BASALT_EXP_KV_LOCALITY'}
    # The knob ranges are declared once in data/live_tuning.json; this copy is generated from it by tools/live_tuning_gen.py.
    $spec = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'live_tuning.json') -Raw | ConvertFrom-Json
    $knobs = @{moe_cfg=@($spec.knobs.'moe-cfg'.min,$spec.knobs.'moe-cfg'.max); hc_2cta=@($spec.knobs.'hc-2cta'.min,$spec.knobs.'hc-2cta'.max); mid_db=@($spec.knobs.'mid-db'.min,$spec.knobs.'mid-db'.max)}
    $selected = @{}
    foreach ($part in ([string]$config.engine.exp).Split(',')) {
        $key,$value = $part -split '=',2
        if ($switches.ContainsKey($key)) {
            if ($value -notmatch '^[01]$') { throw "Expected 0 or 1 for $key" }
            $selected[$key] = $value
        } elseif ($knobs.ContainsKey($key)) {
            if ($value -notmatch '^\d+$' -or [int]$value -lt $knobs[$key][0] -or [int]$value -gt $knobs[$key][1]) {
                throw "Expected $key between $($knobs[$key][0]) and $($knobs[$key][1])"
            }
            $knob_args += @('--exp', "$key=$value")
        }
    }
    foreach ($key in $switches.Keys) {
        $name = $switches[$key]
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($selected.ContainsKey($key)) { $value = $selected[$key] }
        elseif ($null -eq $value) { $value = if ($key -eq 'draft_cost') {'1'} else {'0'} }
        [Environment]::SetEnvironmentVariable($name,$value,'Process')
    }
}
if ($CheckSettings) {
    if (!(Test-Path -LiteralPath "$runtime/bin/basalt.exe")) {throw "Engine unavailable in $runtime"}
    [pscustomobject]@{Runtime=$runtime; Draft=$env:BASALT_EXP_DRAFT_COST; Experts=$env:BASALT_EXP_EXPERT_COST; Direct=$env:BASALT_EXP_DIRECT_NVFP4; KVPrefetch=$env:BASALT_EXP_KV_PREFETCH; KVLocality=$env:BASALT_EXP_KV_LOCALITY; Exp=$config.engine.exp}
    return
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
    & (Join-Path $runtime 'bin/basalt.exe') serve --python (Join-Path $PSScriptRoot 'venv/Scripts/python.exe') --config (Join-Path $PSScriptRoot 'basalt_config.json') @knob_args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
