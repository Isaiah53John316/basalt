[CmdletBinding(SupportsShouldProcess)]
param()

$ErrorActionPreference = 'Stop'
$configPath = Join-Path $PSScriptRoot 'basalt_config.json'
$pythonPath = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$pythonArgument = '^"?' + [regex]::Escape($pythonPath) + '"?\s+-m\s+serve\.server\s'
$configArgument = '\s--config\s+"?' + [regex]::Escape($configPath) + '"?(?=\s|$)'
$servers = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $command = ([string]$_.CommandLine).Replace('/', '\')
    $command -match $pythonArgument -and $command -match $configArgument
})
$listeners = @(Get-NetTCPConnection -State Listen | Where-Object { $_.OwningProcess -in $servers.ProcessId })

if (!$listeners.Count) {
    if ($servers.Count) { throw 'Basalt is starting or exiting. Retry in a few seconds.' }
    Write-Host "Basalt is already stopped."
    return
}

$port = $listeners[0].LocalPort
$owners = @($listeners.OwningProcess | Sort-Object -Unique)
if ($owners.Count -ne 1) {
    throw "Port $port has multiple listeners. Check which server is running."
}

$serverId = $owners[0]
$server = Get-CimInstance Win32_Process -Filter "ProcessId=$serverId"
$command = ([string]$server.CommandLine).Replace('/', '\')
$configArgument = '--config\s+(?:"' + [regex]::Escape($configPath) + '"|' +
    [regex]::Escape($configPath) + ')(?=\s|$)'
$pythonArgument = '^(?:"' + [regex]::Escape($pythonPath) + '"|' +
    [regex]::Escape($pythonPath) + ')\s'
if ($command -notmatch $pythonArgument -or
    $command -notmatch '(?:^|\s)-m\s+serve\.server(?=\s|$)' -or
    $command -notmatch $configArgument) {
    throw "Port $port is occupied by a process other than this Basalt server."
}

if ($PSCmdlet.ShouldProcess("Basalt on port $port (PID $serverId)", 'Stop server and model workers')) {
    & taskkill.exe /PID $serverId /T /F
    if ($LASTEXITCODE -ne 0) { throw "Could not stop Basalt (PID $serverId)." }

    $deadline = (Get-Date).AddSeconds(10)
    while (Get-NetTCPConnection -State Listen | Where-Object LocalPort -eq $port) {
        if ((Get-Date) -ge $deadline) { throw "Port $port is still in use." }
        Start-Sleep -Milliseconds 250
    }
    Write-Host "Basalt stopped."
}
