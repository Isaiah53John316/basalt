@echo off
setlocal
rem Update-Basalt.bat - stop the live server, swap in the freshly built engine, restart.
rem Self-contained for this machine's layout (venv + config under D:\LLM\Basalt).
set "SRC=%~dp0..\..\bin\basalt.exe"
set "DST=D:\LLM\Basalt\runtime\basalt-v0.10.0-integration\bin\basalt.exe"
set "PY=D:\LLM\Basalt\venv\Scripts\python.exe"
set "CFG=D:\LLM\Basalt\basalt_config.json"
set "RUNTIME=D:\LLM\Basalt\runtime\basalt-v0.10.0-integration"

echo [update] stopping server...
taskkill /IM basalt.exe /F >nul 2>&1
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8081 " ^| findstr LISTENING') do taskkill /PID %%P /T /F >nul 2>&1

rem Wait for the destination exe to unlock, then copy (retry up to 30 x 2s).
set "TRY=0"
:copy_retry
copy /Y "%SRC%" "%DST%" >nul 2>&1
if not errorlevel 1 goto copied
set /a TRY+=1
if %TRY% geq 30 (
    echo [update] ERROR: could not copy after 30 tries - exe still locked.
    exit /b 1
)
powershell.exe -NoProfile -Command "Start-Sleep -Seconds 2" >nul
goto copy_retry

:copied
echo [update] engine swapped. restarting...
set "PATH=D:\LLM\Basalt\venv\Scripts;D:\LLM\Basalt\venv\Lib\site-packages\nvidia\cu13\bin\x86_64;%PATH%"
start "basalt-server" /D "D:\LLM\Basalt" "%PY%" -m serve.server --engine-bin "%DST%" --config "%CFG%" --exp moe_cfg=3 --exp mid_db=1
exit /b 0
