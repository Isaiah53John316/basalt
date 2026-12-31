@echo off
setlocal
rem Update-Basalt.bat - stop the live server, swap in the freshly built engine and Python side, restart.
rem Self-contained for this machine's layout (venv + config under D:\LLM\Basalt).
set "REPO=%~dp0..\.."
set "DST=D:\LLM\Basalt\runtime\basalt-v0.10.0-integration"
set "PY=D:\LLM\Basalt\venv\Scripts\python.exe"
set "CFG=D:\LLM\Basalt\basalt_config.json"

echo [update] stopping server...
rem Kill only this runtime's server: the python process owning the port takes its engine children with it.
rem No blanket taskkill /IM basalt.exe - another Basalt tree may be running beside this one.
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8081 " ^| findstr LISTENING') do taskkill /PID %%P /T /F >nul 2>&1

rem Wait for the destination exe to unlock, then copy (retry up to 30 x 2s).
set "TRY=0"
:copy_retry
copy /Y "%REPO%\bin\basalt.exe" "%DST%\bin\basalt.exe" >nul 2>&1
if not errorlevel 1 goto copied
set /a TRY+=1
if %TRY% geq 30 (
    echo [update] ERROR: could not copy after 30 tries - exe still locked.
    exit /b 1
)
powershell.exe -NoProfile -Command "Start-Sleep -Seconds 2" >nul
goto copy_retry

:copied
rem The other engine executables ship with the same build.
for %%E in (basalt-bench.exe basalt-device.exe basalt-vision.exe) do copy /Y "%REPO%\bin\%%E" "%DST%\bin\%%E" >nul 2>&1
rem The Python side: the server, the release data/docs trees, the packed tools and the pinned dependency files.
rem serve/ keeps the release shape (no tests); data/ and docs/ mirror the tree exactly.
robocopy "%REPO%\serve" "%DST%\serve" /MIR /XD tests __pycache__ /NFL /NDL >nul
robocopy "%REPO%\data" "%DST%\data" /MIR /XD __pycache__ /NFL /NDL >nul
robocopy "%REPO%\docs" "%DST%\docs" /MIR /XD __pycache__ /NFL /NDL >nul
copy /Y "%REPO%\tools\tokenizer.py" "%DST%\tools\tokenizer.py" >nul
copy /Y "%REPO%\tools\model_file.py" "%DST%\tools\model_file.py" >nul
copy /Y "%REPO%\tools\migrations\config_v1_to_v2.py" "%DST%\tools\migrations\config_v1_to_v2.py" >nul
for %%F in (pyproject.toml uv.lock LICENSE README.md THIRD_PARTY_LICENSES) do copy /Y "%REPO%\%%F" "%DST%\%%F" >nul

echo [update] engine and server swapped. restarting...
rem Start-Basalt.ps1 maps the config's exp switches to the engine environment and starts the server.
set "PYTHONPATH=D:\LLM\Basalt\custom\basalt-fork"
start "basalt-server" /D "D:\LLM\Basalt" powershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\LLM\Basalt\Start-Basalt.ps1"
exit /b 0
