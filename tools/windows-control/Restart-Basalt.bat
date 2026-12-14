@echo off
"%~dp0venv\Scripts\python.exe" -m json.tool "%~dp0basalt_config.json" >nul
if errorlevel 1 (
    echo Fix the JSON error above before restarting Basalt.
    pause
    exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Stop-Basalt.ps1"
if errorlevel 1 (
    pause
    exit /b 1
)
call "%~dp0Start-Basalt.bat"
exit /b %errorlevel%
