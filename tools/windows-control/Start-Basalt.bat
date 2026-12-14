@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Basalt.ps1"
if errorlevel 1 (
    pause
    exit /b 1
)
