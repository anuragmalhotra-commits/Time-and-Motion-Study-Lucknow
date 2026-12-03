@echo off
setlocal EnableExtensions
title InSight Time and Motion Engine
cd /d "%~dp0"

if exist "InSight_Engine.exe" (
    echo Launching InSight_Engine.exe ...
    start "" "InSight_Engine.exe"
    exit /b 0
)

if exist "C:\repnetvenv\Scripts\python.exe" (
    set "VPY=C:\repnetvenv\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "VPY=.venv\Scripts\python.exe"
) else (
    set "VPY=python"
)

echo Launching Pure Desktop Analysis Engine (pure_engine_app.py) ...
"%VPY%" pure_engine_app.py
if errorlevel 1 pause
