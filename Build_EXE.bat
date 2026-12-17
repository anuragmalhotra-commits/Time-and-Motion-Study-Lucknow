@echo off
setlocal EnableExtensions
title Build InSight_Engine.exe
cd /d "%~dp0"

echo ===============================================================================
echo   Building InSight_Engine.exe (Pure Desktop Analysis Engine - Zero Streamlit)
echo   Connects directly to local CV library: cv_library.py (YOLOv11 + PyTorch)
echo ===============================================================================
echo.

if exist "C:\repnetvenv\Scripts\python.exe" (
    set "VPY=C:\repnetvenv\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "VPY=.venv\Scripts\python.exe"
) else (
    set "VPY=python"
)

"%VPY%" build_exe.py --standalone
if errorlevel 1 (
    echo.
    echo [ERROR] Build failed. Check the messages above.
    pause
    exit /b 1
)

echo.
echo [DONE] InSight_Engine.exe is ready!
echo        Double-click InSight_Engine.exe to launch the pure desktop engine.
echo        Local CV library file: cv_library.py
echo.
pause
exit /b 0
