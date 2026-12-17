@echo off
setlocal enabledelayedexpansion
title AI-Powered Medical Image Analysis - Developed by Mohammad Tashfeen
color 0B

echo ============================================================================
echo   AI-POWERED MEDICAL IMAGE ANALYSIS
echo   Developed by Mohammad Tashfeen
echo ============================================================================
echo.

cd /d "%~dp0"

REM Prefer Python 3.12 via py launcher on Windows if available
set "PYTHON_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.12 --version >nul 2>&1
    if !errorlevel!==0 (
        set "PYTHON_CMD=py -3.12"
    ) else (
        set "PYTHON_CMD=py -3"
    )
)
if not defined PYTHON_CMD (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PYTHON_CMD=python"
    ) else (
        echo [ERROR] Python 3.12+ was not found on PATH.
        echo Please install Python 3.12 64-bit from https://www.python.org/downloads/
        pause
        exit /b 1
    )
)

echo [1/4] Detected Python: %PYTHON_CMD%

if not exist ".venv\Scripts\activate.bat" (
    echo [2/4] Creating isolated virtual environment (.venv)...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/4] Using existing virtual environment (.venv).
)

call ".venv\Scripts\activate.bat"

python -c "import flask, tensorflow, cv2, PIL, sklearn" >nul 2>&1
if errorlevel 1 (
    echo [3/4] Installing dependencies from requirements.txt (first run only)...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. Check internet connection.
        pause
        exit /b 1
    )
) else (
    echo [3/4] All required Python dependencies are already installed.
)

set TF_ENABLE_ONEDNN_OPTS=0
set TF_CPP_MIN_LOG_LEVEL=2
set PORT=5000

echo [4/4] Starting Flask API and Web Application at http://127.0.0.1:5000 ...
echo.
echo   Guest Access: Click "Continue as Guest" (displays as Mohammad Tashfeen)
echo   To stop: Press Ctrl+C in this window or run STOP_APPLICATION.bat
echo ============================================================================
echo.

start "" "http://127.0.0.1:5000"
python backend\app.py
pause
