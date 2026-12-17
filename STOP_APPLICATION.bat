@echo off
title Stop AI-Powered Medical Image Analysis
echo Stopping Flask server processes bound to port 5000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5000 ^| findstr LISTENING') do (
    echo Terminating PID %%a ...
    taskkill /F /PID %%a >nul 2>&1
)
echo Done.
pause
