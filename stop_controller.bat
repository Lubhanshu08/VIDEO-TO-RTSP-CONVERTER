@echo off
title Stop ANPR RTSP Server & Controller
echo Stopping RTSP Controller, MediaMTX, and FFmpeg processes...
taskkill /f /im mediamtx.exe >nul 2>&1
taskkill /f /im ffmpeg.exe >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| find ":5000" ^| find "LISTENING"') do (
    taskkill /f /pid %%a >nul 2>&1
)
echo RTSP Server and Controller stopped.
pause
