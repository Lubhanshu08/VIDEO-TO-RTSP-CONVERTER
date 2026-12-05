@echo off
title ANPR RTSP Stream Controller
cd /d "%~dp0"
echo ========================================================
echo   ANPR RTSP Stream Controller with Live Control Panel
echo ========================================================
echo.
echo Starting RTSP Server and Web Controller...
echo (Default ports: Web 5000, RTSP 8554; switches automatically if busy)
echo.
python stream_controller.py %*
pause
