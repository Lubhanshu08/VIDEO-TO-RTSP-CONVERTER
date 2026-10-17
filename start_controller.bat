@echo off
title ANPR RTSP Stream Controller
cd /d "%~dp0"
echo ========================================================
echo   ANPR RTSP Stream Controller with Live Control Panel
echo ========================================================
echo.
echo Starting RTSP Server and Web Controller...
echo Web Dashboard: http://localhost:5000
echo RTSP Stream:   rtsp://localhost:8554/live
echo.
python stream_controller.py
pause
