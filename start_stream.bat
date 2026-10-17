@echo off
title ANPR RTSP Server
echo ===================================================
echo Starting RTSP Server for ANPR Video Stream...
echo Stream URL (Local):    rtsp://localhost:8554/live
echo Stream URL (Network):  rtsp://192.168.1.101:8554/live
echo Web Browser View:      http://localhost:8889/live
echo ===================================================
cd /d "%~dp0"
mediamtx.exe mediamtx.yml
pause
