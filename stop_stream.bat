@echo off
title Stop ANPR RTSP Server
echo Stopping MediaMTX and streaming FFmpeg instances...
taskkill /f /im mediamtx.exe >nul 2>&1
taskkill /f /im ffmpeg.exe >nul 2>&1
echo RTSP Server stopped.
pause
