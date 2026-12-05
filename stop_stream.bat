@echo off
title Stop ANPR RTSP Server
set "APP_DIR=%~dp0"
echo Stopping MediaMTX and streaming FFmpeg instances...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=$env:APP_DIR.TrimEnd('\'); $sf=Join-Path $d '.controller_state.json'; $pids=New-Object System.Collections.Generic.HashSet[int]; if(Test-Path $sf){try{$s=Get-Content $sf -Raw|ConvertFrom-Json; foreach($k in @('mediamtx_pid','ffmpeg_pid')){if($s.$k){[void]$pids.Add([int]$s.$k)}}}catch{}}; Get-Process -Name mediamtx -ErrorAction SilentlyContinue|Where-Object{$_.Path -and $_.Path.StartsWith($d,[System.StringComparison]::OrdinalIgnoreCase)}|ForEach-Object{[void]$pids.Add($_.Id)}; try{Get-CimInstance Win32_Process -ErrorAction Stop|Where-Object{$_.Name -eq 'ffmpeg.exe' -and $_.CommandLine -like '*rtsp://localhost:*/live*'}|ForEach-Object{[void]$pids.Add([int]$_.ProcessId)}}catch{}; foreach($id in $pids){Stop-Process -Id $id -Force -ErrorAction SilentlyContinue}"
echo RTSP Server stopped.
pause
