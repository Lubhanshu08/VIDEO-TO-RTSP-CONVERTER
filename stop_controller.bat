@echo off
title Stop ANPR RTSP Server & Controller
set "APP_DIR=%~dp0"
echo Stopping RTSP Controller, MediaMTX, and FFmpeg processes...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=$env:APP_DIR.TrimEnd('\'); $sf=Join-Path $d '.controller_state.json'; $pids=New-Object System.Collections.Generic.HashSet[int]; if(Test-Path $sf){try{$s=Get-Content $sf -Raw|ConvertFrom-Json; foreach($k in @('pid','mediamtx_pid','ffmpeg_pid')){if($s.$k){[void]$pids.Add([int]$s.$k)}}}catch{}}; Get-Process -Name mediamtx -ErrorAction SilentlyContinue|Where-Object{$_.Path -and $_.Path.StartsWith($d,[System.StringComparison]::OrdinalIgnoreCase)}|ForEach-Object{[void]$pids.Add($_.Id)}; try{$ps=Get-CimInstance Win32_Process -ErrorAction Stop; foreach($p in $ps){if($p.CommandLine -and $p.CommandLine -like '*stream_controller.py*'){[void]$pids.Add([int]$p.ProcessId)}}; foreach($p in $ps){if($p.Name -eq 'ffmpeg.exe' -and ($pids.Contains([int]$p.ParentProcessId) -or ($p.CommandLine -and $p.CommandLine -like '*rtsp://localhost:*/live*'))){[void]$pids.Add([int]$p.ProcessId)}}}catch{}; foreach($id in $pids){Stop-Process -Id $id -Force -ErrorAction SilentlyContinue}; Remove-Item $sf -Force -ErrorAction SilentlyContinue"
echo RTSP Server and Controller stopped.
pause
