@echo off
setlocal
cd /d "%~dp0"
set "PY=D:\anaconda\envs\unet\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -u "tools\unified_review\server.py" --open
if errorlevel 1 pause
