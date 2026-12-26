@echo off
setlocal
cd /d "%~dp0..\.."
set "PY=D:\anaconda\envs\unet\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -u "experiments\ext_val15_prep_20261226\annotator_server.py" --open
if errorlevel 1 pause
