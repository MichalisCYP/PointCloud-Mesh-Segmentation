@echo off
rem Segmentation web service (CyI internal). Open http://127.0.0.1:8000 ; token in data\service\token.txt
rem Settings: set SEGKIT_HOST / SEGKIT_PORT / SEGKIT_TOKEN / SEGKIT_MAX_UPLOAD_GB / SEGKIT_KEEP_DAYS before running.
rem SEGKIT_HOST defaults to loopback; set 0.0.0.0 only when LAN access is intentional.
rem Stop it (Ctrl+C) before an overnight fine-tune: both need the GPU.
cd /d "%~dp0.."
if "%SEGKIT_HOST%"=="" set "SEGKIT_HOST=127.0.0.1"
if "%SEGKIT_PORT%"=="" set "SEGKIT_PORT=8000"
".venv-utonia\Scripts\python.exe" -m service.launch
