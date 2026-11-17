@echo off
rem Segmentation web service (CyI internal). Open http://localhost:8000 ; token in data\service\token.txt
rem Settings: set SEGKIT_TOKEN / SEGKIT_MAX_UPLOAD_GB / SEGKIT_KEEP_DAYS / SEGKIT_PORT before running.
rem Stop it (Ctrl+C) before an overnight fine-tune: both need the GPU.
cd /d "%~dp0.."
if "%SEGKIT_PORT%"=="" set SEGKIT_PORT=8000
".venv-utonia\Scripts\python.exe" -m uvicorn service.app:app --host 0.0.0.0 --port %SEGKIT_PORT% --timeout-keep-alive 600
