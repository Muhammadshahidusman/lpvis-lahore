@echo off
REM Starts the LPVIS API + web map on this PC (no database needed). Keep this window open while you use it.
REM Map: http://localhost:8000     Interactive API docs: http://localhost:8000/docs     Close the window to stop.
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
start "" http://localhost:8000
"%PY%" -m uvicorn api.app.main:app --host 127.0.0.1 --port 8000
pause
