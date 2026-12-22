@echo off
REM One-off: adds openpyxl (Excel writer) to the lpvis environment, then runs step 16 again.
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
set LOG=..\Results\reports\install_openpyxl_log.txt
"%PY%" -m pip install openpyxl > "%LOG%" 2>&1
"%PY%" -c "import openpyxl; print('openpyxl', openpyxl.__version__, 'OK')" >> "%LOG%" 2>&1
type "%LOG%"
call "%~dp0run_step.bat" 16
