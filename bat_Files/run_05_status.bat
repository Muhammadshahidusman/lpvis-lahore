@echo off
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
set LOG=..\Results\reports\step_05_status.txt
echo Checked %date% %time% > "%LOG%"
"%PY%" scripts\05_gee_export.py --status >> "%LOG%" 2>&1
type "%LOG%"
pause
