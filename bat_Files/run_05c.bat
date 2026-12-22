@echo off
REM Option B: building-footprint morphology from Open Buildings v3 (pre-registered experiment).
REM Runs a 3-polygon test, then starts both Earth Engine exports. "run_05c.bat --status" shows progress.
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
if not exist "..\Results\reports" mkdir "..\Results\reports"
set LOG=..\Results\reports\step_05c_log.txt
echo Started %date% %time% > "%LOG%"
if "%1"=="--status" (
  "%PY%" scripts\05c_building_morphology.py --status >> "%LOG%" 2>&1
) else (
  "%PY%" scripts\05c_building_morphology.py --test >> "%LOG%" 2>&1
  if not errorlevel 1 "%PY%" scripts\05c_building_morphology.py >> "%LOG%" 2>&1
)
echo Exit code %errorlevel% >> "%LOG%"
echo Finished %date% %time% >> "%LOG%"
type "%LOG%"
timeout /t 60
