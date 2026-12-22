@echo off
setlocal enabledelayedexpansion
REM Re-runs 07 features, 09 models, 10 uncertainty, 11 grid, 13 validation, 14 poverty x heat, 15 web,
REM 16 results export, 17 thesis figures. One log per step in ..\Results\reports\.
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
if not exist "..\Results\reports" mkdir "..\Results\reports"
set SUM=..\Results\reports\refresh_07_17_log.txt
echo Started %date% %time% > "%SUM%"
for %%S in (07 09 10 11 13 14 15) do (
  for %%f in (scripts\%%S_*.py) do (
    echo Running %%f ...
    echo Started %date% %time% : %%f > "..\Results\reports\step_%%S_log.txt"
    "%PY%" %%f >> "..\Results\reports\step_%%S_log.txt" 2>&1
    echo step %%S exit code !errorlevel! >> "%SUM%"
  )
)
echo Started %date% %time% : 16 --results-only > "..\Results\reports\step_16_log.txt"
"%PY%" scripts\16_export_formats.py --results-only >> "..\Results\reports\step_16_log.txt" 2>&1
echo step 16 exit code !errorlevel! >> "%SUM%"
echo Started %date% %time% : 17 > "..\Results\reports\step_17_log.txt"
"%PY%" scripts\17_thesis_figures.py >> "..\Results\reports\step_17_log.txt" 2>&1
echo step 17 exit code !errorlevel! >> "%SUM%"
echo Finished %date% %time% >> "%SUM%"
type "%SUM%"
echo Done. This window closes in 2 minutes.
timeout /t 120
