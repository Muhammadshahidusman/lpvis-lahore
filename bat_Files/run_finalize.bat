@echo off
setlocal enabledelayedexpansion
REM One-click finalisation (22 Oct 2026). Safe to re-run.
REM   1. runs the unit tests
REM   2. rebuilds every product: 13 (validation legs, V4 = each district held out), 14 (audit baseline),
REM      31 (final layer), 33 (RQ1 feature groups), 15 (web map), 16 (exports), 17 (thesis figures),
REM      20 (cross-check tables), 19 (API test), 30 (review checks), 24 (paper material), 34 (thesis tables),
REM      36 (all thesis maps, graphs and tables in Results\Thesis_Figures)
REM No model is refitted. Steps 09-12 and 25-29 are NOT re-run.
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
if not exist "%PY%" (
  echo The lpvis environment is missing. Run setup_env.bat first.
  pause
  exit /b 1
)
if not exist "..\Results\reports" mkdir "..\Results\reports"
set SUM=..\Results\reports\finalize_log.txt
set T=14
echo LPVIS finalize started %date% %time% > "%SUM%"

echo [1/%T%] Unit tests ...
"%PY%" tests\test_core.py > "..\Results\reports\unit_tests_log.txt" 2>&1
echo unit tests          exit code !errorlevel! >> "%SUM%"

set N=1
for %%S in (13 14 31 33 15 16 17 20 19 30 24 34 36) do (
  set /a N+=1
  for %%f in (scripts\%%S_*.py) do (
    set ARGS=
    if "%%S"=="16" set ARGS=--results-only
    echo [!N!/%T%] Running %%f !ARGS! ...
    echo Started %date% !time! : %%f !ARGS! > "..\Results\reports\step_%%S_log.txt"
    "%PY%" %%f !ARGS! >> "..\Results\reports\step_%%S_log.txt" 2>&1
    echo step %%S              exit code !errorlevel! >> "%SUM%"
  )
)
echo Finished %date% %time% >> "%SUM%"
echo.
type "%SUM%"
echo.
echo Every exit code should be 0. Logs: ..\Results\reports\  (finalize_log.txt and step_XX_log.txt)
echo This window closes in 5 minutes.
timeout /t 300
