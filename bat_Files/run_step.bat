@echo off
REM Runs one pipeline step with the lpvis environment and logs everything it prints.
REM Usage: double-click run_01.bat etc., or from cmd:  run_step.bat 01
cd /d "%~dp0.."
set STEP=%1
if "%STEP%"=="" set /p STEP=Step number (e.g. 01):
call "%~dp0env_activate.bat"
if not exist "%PY%" (
  echo The lpvis environment is missing. Run setup_env.bat first.
  pause
  exit /b 1
)
if not exist "..\Results\reports" mkdir "..\Results\reports"
set LOG=..\Results\reports\step_%STEP%_log.txt
for %%f in (scripts\%STEP%_*.py) do set SCRIPT=%%f
echo Running %SCRIPT% ...
echo Started %date% %time% : %SCRIPT% %2 %3 %4 > "%LOG%"
"%PY%" %SCRIPT% %2 %3 %4 >> "%LOG%" 2>&1
echo Exit code %errorlevel% >> "%LOG%"
echo Finished %date% %time% >> "%LOG%"
type "%LOG%"
echo.
pause
