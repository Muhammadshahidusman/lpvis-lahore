@echo off
REM Builds the "lpvis" Python environment with the conda that ships with ArcGIS Pro.
REM Needs internet. Takes 10-20 minutes. Log: ..\Results\reports\setup_env_log.txt
cd /d "%~dp0.."
if not exist "..\Results\reports" mkdir "..\Results\reports"
set LOG=..\Results\reports\setup_env_log.txt
set CONDA="C:\Program Files\ArcGIS\Pro\bin\Python\Scripts\conda.exe"
set PREFIX=%LOCALAPPDATA%\ESRI\conda\envs\lpvis
echo Started %date% %time% > "%LOG%"
echo Environment folder: %PREFIX% >> "%LOG%"
echo Building the lpvis environment (10-20 minutes, please keep this window open)...
if exist "%PREFIX%\python.exe" (
  echo Environment exists, updating it >> "%LOG%"
  call %CONDA% env update -p "%PREFIX%" -f environment.yml >> "%LOG%" 2>&1
) else (
  call %CONDA% env create -p "%PREFIX%" -f environment.yml >> "%LOG%" 2>&1
)
echo Conda exit code %errorlevel% >> "%LOG%"
call "%~dp0env_activate.bat"
echo ---- import check ---- >> "%LOG%"
"%PREFIX%\python.exe" -c "import geopandas, shapely, pyproj, pyogrio, sklearn, xgboost, ee, geemap, osmnx, quantile_forest; print('ALL IMPORTS OK', geopandas.__version__, shapely.__version__)" >> "%LOG%" 2>&1
echo ---- unit tests ---- >> "%LOG%"
"%PREFIX%\python.exe" -m pytest -q tests >> "%LOG%" 2>&1
echo Finished %date% %time% >> "%LOG%"
type "%LOG%" | more
echo.
echo Done. You can close this window.
pause
