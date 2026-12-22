@echo off
REM Checks the lpvis environment: imports + unit tests. Log: ..\Results\reports\check_env_log.txt
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
set LOG=..\Results\reports\check_env_log.txt
echo Started %date% %time% > "%LOG%"
"%PY%" -c "import numpy as np; np.corrcoef([1,2,3],[2,4,7]); import geopandas, shapely, pyproj, pyogrio, sklearn, xgboost, ee, geemap, osmnx, quantile_forest; print('ALL IMPORTS OK  geopandas', geopandas.__version__, ' GDAL_DATA', __import__('os').environ.get('GDAL_DATA'))" >> "%LOG%" 2>&1
"%PY%" -m pytest -q tests >> "%LOG%" 2>&1
echo Exit code %errorlevel% >> "%LOG%"
echo Finished %date% %time% >> "%LOG%"
type "%LOG%"
pause
