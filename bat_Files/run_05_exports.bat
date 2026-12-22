@echo off
REM Starts all Earth Engine export tasks (they run on Google's servers, results go to Drive/LPVIS_exports).
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
set LOG=..\Results\reports\step_05_log.txt
echo Started %date% %time% > "%LOG%"
echo [1/5] DHS cluster buffers, survey years 2017-2018 >> "%LOG%"
"%PY%" scripts\05_gee_export.py --what embeddings classic --targets dhs --years 2017 2018 >> "%LOG%" 2>&1
echo [2/5] Lahore grid, embeddings + classic, 2017-2024 >> "%LOG%"
"%PY%" scripts\05_gee_export.py --what embeddings classic --targets grid >> "%LOG%" 2>&1
echo [3/5] Lahore grid, summer land surface temperature >> "%LOG%"
"%PY%" scripts\05_gee_export.py --what lst >> "%LOG%" 2>&1
echo [4/5] Pakistan districts, building-weighted features 2019 (PSLM year) >> "%LOG%"
"%PY%" scripts\05_gee_export.py --what districts --years 2019 >> "%LOG%" 2>&1
echo [5/5] Task status >> "%LOG%"
"%PY%" scripts\05_gee_export.py --status >> "%LOG%" 2>&1
echo Finished %date% %time% >> "%LOG%"
type "%LOG%"
pause
