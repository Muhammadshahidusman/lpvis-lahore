@echo off
REM Runs step 00 (Lahore OSM extraction) with ArcGIS Pro's built-in Python.
REM Output: ..\Dataset\OSM\lahore_osm_<date>.gpkg   Log: ..\Results\reports\osm_run_log.txt
cd /d "%~dp0.."
if not exist "..\Results\reports" mkdir "..\Results\reports"
set PROPY="C:\Program Files\ArcGIS\Pro\bin\Python\Scripts\propy.bat"
echo Running OSM extraction with ArcGIS Pro Python... (5-15 minutes)
echo Started %date% %time% > "..\Results\reports\osm_run_log.txt"
call %PROPY% scripts\00_download_osm.py --gpkg "..\Dataset\pakistan-261008-free.gpkg\pakistan.gpkg" >> "..\Results\reports\osm_run_log.txt" 2>&1
echo Exit code %errorlevel% >> "..\Results\reports\osm_run_log.txt"
echo Finished %date% %time% >> "..\Results\reports\osm_run_log.txt"
type "..\Results\reports\osm_run_log.txt"
echo.
echo Done. You can close this window.
pause
