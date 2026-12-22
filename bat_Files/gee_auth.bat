@echo off
REM One-time Earth Engine sign-in. A browser opens: log in with the Google account that owns
REM project ee-shahidusmaninfo and click Allow. Your credentials stay on this PC.
cd /d "%~dp0.."
call "%~dp0env_activate.bat"
echo Opening the Earth Engine sign-in page in your browser...
"%PY%" -c "import ee; ee.Authenticate()"
set LOG=..\Results\reports\gee_auth_log.txt
"%PY%" -c "import ee; ee.Initialize(project='ee-shahidusmaninfo'); print('Earth Engine connected:', ee.String('OK').getInfo()); print('Embedding images 2017-2024:', ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterDate('2017-01-01','2025-01-01').size().getInfo())" > "%LOG%" 2>&1
type "%LOG%"
pause
