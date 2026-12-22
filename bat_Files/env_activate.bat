@echo off
REM Activates the lpvis environment for this window (PATH for DLLs + GDAL/PROJ data paths).
set PREFIX=%LOCALAPPDATA%\ESRI\conda\envs\lpvis
set PATH=%PREFIX%;%PREFIX%\Library\mingw-w64\bin;%PREFIX%\Library\usr\bin;%PREFIX%\Library\bin;%PREFIX%\Scripts;%PREFIX%\bin;%PATH%
set CONDA_PREFIX=%PREFIX%
set GDAL_DATA=%PREFIX%\Library\share\gdal
set PROJ_DATA=%PREFIX%\Library\share\proj
set PROJ_LIB=%PREFIX%\Library\share\proj
if exist "%PREFIX%\etc\conda\activate.d" (
  for %%s in ("%PREFIX%\etc\conda\activate.d\*.bat") do call "%%s"
)
set PY=%PREFIX%\python.exe
