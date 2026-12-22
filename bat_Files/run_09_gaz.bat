@echo off
REM Sensitivity run: adds gazetteer-located (GAZ) DHS clusters to training. Writes *_with_gaz.csv; the main model is untouched.
call "%~dp0run_step.bat" 09 --include-gaz
