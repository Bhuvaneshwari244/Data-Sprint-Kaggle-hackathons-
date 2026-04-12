@echo off
echo ============================================================
echo BRAIN TUMOR DATASET DOWNLOAD
echo ============================================================
echo.

cd Problem2_BrainTumor

echo Running download script...
py download_data.py

echo.
echo ============================================================
echo.
echo If download succeeded, run the solution with:
echo     RUN_PROBLEM2.bat
echo.
pause
