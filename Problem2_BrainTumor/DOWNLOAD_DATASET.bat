@echo off
echo ============================================================
echo PROBLEM 2 - DATASPRINT DATASET DOWNLOAD
echo ============================================================
echo.

cd Problem2_BrainTumor

echo Attempting to download dataset...
py download_data.py

echo.
echo ============================================================
echo.
echo If download failed, please:
echo 1. Go to: https://www.kaggle.com/competitions/datasprint
echo 2. Join the competition
echo 3. Download the dataset
echo 4. Extract files to Problem2_BrainTumor/data/
echo.
echo ============================================================
pause
