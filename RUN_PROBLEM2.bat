@echo off
echo ============================================================
echo DATASPRINT 2026 - PROBLEM 2 EXECUTION
echo ============================================================
echo.

cd Problem2_BrainTumor

echo [1/3] Checking dataset...
if not exist "data\" (
    echo ERROR: Data folder not found!
    echo.
    echo Please download dataset first:
    echo 1. Go to: https://www.kaggle.com/competitions/datasprint
    echo 2. Download the dataset
    echo 3. Extract to Problem2_BrainTumor\data\
    echo.
    echo OR run: py download_data.py
    pause
    exit
)

echo [2/3] Checking for data files...
dir data

echo.
echo [3/3] Running Deep Learning CNN solution...
py notebooks\brain_tumor_cnn.py

echo.
echo ============================================================
echo EXECUTION COMPLETE!
echo ============================================================
echo.
echo Check outputs:
echo - outputs\predictions.csv
echo - outputs\confusion_matrix.png
echo - outputs\training_history.png
echo - models\brain_tumor_model.h5
echo - models\artifacts.pkl
echo.
pause
