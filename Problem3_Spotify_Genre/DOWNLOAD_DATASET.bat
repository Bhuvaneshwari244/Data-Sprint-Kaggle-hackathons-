@echo off
echo ============================================================
echo Spotify Genre Classification - Dataset Download
echo ============================================================
echo.

echo Checking for Kaggle API...
python -c "import kaggle" 2>nul
if %errorlevel% neq 0 (
    echo Kaggle API not found. Installing...
    pip install kaggle
)

echo.
echo ============================================================
echo IMPORTANT: Kaggle API Setup Required
echo ============================================================
echo.
echo 1. Go to: https://www.kaggle.com/settings
echo 2. Scroll to "API" section
echo 3. Click "Create New API Token"
echo 4. Save kaggle.json to: C:\Users\%USERNAME%\.kaggle\
echo.
echo Press any key once you've set up your API token...
pause >nul

echo.
echo Downloading dataset...
cd data
kaggle competitions download -c spotify-track-genre-classification-challenge

echo.
echo Extracting files...
tar -xf spotify-track-genre-classification-challenge.zip 2>nul
if %errorlevel% neq 0 (
    echo Using Python to extract...
    python -c "import zipfile; zipfile.ZipFile('spotify-track-genre-classification-challenge.zip').extractall('.')"
)

echo.
echo ============================================================
echo Download Complete!
echo ============================================================
echo.
echo Files are in: Problem3_Spotify_Genre\data\
echo.
echo Next step: Run the solution
echo   cd notebooks
echo   python spotify_genre_classification.py
echo.
pause
