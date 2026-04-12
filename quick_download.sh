#!/bin/bash
# Quick dataset download script for DataSprint 2026

echo "=========================================="
echo "DataSprint 2026 - Dataset Downloader"
echo "=========================================="

# Check if kaggle is installed
if ! command -v kaggle &> /dev/null
then
    echo "Installing Kaggle API..."
    pip install kaggle
fi

echo ""
echo "Available competitions:"
echo "1. meme-context-clustering"
echo "2. datasprint"
echo ""
read -p "Enter competition number (1 or 2): " choice

if [ "$choice" = "1" ]; then
    COMPETITION="meme-context-clustering"
elif [ "$choice" = "2" ]; then
    COMPETITION="datasprint"
else
    echo "Invalid choice"
    exit 1
fi

echo ""
echo "Downloading from: $COMPETITION"
echo ""

# Create data directory
mkdir -p data

# Download dataset
kaggle competitions download -c $COMPETITION -p data/

# Unzip files
echo ""
echo "Extracting files..."
cd data
unzip -o "*.zip"
rm *.zip
cd ..

echo ""
echo "✓ Dataset downloaded successfully!"
echo ""
echo "Files in data folder:"
ls -la data/
echo ""
echo "=========================================="
echo "Next: Run the notebook or Python script"
echo "=========================================="
