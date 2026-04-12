"""
Download dataset for Problem 2 - Brain Tumor Competition
Run: py download_data.py
"""

import os
import sys

print("="*60)
print("BRAIN TUMOR DATASET DOWNLOAD")
print("="*60)

competition = "datasprint"
data_dir = "data"

# Create data directory
os.makedirs(data_dir, exist_ok=True)

print(f"\nCompetition: {competition}")
print(f"Target folder: {data_dir}/")
print("\n" + "="*60)

# Try using Kaggle Python API
print("\nUsing Kaggle Python API...")

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    
    print("✓ Kaggle API found")
    print("Authenticating...")
    
    api = KaggleApi()
    api.authenticate()
    
    print("✓ Authenticated")
    print(f"\nDownloading dataset from competition: {competition}")
    print("This may take a few minutes...")
    
    # Download competition files
    api.competition_download_files(competition, path=data_dir)
    
    print("✓ Download complete!")
    
    # Extract files
    print("\nExtracting files...")
    import zipfile
    for file in os.listdir(data_dir):
        if file.endswith('.zip'):
            zip_path = os.path.join(data_dir, file)
            print(f"  Extracting {file}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
            os.remove(zip_path)
            print(f"  ✓ Extracted {file}")
    
    print("\n" + "="*60)
    print("✓ DATASET READY!")
    print("="*60)
    print(f"\nFiles in {data_dir}/:")
    for item in os.listdir(data_dir):
        item_path = os.path.join(data_dir, item)
        if os.path.isdir(item_path):
            print(f"  📁 {item}/")
        else:
            size = os.path.getsize(item_path) / (1024*1024)
            print(f"  📄 {item} ({size:.2f} MB)")
    
    print("\n✓ Ready to run the solution!")
    print("  Run: py notebooks/brain_tumor_cnn.py")
    print("="*60)
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    print("\n" + "="*60)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("="*60)
    print("\nSetup Kaggle API:")
    print("  1. Go to: https://www.kaggle.com/settings")
    print("  2. Scroll to 'API' section")
    print("  3. Click 'Create New API Token'")
    print("  4. Save kaggle.json to: C:\\Users\\bhuva\\.kaggle\\")
    print("\nThen run this script again: py download_data.py")
    print("\nOR Manual Download:")
    print("  1. Go to: https://www.kaggle.com/competitions/datasprint/data")
    print("  2. Click 'Download All'")
    print("  3. Extract files to: Problem2_BrainTumor/data/")
    print("\n" + "="*60)
