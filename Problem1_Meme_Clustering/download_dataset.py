"""
Script to download dataset from Kaggle using Kaggle API

Prerequisites:
1. Install kaggle: pip install kaggle
2. Setup Kaggle API credentials:
   - Go to https://www.kaggle.com/settings
   - Click "Create New API Token"
   - Place kaggle.json in ~/.kaggle/ (Linux/Mac) or C:\\Users\\<username>\\.kaggle\\ (Windows)

Usage:
    python download_dataset.py
"""

import os
import sys

def download_dataset():
    """Download dataset from Kaggle competition"""
    
    # Check if kaggle is installed
    try:
        import kaggle
        print("✓ Kaggle API found")
    except ImportError:
        print("✗ Kaggle API not installed")
        print("  Install it using: pip install kaggle")
        return False
    
    # Competition name (update this based on which competition you choose)
    competitions = [
        "meme-context-clustering",
        "datasprint"
    ]
    
    print("\nAvailable competitions:")
    for i, comp in enumerate(competitions, 1):
        print(f"{i}. {comp}")
    
    choice = input("\nEnter competition number (1 or 2): ").strip()
    
    if choice == "1":
        competition = competitions[0]
    elif choice == "2":
        competition = competitions[1]
    else:
        print("Invalid choice")
        return False
    
    print(f"\nDownloading dataset from: {competition}")
    
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    
    try:
        # Download competition files
        print("Downloading files...")
        os.system(f"kaggle competitions download -c {competition} -p data/")
        
        # Unzip if needed
        print("\nExtracting files...")
        import zipfile
        
        zip_files = [f for f in os.listdir("data") if f.endswith(".zip")]
        for zip_file in zip_files:
            zip_path = os.path.join("data", zip_file)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall("data")
            os.remove(zip_path)
            print(f"✓ Extracted {zip_file}")
        
        print("\n✓ Dataset downloaded successfully!")
        print("\nFiles in data folder:")
        for file in os.listdir("data"):
            print(f"  - {file}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading dataset: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you've accepted the competition rules on Kaggle")
        print("2. Verify your Kaggle API credentials are set up correctly")
        print("3. Check your internet connection")
        return False

if __name__ == "__main__":
    print("="*60)
    print("DataSprint 2026 - Dataset Downloader")
    print("="*60)
    
    success = download_dataset()
    
    if success:
        print("\n" + "="*60)
        print("Next steps:")
        print("1. Run the Jupyter notebook: jupyter notebook notebooks/meme_clustering_solution.ipynb")
        print("2. Or run the Python script: python notebooks/clustering_script.py")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("Please download the dataset manually:")
        print("1. Go to the Kaggle competition page")
        print("2. Accept the rules")
        print("3. Download the dataset")
        print("4. Extract files to the 'data/' folder")
        print("="*60)
