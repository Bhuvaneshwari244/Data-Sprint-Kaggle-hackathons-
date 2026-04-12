"""
Download Spotify Genre Classification Dataset from Kaggle
"""

import os
import sys
import zipfile

print("="*70)
print("Spotify Genre Classification - Dataset Download")
print("="*70)

# Check if kaggle is installed
try:
    import kaggle
    kaggle_installed = True
    print("\n✓ Kaggle API detected!")
except ImportError:
    kaggle_installed = False
    print("\n⚠ Kaggle API not installed")
    print("\nInstalling Kaggle API...")
    os.system("pip install kaggle")
    try:
        import kaggle
        kaggle_installed = True
        print("✓ Kaggle API installed successfully!")
    except:
        kaggle_installed = False

if kaggle_installed:
    print("\n" + "="*70)
    print("KAGGLE API SETUP")
    print("="*70)
    print("\nBefore downloading, ensure you have:")
    print("1. Kaggle account")
    print("2. Joined the competition: https://www.kaggle.com/competitions/spotify-track-genre-classification-challenge")
    print("3. API token setup:")
    print("   - Go to: https://www.kaggle.com/settings")
    print("   - Click 'Create New API Token'")
    print("Install with: pip install kaggle")
