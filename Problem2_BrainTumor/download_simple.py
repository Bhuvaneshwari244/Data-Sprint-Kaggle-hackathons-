import os
os.environ['KAGGLE_USERNAME'] = 'bhuvaneshwaritsms010'
os.environ['KAGGLE_KEY'] = 'KGAT_a1e0d9826934f24d4fabd9b8c7072f8a'

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

print("Downloading datasprint competition...")
api.competition_download_files('datasprint', path='data')

print("Extracting files...")
import zipfile
for file in os.listdir('data'):
    if file.endswith('.zip'):
        with zipfile.ZipFile(f'data/{file}', 'r') as zip_ref:
            zip_ref.extractall('data')
        os.remove(f'data/{file}')

print("✓ Done!")
print("\nFiles downloaded:")
for item in os.listdir('data'):
    print(f"  - {item}")
