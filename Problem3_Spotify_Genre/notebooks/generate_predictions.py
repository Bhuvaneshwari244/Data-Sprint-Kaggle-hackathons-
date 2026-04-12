"""
Quick script to generate predictions from trained model
"""
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder, RobustScaler
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
test_data = pd.read_csv('../data/test.csv')

print("Loading model...")
with open('../models/spotify_genre_model.pkl', 'rb') as f:
    artifacts = pickle.load(f)

model = artifacts['model']
scaler = artifacts['scaler']
le = artifacts['label_encoder']

print("Preprocessing...")
def engineer_features(df):
    df_new = df.copy()
    numeric_cols = df_new.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if 'id' not in col.lower()]
    
    if len(numeric_cols) >= 2:
        df_new['energy_valence'] = df_new.get('energy', 0) * df_new.get('valence', 0)
        df_new['danceability_energy'] = df_new.get('danceability', 0) * df_new.get('energy', 0)
        df_new['acousticness_instrumentalness'] = df_new.get('acousticness', 0) * df_new.get('instrumentalness', 0)
    return df_new

test_eng = engineer_features(test_data)
id_cols = [col for col in test_eng.columns if 'id' in col.lower()]
test_ids = test_eng[id_cols[0]] if id_cols else range(len(test_eng))

X_test = test_eng.select_dtypes(include=[np.number])
X_test = X_test.fillna(X_test.median())
X_test_scaled = scaler.transform(X_test)

print("Generating predictions...")
test_pred = model.predict(X_test_scaled)
test_pred_labels = le.inverse_transform(test_pred)

print("Saving...")
import csv
with open('../outputs/submission.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['id', 'genre'])
    for i, genre in zip(test_ids, test_pred_labels):
        writer.writerow([i, genre])

print("✓ Done! submission.csv saved")
