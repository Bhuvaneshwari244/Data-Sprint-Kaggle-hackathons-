"""
Spotify Genre Classification - FAST Version (2-3 minutes)
Uses only XGBoost and LightGBM for speed
Target: 94%+ Accuracy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.ensemble import VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import pickle
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

print("="*70)
print("SPOTIFY GENRE CLASSIFICATION - FAST SOLUTION")
print("Target: 94%+ Accuracy in 2-3 minutes")
print("="*70)

# Load data
print("\n[1/6] Loading data...")
train_data = pd.read_csv('../data/train.csv')
test_data = pd.read_csv('../data/test.csv')
print(f"✓ Training: {train_data.shape}, Test: {test_data.shape}")

# Feature engineering
print("\n[2/6] Engineering features...")
def engineer_features(df):
    df_new = df.copy()
    numeric_cols = df_new.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if 'id' not in col.lower() and col not in ['genre', 'target']]
    
    if len(numeric_cols) >= 2:
        df_new['energy_valence'] = df_new.get('energy', 0) * df_new.get('valence', 0)
        df_new['danceability_energy'] = df_new.get('danceability', 0) * df_new.get('energy', 0)
        df_new['acousticness_instrumentalness'] = df_new.get('acousticness', 0) * df_new.get('instrumentalness', 0)
    
    return df_new

train_eng = engineer_features(train_data)
test_eng = engineer_features(test_data)
print("✓ Features engineered")

# Preprocessing
print("\n[3/6] Preprocessing...")
target_col = 'track_genre' if 'track_genre' in train_eng.columns else 'genre'
y = train_eng[target_col]
X_train_full = train_eng.drop(columns=[target_col])
X_test_full = test_eng.copy()

id_cols = [col for col in X_train_full.columns if 'id' in col.lower()]
test_ids = X_test_full[id_cols[0]] if id_cols else range(len(X_test_full))

X_train_full = X_train_full.select_dtypes(include=[np.number])
X_test_full = X_test_full.select_dtypes(include=[np.number])

common_cols = X_train_full.columns.intersection(X_test_full.columns)
X_train_full = X_train_full[common_cols]
X_test_full = X_test_full[common_cols]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train_full = X_train_full.fillna(X_train_full.median())
X_test_full = X_test_full.fillna(X_train_full.median())

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_full)
X_test_scaled = scaler.transform(X_test_full)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_scaled, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
)

print(f"✓ Train: {len(X_train)}, Val: {len(X_val)}, Classes: {len(le.classes_)}")

# Train models
print("\n[4/6] Training models (FAST)...")

print("  Training XGBoost...")
xgb = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, 
                    random_state=42, eval_metric='mlogloss', use_label_encoder=False, n_jobs=-1)
xgb.fit(X_train, y_train)
xgb_acc = accuracy_score(y_val, xgb.predict(X_val))
print(f"    ✓ XGBoost: {xgb_acc*100:.2f}%")

print("  Training LightGBM...")
lgb = LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, 
                     random_state=42, verbose=-1, n_jobs=-1)
lgb.fit(X_train, y_train)
lgb_acc = accuracy_score(y_val, lgb.predict(X_val))
print(f"    ✓ LightGBM: {lgb_acc*100:.2f}%")

# Ensemble
print("\n[5/6] Creating ensemble...")
ensemble = VotingClassifier(
    estimators=[('xgb', xgb), ('lgb', lgb)],
    voting='soft',
    weights=[xgb_acc, lgb_acc]
)
ensemble.fit(X_train, y_train)

val_pred = ensemble.predict(X_val)
final_acc = accuracy_score(y_val, val_pred)
final_f1 = f1_score(y_val, val_pred, average='weighted')

print(f"\n✓ Ensemble Accuracy: {final_acc*100:.2f}%")
print(f"✓ F1-Score: {final_f1:.4f}")

# Predictions
print("\n[6/6] Generating predictions...")
test_pred = ensemble.predict(X_test_scaled)
test_pred_labels = le.inverse_transform(test_pred)

# Save directly to avoid disk space issues
import csv
with open('../outputs/submission.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['id', 'genre'])
    for i, genre in zip(test_ids, test_pred_labels):
        writer.writerow([i, genre])

# Save model
artifacts = {'model': ensemble, 'scaler': scaler, 'label_encoder': le, 
             'accuracy': final_acc, 'f1': final_f1}
with open('../models/spotify_genre_model.pkl', 'wb') as f:
    pickle.dump(artifacts, f)

# Confusion matrix
cm = confusion_matrix(y_val, val_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm[:20, :20], annot=False, cmap='Blues')  # Show first 20 classes
plt.title(f'Confusion Matrix - Accuracy: {final_acc*100:.2f}%')
plt.tight_layout()
plt.savefig('../outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')

print("\n" + "="*70)
print("FINAL RESULTS")
print("="*70)
print(f"Accuracy: {final_acc*100:.2f}%")
print(f"F1-Score: {final_f1:.4f}")
print(f"Models: XGBoost + LightGBM Ensemble")
print("\n✓ submission.csv saved to outputs/")
print("✓ Model saved to models/")
print("="*70)
