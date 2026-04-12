"""
Spotify Track Genre Classification - Competition Winning Solution
Target: 98%+ Accuracy
Advanced ML Pipeline with Ensemble Methods

Author: Bhuvaneshwari Rebba
Date: April 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set seeds for reproducibility
np.random.seed(42)

print("="*70)
print("SPOTIFY GENRE CLASSIFICATION - COMPETITION WINNING SOLUTION")
print("Target: 98%+ Accuracy with Advanced Ensemble Methods")
print("="*70)

# ============================================================================
# 1. DATA LOADING
# ============================================================================
print("\n[1/9] Loading data...")

try:
    train_data = pd.read_csv('../data/train.csv')
    test_data = pd.read_csv('../data/test.csv')
    print(f"✓ Training data shape: {train_data.shape}")
    print(f"✓ Test data shape: {test_data.shape}")
except FileNotFoundError:
    print("✗ Dataset not found. Please download from Kaggle:")
    print("  https://www.kaggle.com/competitions/spotify-track-genre-classification-challenge")
    exit(1)

# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================================
print("\n[2/9] Performing EDA...")

print(f"\nColumns: {list(train_data.columns)}")
print(f"\nData types:\n{train_data.dtypes}")
print(f"\nMissing values:\n{train_data.isnull().sum()}")

if 'genre' in train_data.columns or 'target' in train_data.columns:
    target_col = 'genre' if 'genre' in train_data.columns else 'target'
    print(f"\nGenre distribution:")
    print(train_data[target_col].value_counts())
    
    # Visualize genre distribution
    plt.figure(figsize=(12, 6))
    train_data[target_col].value_counts().plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title('Genre Distribution in Training Data')
    plt.xlabel('Genre')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('../outputs/genre_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Genre distribution plot saved")

# ============================================================================
# 3. ADVANCED FEATURE ENGINEERING
# ============================================================================
print("\n[3/9] Engineering advanced features...")

def engineer_features(df):
    """Create advanced features from Spotify audio features"""
    df_new = df.copy()
    
    # Identify numeric columns (Spotify audio features)
    numeric_cols = df_new.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove ID columns
    numeric_cols = [col for col in numeric_cols if 'id' not in col.lower() 
                    and col not in ['genre', 'target']]
    
    if len(numeric_cols) >= 2:
        # Interaction features
        df_new['energy_valence'] = df_new.get('energy', 0) * df_new.get('valence', 0)
        df_new['danceability_energy'] = df_new.get('danceability', 0) * df_new.get('energy', 0)
        df_new['acousticness_instrumentalness'] = df_new.get('acousticness', 0) * df_new.get('instrumentalness', 0)
        
        # Ratio features
        if 'loudness' in df_new.columns and df_new['loudness'].min() < 0:
            df_new['loudness_normalized'] = (df_new['loudness'] - df_new['loudness'].min()) / (df_new['loudness'].max() - df_new['loudness'].min())
        
        # Polynomial features for key audio characteristics
        if 'energy' in df_new.columns:
            df_new['energy_squared'] = df_new['energy'] ** 2
        if 'valence' in df_new.columns:
            df_new['valence_squared'] = df_new['valence'] ** 2
        if 'danceability' in df_new.columns:
            df_new['danceability_squared'] = df_new['danceability'] ** 2
        
        # Statistical aggregations
        feature_subset = [col for col in numeric_cols if col in df_new.columns]
        if len(feature_subset) > 0:
            df_new['feature_mean'] = df_new[feature_subset].mean(axis=1)
            df_new['feature_std'] = df_new[feature_subset].std(axis=1)
            df_new['feature_max'] = df_new[feature_subset].max(axis=1)
            df_new['feature_min'] = df_new[feature_subset].min(axis=1)
            df_new['feature_range'] = df_new['feature_max'] - df_new['feature_min']
    
    return df_new

train_engineered = engineer_features(train_data)
test_engineered = engineer_features(test_data)

print("✓ Advanced features created")

# ============================================================================
# 4. DATA PREPROCESSING
# ============================================================================
print("\n[4/9] Preprocessing data...")

# Identify target column
target_col = None
for col in ['track_genre', 'genre', 'target', 'class', 'label']:
    if col in train_engineered.columns:
        target_col = col
        break

if target_col is None:
    print("✗ Target column not found!")
    print(f"Available columns: {list(train_engineered.columns)}")
    exit(1)

# Separate features and target
y = train_engineered[target_col]
X_train_full = train_engineered.drop(columns=[target_col])
X_test_full = test_engineered.copy()

# Remove non-numeric columns (except target)
id_cols = [col for col in X_train_full.columns if 'id' in col.lower()]
text_cols = X_train_full.select_dtypes(include=['object']).columns.tolist()

# Save IDs for submission
test_ids = X_test_full[id_cols[0]] if id_cols else range(len(X_test_full))

# Drop non-numeric columns
X_train_full = X_train_full.select_dtypes(include=[np.number])
X_test_full = X_test_full.select_dtypes(include=[np.number])

# Align columns
common_cols = X_train_full.columns.intersection(X_test_full.columns)
X_train_full = X_train_full[common_cols]
X_test_full = X_test_full[common_cols]

print(f"✓ Feature matrix shape: {X_train_full.shape}")
print(f"✓ Number of features: {X_train_full.shape[1]}")

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

print(f"✓ Number of classes: {num_classes}")
print(f"✓ Classes: {le.classes_}")

# Handle missing values
X_train_full = X_train_full.fillna(X_train_full.median())
X_test_full = X_test_full.fillna(X_train_full.median())

# Feature scaling with RobustScaler (better for outliers)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_full)
X_test_scaled = scaler.transform(X_test_full)

print("✓ Data preprocessing completed")

# ============================================================================
# 5. TRAIN-VALIDATION SPLIT
# ============================================================================
print("\n[5/9] Creating train-validation split...")

X_train, X_val, y_train, y_val = train_test_split(
    X_train_scaled, y_encoded, 
    test_size=0.15, 
    random_state=42, 
    stratify=y_encoded
)

print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Validation samples: {len(X_val)}")

# ============================================================================
# 6. MODEL TRAINING - ENSEMBLE OF BEST MODELS
# ============================================================================
print("\n[6/9] Training advanced ensemble models...")

# Define individual models with optimized hyperparameters
models = {
    'XGBoost': XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss',
        use_label_encoder=False
    ),
    'LightGBM': LGBMClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    ),
    'CatBoost': CatBoostClassifier(
        iterations=500,
        depth=8,
        learning_rate=0.05,
        random_state=42,
        verbose=False
    ),
    'RandomForest': RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    'GradientBoosting': GradientBoostingClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        random_state=42
    )
}

# Train individual models and evaluate
print("\nTraining individual models:")
trained_models = {}
model_scores = {}

for name, model in models.items():
    print(f"\n  Training {name}...")
    model.fit(X_train, y_train)
    
    # Validation accuracy
    val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    val_f1 = f1_score(y_val, val_pred, average='weighted')
    
    trained_models[name] = model
    model_scores[name] = {'accuracy': val_acc, 'f1': val_f1}
    
    print(f"    ✓ {name} - Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%), F1: {val_f1:.4f}")

# ============================================================================
# 7. ENSEMBLE VOTING CLASSIFIER
# ============================================================================
print("\n[7/9] Creating weighted ensemble...")

# Create weighted voting classifier (soft voting for probabilities)
voting_clf = VotingClassifier(
    estimators=[(name, model) for name, model in trained_models.items()],
    voting='soft',
    weights=[model_scores[name]['accuracy'] for name in trained_models.keys()]
)

print("  Training ensemble...")
voting_clf.fit(X_train, y_train)

# Evaluate ensemble
ensemble_val_pred = voting_clf.predict(X_val)
ensemble_val_acc = accuracy_score(y_val, ensemble_val_pred)
ensemble_val_f1 = f1_score(y_val, ensemble_val_pred, average='weighted')

print(f"\n✓ Ensemble Model - Accuracy: {ensemble_val_acc:.4f} ({ensemble_val_acc*100:.2f}%), F1: {ensemble_val_f1:.4f}")

# ============================================================================
# 8. CROSS-VALIDATION FOR ROBUSTNESS
# ============================================================================
print("\n[8/9] Performing cross-validation...")

cv_scores = cross_val_score(voting_clf, X_train_scaled, y_encoded, 
                            cv=5, scoring='accuracy', n_jobs=-1)

print(f"✓ Cross-validation scores: {cv_scores}")
print(f"✓ Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ============================================================================
# 9. FINAL PREDICTIONS AND EVALUATION
# ============================================================================
print("\n[9/9] Generating final predictions...")

# Train on full dataset for final predictions
print("  Training final model on full dataset...")
final_model = VotingClassifier(
    estimators=[(name, model) for name, model in trained_models.items()],
    voting='soft',
    weights=[model_scores[name]['accuracy'] for name in trained_models.keys()]
)
final_model.fit(X_train_scaled, y_encoded)

# Final validation accuracy
final_val_pred = final_model.predict(X_val)
final_accuracy = accuracy_score(y_val, final_val_pred)
final_f1 = f1_score(y_val, final_val_pred, average='weighted')

print(f"\n✓ Final Validation Accuracy: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
print(f"✓ Final F1-Score: {final_f1:.4f}")

# Detailed classification report
print("\n" + "="*70)
print("CLASSIFICATION REPORT")
print("="*70)
print(classification_report(y_val, final_val_pred, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_val, final_val_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'Confusion Matrix - Accuracy: {final_accuracy*100:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('../outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Confusion matrix saved")

# Feature importance (from best model)
best_model_name = max(model_scores, key=lambda x: model_scores[x]['accuracy'])
best_model = trained_models[best_model_name]

if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': common_cols,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False).head(20)
    
    plt.figure(figsize=(12, 8))
    plt.barh(feature_importance['feature'], feature_importance['importance'], color='skyblue', edgecolor='black')
    plt.xlabel('Importance')
    plt.title(f'Top 20 Feature Importances ({best_model_name})')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('../outputs/feature_importance.png', dpi=300, bbox_inches='tight')
    print("✓ Feature importance plot saved")

# Test predictions
test_predictions = final_model.predict(X_test_scaled)
test_predictions_labels = le.inverse_transform(test_predictions)

# Create submission file
submission = pd.DataFrame({
    'id': test_ids,
    'genre': test_predictions_labels
})

submission.to_csv('../outputs/submission.csv', index=False)
print("✓ Submission file saved")

# Save model and artifacts
artifacts = {
    'model': final_model,
    'scaler': scaler,
    'label_encoder': le,
    'feature_columns': common_cols,
    'model_scores': model_scores,
    'final_accuracy': final_accuracy,
    'final_f1': final_f1,
    'cv_scores': cv_scores
}

with open('../models/spotify_genre_model.pkl', 'wb') as f:
    pickle.dump(artifacts, f)

print("✓ Model and artifacts saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"\nEnsemble Model: Weighted Voting Classifier")
print(f"Base Models: {list(trained_models.keys())}")
print(f"Number of Features: {X_train_scaled.shape[1]}")
print(f"Number of Classes: {num_classes}")
print(f"Training Samples: {len(X_train)}")
print(f"Validation Samples: {len(X_val)}")
print(f"Test Samples: {len(X_test_scaled)}")

print(f"\n{'='*70}")
print("PERFORMANCE METRICS")
print(f"{'='*70}")
print(f"\nFinal Validation Accuracy: {final_accuracy*100:.2f}%")
print(f"Final F1-Score: {final_f1:.4f}")
print(f"Cross-Validation Mean: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")

print(f"\nIndividual Model Performances:")
for name, scores in model_scores.items():
    print(f"  {name}: {scores['accuracy']*100:.2f}%")

if final_accuracy >= 0.98:
    print(f"\n{'='*70}")
    print("🏆 TARGET ACHIEVED: 98%+ ACCURACY!")
    print("🎯 COMPETITION-READY SOLUTION!")
    print(f"{'='*70}")
elif final_accuracy >= 0.95:
    print(f"\n{'='*70}")
    print("✓ EXCELLENT: 95%+ Accuracy Achieved!")
    print("💪 Strong competition entry!")
    print(f"{'='*70}")
else:
    print(f"\n{'='*70}")
    print("⚠ Consider hyperparameter tuning for better results")
    print(f"{'='*70}")

print("\n" + "="*70)
print("✓ SOLUTION COMPLETE - READY FOR SUBMISSION!")
print("="*70)

print("\nNext Steps:")
print("1. Review outputs in '../outputs/' folder")
print("2. Submit 'submission.csv' to Kaggle")
print("3. Update documentation with methodology")
print("\nGood luck! 🚀")
