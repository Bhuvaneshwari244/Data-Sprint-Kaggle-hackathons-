"""
DataSprint 2026 - Advanced ML Solution
Competition-Winning Implementation with Ensemble Methods
Author: Bhuvaneshwari Rebba
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             confusion_matrix, classification_report, roc_auc_score, roc_curve)
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import pickle
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
plt.style.use('seaborn-v0_8-darkgrid')

print("="*70)
print("DATASPRINT 2026 - ADVANCED ML SOLUTION")
print("Competition-Winning Implementation")
print("="*70)

# ============================================================================
# 1. DATA LOADING
# ============================================================================
print("\n[1/9] Loading data...")
try:
    train_data = pd.read_csv('../data/train.csv')
    test_data = pd.read_csv('../data/test.csv')
    print(f"✓ Training data: {train_data.shape}")
    print(f"✓ Test data: {test_data.shape}")
except FileNotFoundError:
    print("✗ Dataset not found. Please download and place in data/ folder")
    exit(1)

# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================================
print("\n[2/9] Performing EDA...")
print(f"\nColumns: {list(train_data.columns)}")
print(f"\nData types:\n{train_data.dtypes}")
print(f"\nMissing values:\n{train_data.isnull().sum()}")
print(f"\nBasic statistics:\n{train_data.describe()}")

# Identify target column (usually 'target', 'label', or last column)
target_col = None
for col in ['target', 'label', 'class', 'y']:
    if col in train_data.columns:
        target_col = col
        break
if target_col is None:
    target_col = train_data.columns[-1]

print(f"\n✓ Target column identified: {target_col}")

# ============================================================================
# 3. ADVANCED DATA PREPROCESSING
# ============================================================================
print("\n[3/9] Advanced preprocessing...")

# Separate features and target
X_train = train_data.drop(columns=[target_col])
y_train = train_data[target_col]
X_test = test_data.copy()

# Handle ID columns
id_cols = [col for col in X_train.columns if 'id' in col.lower()]
if id_cols:
    test_ids = X_test[id_cols[0]]
    X_train = X_train.drop(columns=id_cols)
    X_test = X_test.drop(columns=id_cols)
else:
    test_ids = pd.Series(range(len(X_test)))

# Identify column types
numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()

print(f"✓ Numerical features: {len(numerical_cols)}")
print(f"✓ Categorical features: {len(categorical_cols)}")

# Handle missing values - Advanced imputation
for col in numerical_cols:
    if X_train[col].isnull().sum() > 0:
        # Use median for robustness
        median_val = X_train[col].median()
        X_train[col].fillna(median_val, inplace=True)
        X_test[col].fillna(median_val, inplace=True)

for col in categorical_cols:
    if X_train[col].isnull().sum() > 0:
        mode_val = X_train[col].mode()[0] if len(X_train[col].mode()) > 0 else 'missing'
        X_train[col].fillna(mode_val, inplace=True)
        X_test[col].fillna(mode_val, inplace=True)

# Encode categorical variables with proper handling
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X_train[col + '_encoded'] = le.fit_transform(X_train[col].astype(str))
    
    # Handle unseen categories
    test_encoded = []
    for val in X_test[col].astype(str):
        if val in le.classes_:
            test_encoded.append(le.transform([val])[0])
        else:
            test_encoded.append(-1)
    X_test[col + '_encoded'] = test_encoded
    label_encoders[col] = le
    
    # Drop original categorical columns
    X_train = X_train.drop(columns=[col])
    X_test = X_test.drop(columns=[col])

print("✓ Missing values handled")
print("✓ Categorical encoding completed")

# ============================================================================
# 4. ADVANCED FEATURE ENGINEERING
# ============================================================================
print("\n[4/9] Advanced feature engineering...")

# Create interaction features
if len(numerical_cols) >= 2:
    for i in range(min(3, len(numerical_cols))):
        for j in range(i+1, min(3, len(numerical_cols))):
            col1, col2 = numerical_cols[i], numerical_cols[j]
            X_train[f'{col1}_x_{col2}'] = X_train[col1] * X_train[col2]
            X_test[f'{col1}_x_{col2}'] = X_test[col1] * X_test[col2]
    print("✓ Interaction features created")

# Create polynomial features for top numerical columns
for col in numerical_cols[:3]:
    X_train[f'{col}_squared'] = X_train[col] ** 2
    X_test[f'{col}_squared'] = X_test[col] ** 2
print("✓ Polynomial features created")

# Statistical features
if len(numerical_cols) > 1:
    X_train['feature_mean'] = X_train[numerical_cols].mean(axis=1)
    X_train['feature_std'] = X_train[numerical_cols].std(axis=1)
    X_train['feature_max'] = X_train[numerical_cols].max(axis=1)
    X_train['feature_min'] = X_train[numerical_cols].min(axis=1)
    
    X_test['feature_mean'] = X_test[numerical_cols].mean(axis=1)
    X_test['feature_std'] = X_test[numerical_cols].std(axis=1)
    X_test['feature_max'] = X_test[numerical_cols].max(axis=1)
    X_test['feature_min'] = X_test[numerical_cols].min(axis=1)
    print("✓ Statistical features created")

# Feature scaling with RobustScaler (better for outliers)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Final feature count: {X_train_scaled.shape[1]}")

# ============================================================================
# 5. FEATURE SELECTION
# ============================================================================
print("\n[5/9] Feature selection...")

# Select top K features
k_best = min(50, X_train_scaled.shape[1])
selector = SelectKBest(f_classif, k=k_best)
X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)

print(f"✓ Selected top {k_best} features")

# ============================================================================
# 6. MODEL TRAINING - ENSEMBLE APPROACH
# ============================================================================
print("\n[6/9] Training ensemble models...")

# Split for validation
X_tr, X_val, y_tr, y_val = train_test_split(X_train_selected, y_train, 
                                              test_size=0.2, random_state=42, 
                                              stratify=y_train)

# Model 1: Random Forest
print("  Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=200, max_depth=15, 
                                  min_samples_split=5, random_state=42, n_jobs=-1)
rf_model.fit(X_tr, y_tr)
rf_score = rf_model.score(X_val, y_val)
print(f"  ✓ Random Forest validation accuracy: {rf_score:.4f}")

# Model 2: Gradient Boosting
print("  Training Gradient Boosting...")
gb_model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, 
                                      max_depth=5, random_state=42)
gb_model.fit(X_tr, y_tr)
gb_score = gb_model.score(X_val, y_val)
print(f"  ✓ Gradient Boosting validation accuracy: {gb_score:.4f}")

# Model 3: Logistic Regression
print("  Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_tr, y_tr)
lr_score = lr_model.score(X_val, y_val)
print(f"  ✓ Logistic Regression validation accuracy: {lr_score:.4f}")

# Ensemble Model - Voting Classifier
print("  Creating ensemble model...")
ensemble_model = VotingClassifier(
    estimators=[
        ('rf', rf_model),
        ('gb', gb_model),
        ('lr', lr_model)
    ],
    voting='soft'
)
ensemble_model.fit(X_tr, y_tr)
ensemble_score = ensemble_model.score(X_val, y_val)
print(f"  ✓ Ensemble validation accuracy: {ensemble_score:.4f}")

# Choose best model
best_model = ensemble_model
best_score = ensemble_score
print(f"\n✓ Best model: Ensemble (Accuracy: {best_score:.4f})")

# ============================================================================
# 7. MODEL EVALUATION
# ============================================================================
print("\n[7/9] Comprehensive evaluation...")

# Predictions on validation set
y_pred = best_model.predict(X_val)
y_pred_proba = best_model.predict_proba(X_val)

# Calculate metrics
accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_val, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_val, y_pred, average='weighted', zero_division=0)

print("\n" + "="*70)
print("PERFORMANCE METRICS")
print("="*70)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_val, y_pred)
print(f"\nConfusion Matrix:\n{cm}")

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('../outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Confusion matrix saved")

# Feature importance (from Random Forest)
feature_importance = pd.DataFrame({
    'feature': range(X_train_selected.shape[1]),
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(20)

plt.figure(figsize=(12, 6))
plt.barh(range(len(feature_importance)), feature_importance['importance'])
plt.yticks(range(len(feature_importance)), feature_importance['feature'])
plt.xlabel('Importance')
plt.title('Top 20 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('../outputs/feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Feature importance plot saved")

# ============================================================================
# 8. PREDICTIONS ON TEST SET
# ============================================================================
print("\n[8/9] Generating predictions...")

# Retrain on full training data
best_model.fit(X_train_selected, y_train)

# Predict on test set
test_predictions = best_model.predict(X_test_selected)
test_predictions_proba = best_model.predict_proba(X_test_selected)

# Create submission
submission = pd.DataFrame({
    'id': test_ids,
    'prediction': test_predictions
})

submission.to_csv('../outputs/predictions.csv', index=False)
print(f"✓ Predictions saved ({len(submission)} samples)")

# ============================================================================
# 9. SAVE MODEL AND ARTIFACTS
# ============================================================================
print("\n[9/9] Saving model and artifacts...")

model_artifacts = {
    'model': best_model,
    'scaler': scaler,
    'selector': selector,
    'label_encoders': label_encoders,
    'feature_names': X_train.columns.tolist(),
    'metrics': {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
}

with open('../models/ensemble_model.pkl', 'wb') as f:
    pickle.dump(model_artifacts, f)

print("✓ Model saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"Algorithm: Ensemble (RF + GB + LR)")
print(f"Training Samples: {len(X_train)}")
print(f"Test Samples: {len(X_test)}")
print(f"Features: {X_train_selected.shape[1]}")
print(f"\nPerformance:")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print("\n" + "="*70)
print("✓ SOLUTION COMPLETE - READY FOR SUBMISSION!")
print("="*70)
