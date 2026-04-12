"""
DataSprint 2026 - Meme Context Clustering
Python Script Version

This script provides the same functionality as the Jupyter notebook
but can be run directly from command line.

Usage:
    python clustering_script.py

Author: [Your Name]
Date: April 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Display settings
pd.set_option('display.max_columns', None)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')

print("="*60)
print("DataSprint 2026 - Meme Context Clustering")
print("="*60)

# ============================================================================
# 1. DATA LOADING
# ============================================================================
print("\n[1/7] Loading data...")
try:
    train_data = pd.read_csv('data/train.csv')
    test_data = pd.read_csv('data/test.csv')
    print(f"✓ Training data shape: {train_data.shape}")
    print(f"✓ Test data shape: {test_data.shape}")
except FileNotFoundError:
    print("✗ Error: Dataset files not found in 'data/' folder")
    print("  Please download the dataset and place it in the data folder")
    exit(1)

# ============================================================================
# 2. DATA EXPLORATION
# ============================================================================
print("\n[2/7] Exploring data...")
print(f"\nTraining data columns: {list(train_data.columns)}")
print(f"\nMissing values in training data:")
print(train_data.isnull().sum()[train_data.isnull().sum() > 0])

# ============================================================================
# 3. DATA PREPROCESSING
# ============================================================================
print("\n[3/7] Preprocessing data...")

# Create copies
train_processed = train_data.copy()
test_processed = test_data.copy()

# Identify column types
numerical_cols = train_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = train_processed.select_dtypes(include=['object']).columns.tolist()

print(f"✓ Numerical columns: {len(numerical_cols)}")
print(f"✓ Categorical columns: {len(categorical_cols)}")

# Handle missing values
for col in numerical_cols:
    if train_processed[col].isnull().sum() > 0:
        median_val = train_processed[col].median()
        train_processed[col].fillna(median_val, inplace=True)
        test_processed[col].fillna(median_val, inplace=True)

for col in categorical_cols:
    if train_processed[col].isnull().sum() > 0:
        mode_val = train_processed[col].mode()[0]
        train_processed[col].fillna(mode_val, inplace=True)
        test_processed[col].fillna(mode_val, inplace=True)

print("✓ Missing values handled")

# ============================================================================
# 4. FEATURE ENGINEERING
# ============================================================================
print("\n[4/7] Engineering features...")

# Text feature extraction (if text columns exist)
text_columns = [col for col in train_processed.columns 
                if 'text' in col.lower() or 'caption' in col.lower()]

if text_columns:
    print(f"✓ Processing text columns: {text_columns}")
    vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    
    for text_col in text_columns:
        tfidf_train = vectorizer.fit_transform(train_processed[text_col].astype(str))
        tfidf_test = vectorizer.transform(test_processed[text_col].astype(str))
        
        tfidf_train_df = pd.DataFrame(tfidf_train.toarray(), 
                                      columns=[f'tfidf_{i}' for i in range(tfidf_train.shape[1])])
        tfidf_test_df = pd.DataFrame(tfidf_test.toarray(), 
                                     columns=[f'tfidf_{i}' for i in range(tfidf_test.shape[1])])
        
        train_processed = pd.concat([train_processed.reset_index(drop=True), tfidf_train_df], axis=1)
        test_processed = pd.concat([test_processed.reset_index(drop=True), tfidf_test_df], axis=1)

# Encode categorical variables
label_encoders = {}
for col in categorical_cols:
    if col in train_processed.columns:
        le = LabelEncoder()
        train_processed[col + '_encoded'] = le.fit_transform(train_processed[col].astype(str))
        
        # Handle unseen labels in test set
        test_col_values = test_processed[col].astype(str)
        test_encoded = []
        for val in test_col_values:
            if val in le.classes_:
                test_encoded.append(le.transform([val])[0])
            else:
                # Assign a default value for unseen categories
                test_encoded.append(-1)
        
        test_processed[col + '_encoded'] = test_encoded
        label_encoders[col] = le

print("✓ Categorical encoding completed")

# Select features
id_cols = [col for col in train_processed.columns if 'id' in col.lower()]
feature_cols = [col for col in train_processed.columns 
                if col not in categorical_cols and col not in id_cols]

X_train = train_processed[feature_cols]
X_test = test_processed[feature_cols]

print(f"✓ Selected {len(feature_cols)} features for clustering")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ Feature scaling completed")

# ============================================================================
# 5. MODEL TRAINING
# ============================================================================
print("\n[5/7] Training model...")

# Determine optimal number of clusters
print("  Finding optimal number of clusters...")
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_train_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_train_scaled, kmeans.labels_))

# Plot optimization curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(K_range, inertias, 'bo-')
ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('Inertia')
ax1.set_title('Elbow Method')
ax1.grid(True)

ax2.plot(K_range, silhouette_scores, 'ro-')
ax2.set_xlabel('Number of Clusters (k)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Score vs Number of Clusters')
ax2.grid(True)

plt.tight_layout()
plt.savefig('outputs/cluster_optimization.png', dpi=300, bbox_inches='tight')
print("  ✓ Optimization plot saved")

# Select optimal k (you can adjust this based on the plots)
optimal_k = silhouette_scores.index(max(silhouette_scores)) + 2
print(f"  ✓ Optimal number of clusters: {optimal_k}")

# Train final model
final_model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
train_clusters = final_model.fit_predict(X_train_scaled)
test_clusters = final_model.predict(X_test_scaled)

print(f"✓ Model trained successfully")

# ============================================================================
# 6. MODEL EVALUATION
# ============================================================================
print("\n[6/7] Evaluating model...")

# Calculate metrics
silhouette = silhouette_score(X_train_scaled, train_clusters)
davies_bouldin = davies_bouldin_score(X_train_scaled, train_clusters)
calinski_harabasz = calinski_harabasz_score(X_train_scaled, train_clusters)

print("\n" + "="*60)
print("CLUSTERING EVALUATION METRICS")
print("="*60)
print(f"\nSilhouette Score: {silhouette:.4f}")
print(f"  (Range: -1 to 1, Higher is better)")
print(f"\nDavies-Bouldin Index: {davies_bouldin:.4f}")
print(f"  (Lower is better)")
print(f"\nCalinski-Harabasz Score: {calinski_harabasz:.4f}")
print(f"  (Higher is better)")
print("="*60)

# Visualize clusters
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], 
                     c=train_clusters, cmap='viridis', 
                     alpha=0.6, edgecolors='black', linewidth=0.5)
plt.colorbar(scatter, label='Cluster')
plt.xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]:.2%} variance)')
plt.title('Cluster Visualization using PCA')
plt.grid(True, alpha=0.3)
plt.savefig('outputs/cluster_visualization.png', dpi=300, bbox_inches='tight')
print("✓ Cluster visualization saved")

# Cluster distribution
plt.figure(figsize=(10, 6))
cluster_counts = pd.Series(train_clusters).value_counts().sort_index()
plt.bar(cluster_counts.index, cluster_counts.values, color='skyblue', edgecolor='black')
plt.xlabel('Cluster')
plt.ylabel('Number of Samples')
plt.title('Cluster Size Distribution')
plt.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(cluster_counts.values):
    plt.text(i, v + 5, str(v), ha='center', va='bottom')
plt.savefig('outputs/cluster_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Cluster distribution plot saved")

# ============================================================================
# 7. PREDICTIONS & SAVING
# ============================================================================
print("\n[7/7] Generating predictions and saving outputs...")

# Create submission
submission = pd.DataFrame({
    'id': test_data[id_cols[0]] if id_cols else range(len(test_clusters)),
    'cluster': test_clusters
})

# Save predictions
submission.to_csv('outputs/predictions.csv', index=False)
print("✓ Predictions saved to 'outputs/predictions.csv'")

# Save model
model_artifacts = {
    'model': final_model,
    'scaler': scaler,
    'feature_cols': feature_cols,
    'optimal_k': optimal_k,
    'metrics': {
        'silhouette_score': silhouette,
        'davies_bouldin_index': davies_bouldin,
        'calinski_harabasz_score': calinski_harabasz
    }
}

with open('models/clustering_model.pkl', 'wb') as f:
    pickle.dump(model_artifacts, f)

print("✓ Model saved to 'models/clustering_model.pkl'")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"\nAlgorithm: K-Means Clustering")
print(f"Number of Clusters: {optimal_k}")
print(f"Number of Features: {len(feature_cols)}")
print(f"Training Samples: {len(X_train)}")
print(f"Test Samples: {len(X_test)}")
print(f"\nPerformance Metrics:")
print(f"  - Silhouette Score: {silhouette:.4f}")
print(f"  - Davies-Bouldin Index: {davies_bouldin:.4f}")
print(f"  - Calinski-Harabasz Score: {calinski_harabasz:.4f}")
print("\n" + "="*60)
print("✓ All tasks completed successfully!")
print("="*60)

print("\nNext steps:")
print("1. Review the generated visualizations in 'outputs/' folder")
print("2. Update 'report.txt' with your findings")
print("3. Upload all files to Google Drive")
print("4. Submit the Drive link via Google Form")
print("\nGood luck! 🚀")
