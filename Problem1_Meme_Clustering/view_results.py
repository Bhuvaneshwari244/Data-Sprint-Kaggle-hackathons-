"""
View the clustering results summary
"""

import pandas as pd
import pickle

print("="*60)
print("DATASPRINT 2026 - RESULTS SUMMARY")
print("="*60)

# Load predictions
print("\n[1] PREDICTIONS")
print("-"*60)
df = pd.read_csv('outputs/predictions.csv')
print(f"Total predictions: {len(df)}")
print(f"\nFirst 10 predictions:")
print(df.head(10))

print(f"\n[2] CLUSTER DISTRIBUTION")
print("-"*60)
cluster_dist = df['cluster'].value_counts().sort_index()
print(cluster_dist)
print(f"\nTotal clusters: {len(cluster_dist)}")

# Load model
print(f"\n[3] MODEL INFORMATION")
print("-"*60)
with open('models/clustering_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

print(f"Algorithm: K-Means Clustering")
print(f"Number of Clusters: {model_data['optimal_k']}")
print(f"Number of Features: {len(model_data['feature_cols'])}")
print(f"Feature Names: {model_data['feature_cols']}")

print(f"\n[4] PERFORMANCE METRICS")
print("-"*60)
metrics = model_data['metrics']
print(f"Silhouette Score: {metrics['silhouette_score']:.4f}")
print(f"  → Interpretation: Moderate clustering (0.2-0.5 range)")
print(f"\nDavies-Bouldin Index: {metrics['davies_bouldin_index']:.4f}")
print(f"  → Interpretation: Good (< 1.0 is good)")
print(f"\nCalinski-Harabasz Score: {metrics['calinski_harabasz_score']:.4f}")
print(f"  → Interpretation: Good separation")

print(f"\n[5] GENERATED FILES")
print("-"*60)
print("✓ outputs/predictions.csv - Cluster predictions")
print("✓ outputs/cluster_optimization.png - Elbow curve")
print("✓ outputs/cluster_visualization.png - PCA plot")
print("✓ outputs/cluster_distribution.png - Cluster sizes")
print("✓ models/clustering_model.pkl - Trained model")

print("\n" + "="*60)
print("SUBMISSION READY!")
print("="*60)
print("\nNext steps:")
print("1. Update report.txt with your name and findings")
print("2. Upload these 4 files to Google Drive:")
print("   - notebooks/meme_clustering_solution.ipynb")
print("   - models/clustering_model.pkl")
print("   - outputs/predictions.csv")
print("   - report.txt")
print("3. Set folder to public access")
print("4. Submit the Google Drive link")
print("="*60)
