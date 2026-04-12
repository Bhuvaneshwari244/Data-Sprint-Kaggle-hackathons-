"""
Create sample dataset for testing the clustering solution
This creates dummy data similar to what you'd get from Kaggle
"""

import numpy as np
import pandas as pd

np.random.seed(42)

print("Creating sample dataset...")

# Create training data
n_train = 1000
train_data = pd.DataFrame({
    'id': range(n_train),
    'text': [f'meme_text_{i}' for i in range(n_train)],
    'feature_1': np.random.randn(n_train),
    'feature_2': np.random.randn(n_train),
    'feature_3': np.random.randint(0, 10, n_train),
    'feature_4': np.random.uniform(0, 1, n_train),
    'category': np.random.choice(['A', 'B', 'C'], n_train)
})

# Create test data
n_test = 300
test_data = pd.DataFrame({
    'id': range(n_test),
    'text': [f'meme_text_{i}' for i in range(n_test)],
    'feature_1': np.random.randn(n_test),
    'feature_2': np.random.randn(n_test),
    'feature_3': np.random.randint(0, 10, n_test),
    'feature_4': np.random.uniform(0, 1, n_test),
    'category': np.random.choice(['A', 'B', 'C'], n_test)
})

# Save to CSV
train_data.to_csv('data/train.csv', index=False)
test_data.to_csv('data/test.csv', index=False)

print(f"✓ Created train.csv with {n_train} samples")
print(f"✓ Created test.csv with {n_test} samples")
print("\nSample data created successfully!")
print("\nNOTE: This is sample data for testing.")
print("Replace with real Kaggle data for actual submission.")
