"""
Prepare the meme dataset by splitting into train and test sets
"""

import pandas as pd
from sklearn.model_selection import train_test_split

print("="*60)
print("Preparing Meme Context Clustering Dataset")
print("="*60)

# Load the dataset
print("\n[1/3] Loading meme.csv...")
df = pd.read_csv('data/meme.csv')
print(f"✓ Loaded {len(df)} memes")
print(f"✓ Columns: {list(df.columns)}")

# Split into train (80%) and test (20%)
print("\n[2/3] Splitting into train and test sets...")
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

print(f"✓ Train set: {len(train_df)} samples")
print(f"✓ Test set: {len(test_df)} samples")

# Save the splits
print("\n[3/3] Saving train.csv and test.csv...")
train_df.to_csv('data/train.csv', index=False)
test_df.to_csv('data/test.csv', index=False)

print("✓ Saved data/train.csv")
print("✓ Saved data/test.csv")

print("\n" + "="*60)
print("Dataset preparation complete!")
print("="*60)
print("\nNext step: Run the clustering solution")
print("Command: py notebooks/clustering_script.py")
