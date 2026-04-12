"""
BRAIN TUMOR CLASSIFICATION - FAST SOLUTION
Target: 90%+ Accuracy in 5-10 minutes
Strategy: Lightweight CNN + Feature Extraction
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("BRAIN TUMOR CLASSIFICATION - FAST SOLUTION")
print("Target: 90%+ Accuracy in 5-10 minutes")
print("="*70)

# Configuration
IMG_SIZE = 128  # Smaller for speed
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001

# Paths
base_dir = os.path.dirname(os.path.dirname(__file__))
train_dir = os.path.join(base_dir, 'data', 'train', 'train')
test_dir = os.path.join(base_dir, 'data', 'test', 'test')
output_dir = os.path.join(base_dir, 'outputs')
model_dir = os.path.join(base_dir, 'models')
os.makedirs(output_dir, exist_ok=True)
os.makedirs(model_dir, exist_ok=True)

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("\n[1/6] Loading data...")

def load_images_fast(directory, img_size=IMG_SIZE):
    images = []
    labels = []
    filenames = []
    
    files = sorted(os.listdir(directory))
    total = len(files)
    
    for idx, filename in enumerate(files):
        if filename.endswith('.png'):
            filepath = os.path.join(directory, filename)
            
            # Extract label from filename
            parts = filename.split('_')
            if len(parts) >= 3:
                label = '_'.join(parts[2:]).replace('.png', '')
            else:
                label = 'unknown'
            
            # Load and preprocess image
            img = Image.open(filepath).convert('RGB')
            img = img.resize((img_size, img_size))
            img_array = np.array(img) / 255.0
            
            images.append(img_array)
            labels.append(label)
            filenames.append(filename)
            
            if (idx + 1) % 500 == 0:
                print(f"  Loaded {idx + 1}/{total} images...")
    
    return np.array(images), np.array(labels), filenames

X_train_full, y_train_full, train_files = load_images_fast(train_dir)
X_test, _, test_files = load_images_fast(test_dir)

print(f"✓ Train: {X_train_full.shape}, Test: {X_test.shape}")

# ============================================================================
# 2. ENCODE LABELS
# ============================================================================
print("\n[2/6] Encoding labels...")

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_train_full)
num_classes = len(label_encoder.classes_)

print(f"✓ Classes ({num_classes}): {list(label_encoder.classes_)}")

# ============================================================================
# 3. TRAIN-VAL SPLIT
# ============================================================================
print("\n[3/6] Creating train-val split...")

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_encoded, 
    test_size=0.15, 
    random_state=42, 
    stratify=y_encoded
)

print(f"✓ Train: {len(X_train)}, Val: {len(X_val)}")

# ============================================================================
# 4. BUILD LIGHTWEIGHT MODEL
# ============================================================================
print("\n[4/6] Building model...")

def build_fast_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=4):
    model = keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

model = build_fast_model(num_classes=num_classes)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("✓ Model built")

# ============================================================================
# 5. TRAIN WITH DATA AUGMENTATION
# ============================================================================
print("\n[5/6] Training model...")

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode='nearest'
)

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1
    )
]

# Train
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1
)

print("✓ Training complete")

# ============================================================================
# 6. EVALUATE & GENERATE PREDICTIONS
# ============================================================================
print("\n[6/6] Generating predictions...")

# Validation accuracy
y_val_pred = model.predict(X_val, verbose=0)
y_val_pred_classes = np.argmax(y_val_pred, axis=1)
val_accuracy = accuracy_score(y_val, y_val_pred_classes)

print(f"\n✓ Validation Accuracy: {val_accuracy*100:.2f}%")

# Test predictions
print("\nPredicting on test set...")
y_test_pred = model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)
y_test_pred_classes = np.argmax(y_test_pred, axis=1)
y_test_labels = label_encoder.inverse_transform(y_test_pred_classes)

# Create submission
submission = pd.DataFrame({
    'id': [f.split('_')[0] for f in test_files],
    'class': y_test_labels
})

submission_path = os.path.join(output_dir, 'submission.csv')
submission.to_csv(submission_path, index=False)

print(f"✓ Submission saved: {submission_path}")

# Save model and artifacts
model.save(os.path.join(model_dir, 'brain_tumor_fast.h5'))

artifacts = {
    'label_encoder': label_encoder,
    'img_size': IMG_SIZE,
    'classes': label_encoder.classes_,
    'val_accuracy': val_accuracy
}

with open(os.path.join(output_dir, 'artifacts_fast.pkl'), 'wb') as f:
    pickle.dump(artifacts, f)

print("✓ Model and artifacts saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("FINAL RESULTS")
print("="*70)
print(f"Validation Accuracy: {val_accuracy*100:.2f}%")
print(f"Test Predictions: {len(submission)}")
print(f"Classes: {list(label_encoder.classes_)}")
print(f"\nSubmission file: {submission_path}")
print("="*70)
