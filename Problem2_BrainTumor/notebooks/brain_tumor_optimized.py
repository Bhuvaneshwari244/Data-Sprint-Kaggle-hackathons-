"""
Brain Tumor Classification - Optimized Deep Learning Solution
Target: 95%+ Accuracy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import pickle
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# Set seeds
np.random.seed(42)
tf.random.set_seed(42)

print("="*70)
print("BRAIN TUMOR CLASSIFICATION - OPTIMIZED SOLUTION")
print("Target: 95%+ Accuracy")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================
IMG_SIZE = 300  # Larger size for better feature extraction
BATCH_SIZE = 16  # Smaller batch for better generalization
EPOCHS = 100
INITIAL_LR = 0.0001

# ============================================================================
# 1. DATA LOADING
# ============================================================================
print("\n[1/7] Loading data...")

if os.path.exists('../data/'):
    data_path = '../data/'
elif os.path.exists('data/'):
    data_path = 'data/'
else:
    print("✗ Data folder not found!")
    exit(1)

train_path = None
if os.path.exists(os.path.join(data_path, 'train', 'train')):
    train_path = os.path.join(data_path, 'train', 'train')
elif os.path.exists(os.path.join(data_path, 'train')):
    train_path = os.path.join(data_path, 'train')

print(f"✓ Using training data from: {train_path}")

# ============================================================================
# 2. ADVANCED PREPROCESSING
# ============================================================================
print("\n[2/7] Preprocessing images with advanced techniques...")

def preprocess_image(img_path, img_size=IMG_SIZE):
    """Advanced preprocessing with CLAHE and denoising"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return None
        
        # Convert to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply CLAHE for better contrast
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge([l,a,b])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Resize
        img = cv2.resize(img, (img_size, img_size))
        
        # Normalize
        img = img.astype(np.float32) / 255.0
        
        return img
    except:
        return None

# Load images
X_data = []
y_data = []

print("Loading and preprocessing images...")
for img_file in os.listdir(train_path):
    if img_file.endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(train_path, img_file)
        img = preprocess_image(img_path)
        if img is not None:
            X_data.append(img)
            # Extract label
            if 'glioma' in img_file.lower():
                y_data.append('glioma_tumor')
            elif 'meningioma' in img_file.lower():
                y_data.append('meningioma_tumor')
            elif 'pituitary' in img_file.lower():
                y_data.append('pituitary_tumor')
            else:
                y_data.append('no_tumor')

X_data = np.array(X_data, dtype=np.float32)
y_data = np.array(y_data)

print(f"✓ Loaded {len(X_data)} images")
print(f"✓ Image shape: {X_data[0].shape}")

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_data)
y_categorical = keras.utils.to_categorical(y_encoded)
num_classes = len(label_encoder.classes_)

print(f"✓ Classes: {label_encoder.classes_}")
print(f"✓ Number of classes: {num_classes}")

# Class distribution
unique, counts = np.unique(y_data, return_counts=True)
for cls, cnt in zip(unique, counts):
    print(f"  {cls}: {cnt} samples")

# ============================================================================
# 3. TRAIN-VALIDATION SPLIT
# ============================================================================
print("\n[3/7] Splitting data...")

X_train, X_val, y_train, y_val = train_test_split(
    X_data, y_categorical, test_size=0.15, random_state=42, 
    stratify=y_encoded
)

print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Validation samples: {len(X_val)}")

# ============================================================================
# 4. AGGRESSIVE DATA AUGMENTATION
# ============================================================================
print("\n[4/7] Setting up aggressive data augmentation...")

train_datagen = ImageDataGenerator(
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest',
    brightness_range=[0.8, 1.2]
)

val_datagen = ImageDataGenerator()

train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)
val_generator = val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE)

print("✓ Data augmentation configured")

# ============================================================================
# 5. BUILD OPTIMIZED MODEL
# ============================================================================
print("\n[5/7] Building optimized model...")

def build_model():
    # Use EfficientNetB3 (better than B0)
    base_model = EfficientNetB3(
        include_top=False,
        weights='imagenet',
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Build model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model, base_model

model, base_model = build_model()

# Compile
model.compile(
    optimizer=Adam(learning_rate=INITIAL_LR),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✓ Model built")
model.summary()

# ============================================================================
# 6. TRAINING WITH CALLBACKS
# ============================================================================
print("\n[6/7] Training model...")

# Create directories
output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
os.makedirs(output_dir, exist_ok=True)
os.makedirs(model_dir, exist_ok=True)

# Callbacks
callbacks = [
    ModelCheckpoint(
        os.path.join(model_dir, 'best_model.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
]

# Phase 1: Train with frozen base
print("\n--- Phase 1: Training with frozen base ---")
history1 = model.fit(
    train_generator,
    epochs=30,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

# Phase 2: Fine-tune with unfrozen layers
print("\n--- Phase 2: Fine-tuning with unfrozen layers ---")
base_model.trainable = True

# Freeze early layers, unfreeze later layers
for layer in base_model.layers[:200]:
    layer.trainable = False

# Recompile with lower learning rate
model.compile(
    optimizer=Adam(learning_rate=INITIAL_LR/10),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_generator,
    epochs=70,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1,
    initial_epoch=30
)

print("✓ Training complete")

# ============================================================================
# 7. EVALUATION
# ============================================================================
print("\n[7/7] Evaluating model...")

# Load best model
model = keras.models.load_model(os.path.join(model_dir, 'best_model.h5'))

# Predictions
y_pred_proba = model.predict(X_val, verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = np.argmax(y_val, axis=1)

# Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

print("\n" + "="*70)
print("PERFORMANCE METRICS")
print("="*70)
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
print(f"\nConfusion Matrix:\n{cm}")

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title(f'Confusion Matrix - Accuracy: {accuracy*100:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
print("✓ Confusion matrix saved")

# Plot training history
history_combined = {
    'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
    'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
    'loss': history1.history['loss'] + history2.history['loss'],
    'val_loss': history1.history['val_loss'] + history2.history['val_loss']
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(history_combined['accuracy'], label='Train Accuracy')
ax1.plot(history_combined['val_accuracy'], label='Val Accuracy')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True)

ax2.plot(history_combined['loss'], label='Train Loss')
ax2.plot(history_combined['val_loss'], label='Val Loss')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
print("✓ Training history saved")

# Save artifacts
artifacts = {
    'label_encoder': label_encoder,
    'img_size': IMG_SIZE,
    'classes': label_encoder.classes_,
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1_score': f1
}

with open(os.path.join(output_dir, 'artifacts.pkl'), 'wb') as f:
    pickle.dump(artifacts, f)

print("✓ Artifacts saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"Model: EfficientNetB3 + Custom Layers")
print(f"Training Samples: {len(X_train)}")
print(f"Validation Samples: {len(X_val)}")
print(f"Number of Classes: {num_classes}")
print(f"Classes: {list(label_encoder.classes_)}")
print(f"\nFinal Performance:")
print(f"  Accuracy:  {accuracy*100:.2f}%")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")

if accuracy >= 0.95:
    print("\n✓ TARGET ACHIEVED: 95%+ Accuracy!")
elif accuracy >= 0.90:
    print("\n⚠ Close to target: 90%+ Accuracy")
else:
    print("\n✗ Need improvement: Consider more epochs or hyperparameter tuning")

print("\n" + "="*70)
print("✓ SOLUTION COMPLETE!")
print("="*70)
