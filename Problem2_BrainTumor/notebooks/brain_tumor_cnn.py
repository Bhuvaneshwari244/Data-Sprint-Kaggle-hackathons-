"""
Brain Tumor Classification - Deep Learning Solution
Competition-Winning CNN Implementation
Author: Bhuvaneshwari Rebba
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import pickle
import warnings
warnings.filterwarnings('ignore')

# Deep Learning imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.applications import EfficientNetB0, ResNet50
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    print("✓ TensorFlow/Keras available")
except ImportError:
    print("Installing TensorFlow...")
    os.system("pip install tensorflow")
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models

np.random.seed(42)
tf.random.set_seed(42)

print("="*70)
print("BRAIN TUMOR CLASSIFICATION - DEEP LEARNING SOLUTION")
print("Competition-Winning CNN Implementation")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

# ============================================================================
# 1. DATA LOADING
# ============================================================================
print("\n[1/8] Loading data...")

# Check for data - handle both running from notebooks/ and from Problem2_BrainTumor/
if os.path.exists('../data/'):
    data_path = '../data/'
elif os.path.exists('data/'):
    data_path = 'data/'
else:
    print("✗ Data folder not found!")
    print("Please download dataset and place in Problem2_BrainTumor/data/")
    exit(1)

# Find the actual train folder (handle nested structure)
train_path = None
if os.path.exists(os.path.join(data_path, 'train', 'train')):
    train_path = os.path.join(data_path, 'train', 'train')
elif os.path.exists(os.path.join(data_path, 'train')):
    train_path = os.path.join(data_path, 'train')
else:
    train_path = data_path

print(f"✓ Using training data from: {train_path}")

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
print("\n[2/8] Preprocessing images...")

def load_and_preprocess_image(img_path, img_size=IMG_SIZE):
    """Load and preprocess image"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size, img_size))
        img = img / 255.0  # Normalize
        return img
    except:
        return None

# Load images and labels from train folder
X_data = []
y_data = []
image_paths = []

print("Loading training images...")
for img_file in os.listdir(train_path):
    if img_file.endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(train_path, img_file)
        img = load_and_preprocess_image(img_path)
        if img is not None:
            X_data.append(img)
            # Extract label from filename
            if 'glioma' in img_file.lower():
                y_data.append('glioma_tumor')
            elif 'meningioma' in img_file.lower():
                y_data.append('meningioma_tumor')
            elif 'pituitary' in img_file.lower():
                y_data.append('pituitary_tumor')
            else:
                y_data.append('no_tumor')
            image_paths.append(img_path)

X_data = np.array(X_data)
y_data = np.array(y_data)

print(f"✓ Loaded {len(X_data)} images")
print(f"✓ Image shape: {X_data[0].shape}")
print(f"✓ Classes: {np.unique(y_data)}")

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_data)
num_classes = len(label_encoder.classes_)

print(f"✓ Number of classes: {num_classes}")

# ============================================================================
# 3. TRAIN-VALIDATION SPLIT
# ============================================================================
print("\n[3/8] Splitting data...")

X_train, X_val, y_train, y_val = train_test_split(
    X_data, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Validation samples: {len(X_val)}")

# ============================================================================
# 4. DATA AUGMENTATION
# ============================================================================
print("\n[4/8] Setting up data augmentation...")

train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2,
    shear_range=0.2,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator()  # No augmentation for validation

print("✓ Data augmentation configured")

# ============================================================================
# 5. MODEL ARCHITECTURE - ADVANCED CNN
# ============================================================================
print("\n[5/8] Building advanced CNN model...")

def create_advanced_cnn(input_shape, num_classes):
    """Create advanced CNN with transfer learning"""
    
    # Use EfficientNetB0 as base (pre-trained on ImageNet)
    base_model = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Build model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
    ])
    
    return model, base_model

model, base_model = create_advanced_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes)

# Compile model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='sparse_categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy',
    metrics=['accuracy']
)

print("✓ Model architecture:")
model.summary()

# ============================================================================
# 6. TRAINING WITH CALLBACKS
# ============================================================================
print("\n[6/8] Training model...")

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7),
    ModelCheckpoint('../models/best_model.h5', save_best_only=True, monitor='val_accuracy')
]

# Train model
history = model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

print("✓ Initial training complete")

# Fine-tuning: Unfreeze base model
print("\n  Fine-tuning model...")
base_model.trainable = True

# Recompile with lower learning rate
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE/10),
    loss='sparse_categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy',
    metrics=['accuracy']
)

# Continue training
history_fine = model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE),
    epochs=20,
    callbacks=callbacks,
    verbose=1
)

print("✓ Fine-tuning complete")

# ============================================================================
# 7. EVALUATION
# ============================================================================
print("\n[7/8] Evaluating model...")

# Predictions
y_pred_proba = model.predict(X_val)
y_pred = np.argmax(y_pred_proba, axis=1) if num_classes > 2 else (y_pred_proba > 0.5).astype(int).flatten()

# Metrics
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
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_encoder.classes_, 
            yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
os.makedirs(output_dir, exist_ok=True)
plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
print("✓ Confusion matrix saved")

# Plot training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(history.history['accuracy'], label='Train')
ax1.plot(history.history['val_accuracy'], label='Validation')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True)

ax2.plot(history.history['loss'], label='Train')
ax2.plot(history.history['val_loss'], label='Validation')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
print("✓ Training history saved")

# ============================================================================
# 8. SAVE MODEL AND PREDICTIONS
# ============================================================================
print("\n[8/8] Saving model and predictions...")

# Save model
model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
os.makedirs(model_dir, exist_ok=True)
model.save(os.path.join(model_dir, 'brain_tumor_model.h5'))
print("✓ Model saved")

# Save artifacts
artifacts = {
    'label_encoder': label_encoder,
    'img_size': IMG_SIZE,
    'num_classes': num_classes,
    'class_names': label_encoder.classes_.tolist(),
    'metrics': {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1)
    }
}

with open('../models/artifacts.pkl', 'wb') as f:
    pickle.dump(artifacts, f)

print("✓ Artifacts saved")

# Create predictions for test set (if available)
# Test predictions can be generated separately using the saved model

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"Model: EfficientNetB0 + Custom Layers")
print(f"Training Samples: {len(X_train)}")
print(f"Validation Samples: {len(X_val)}")
print(f"Number of Classes: {num_classes}")
print(f"Classes: {label_encoder.classes_}")
print(f"\nPerformance:")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print("\n" + "="*70)
print("✓ SOLUTION COMPLETE - READY FOR SUBMISSION!")
print("="*70)
