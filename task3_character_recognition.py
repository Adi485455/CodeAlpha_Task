"""
CodeAlpha Machine Learning Internship
TASK 3: Handwritten Character Recognition
Objective: Identify handwritten characters using deep learning and CNNs
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print(" "*10 + "HANDWRITTEN CHARACTER RECOGNITION")
print("="*70)

# Load MNIST dataset
print("\n[1] Loading MNIST Dataset...")
(X_train_full, y_train_full), (X_test, y_test) = mnist.load_data()

print(f"Training data shape: {X_train_full.shape}")
print(f"Testing data shape: {X_test.shape}")
print(f"Number of classes: 10 (digits 0-9)")

# Data preprocessing
print("\n[2] Preprocessing Data...")

# Normalize pixel values to [0, 1]
X_train_full = X_train_full.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Reshape for CNN (add channel dimension)
X_train_full = X_train_full.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

print(f"Reshaped training data: {X_train_full.shape}")
print(f"Reshaped testing data: {X_test.shape}")

# One-hot encode labels
y_train_full_cat = to_categorical(y_train_full, 10)
y_test_cat = to_categorical(y_test, 10)

print(f"Encoded labels shape: {y_train_full_cat.shape}")

# Create validation set
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full_cat, test_size=0.1, random_state=42
)

print(f"\nTraining set: {X_train.shape}")
print(f"Validation set: {X_val.shape}")
print(f"Test set: {X_test.shape}")

# Visualize sample images
print("\n[3] Visualizing Sample Images...")

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i].reshape(28, 28), cmap='gray')
    ax.set_title(f"Digit: {np.argmax(y_train[i])}")
    ax.axis('off')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/sample_digits.png', dpi=300, bbox_inches='tight')
print("✓ Sample images saved as 'sample_digits.png'")
plt.close()

# Data Augmentation
print("\n[4] Setting up Data Augmentation...")
datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)
datagen.fit(X_train)
print("✓ Data augmentation configured")

# Build CNN Models
print("\n[5] Building CNN Models...")
print("="*70)

# Model 1: Simple CNN
print("\n--- Model 1: Simple CNN ---")
model_simple = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_simple.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model_simple.summary())

# Model 2: Advanced CNN
print("\n--- Model 2: Advanced CNN ---")
model_advanced = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    
    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Dense Layers
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_advanced.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model_advanced.summary())

# Model 3: Deep CNN with Residual-like connections
print("\n--- Model 3: Deep CNN ---")

def build_deep_cnn():
    inputs = layers.Input(shape=(28, 28, 1))
    
    # Block 1
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)
    
    # Block 2
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)
    
    # Block 3
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    # Classifier
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(10, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    return model

model_deep = build_deep_cnn()

model_deep.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model_deep.summary())

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Train Models
print("\n[6] Training Models...")
print("="*70)

# Train Simple CNN
print("\n--- Training Simple CNN ---")
history_simple = model_simple.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=128,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Train Advanced CNN
print("\n--- Training Advanced CNN ---")
history_advanced = model_advanced.fit(
    datagen.flow(X_train, y_train, batch_size=128),
    validation_data=(X_val, y_val),
    epochs=20,
    steps_per_epoch=len(X_train) // 128,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Train Deep CNN
print("\n--- Training Deep CNN ---")
history_deep = model_deep.fit(
    datagen.flow(X_train, y_train, batch_size=128),
    validation_data=(X_val, y_val),
    epochs=20,
    steps_per_epoch=len(X_train) // 128,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Evaluate Models
print("\n[7] Evaluating Models on Test Set...")
print("="*70)

# Simple CNN
print("\n--- Simple CNN ---")
loss_simple, accuracy_simple = model_simple.evaluate(X_test, y_test_cat, verbose=0)
y_pred_simple = model_simple.predict(X_test, verbose=0)
y_pred_classes_simple = np.argmax(y_pred_simple, axis=1)

print(f"Test Accuracy: {accuracy_simple*100:.2f}%")
print(f"Test Loss: {loss_simple:.4f}")

# Advanced CNN
print("\n--- Advanced CNN ---")
loss_advanced, accuracy_advanced = model_advanced.evaluate(X_test, y_test_cat, verbose=0)
y_pred_advanced = model_advanced.predict(X_test, verbose=0)
y_pred_classes_advanced = np.argmax(y_pred_advanced, axis=1)

print(f"Test Accuracy: {accuracy_advanced*100:.2f}%")
print(f"Test Loss: {loss_advanced:.4f}")

# Deep CNN
print("\n--- Deep CNN ---")
loss_deep, accuracy_deep = model_deep.evaluate(X_test, y_test_cat, verbose=0)
y_pred_deep = model_deep.predict(X_test, verbose=0)
y_pred_classes_deep = np.argmax(y_pred_deep, axis=1)

print(f"Test Accuracy: {accuracy_deep*100:.2f}%")
print(f"Test Loss: {loss_deep:.4f}")

# Model Comparison
print("\n" + "="*70)
print(" "*20 + "MODEL COMPARISON")
print("="*70)

comparison_df = pd.DataFrame({
    'Model': ['Simple CNN', 'Advanced CNN', 'Deep CNN'],
    'Accuracy': [accuracy_simple, accuracy_advanced, accuracy_deep],
    'Loss': [loss_simple, loss_advanced, loss_deep],
    'Parameters': [model_simple.count_params(), model_advanced.count_params(), model_deep.count_params()]
})

print("\n", comparison_df.to_string(index=False))

# Find best model
best_model_idx = np.argmax([accuracy_simple, accuracy_advanced, accuracy_deep])
model_names = ['Simple CNN', 'Advanced CNN', 'Deep CNN']
best_model_name = model_names[best_model_idx]

if best_model_idx == 0:
    best_model = model_simple
    y_pred_classes_best = y_pred_classes_simple
    history_best = history_simple
elif best_model_idx == 1:
    best_model = model_advanced
    y_pred_classes_best = y_pred_classes_advanced
    history_best = history_advanced
else:
    best_model = model_deep
    y_pred_classes_best = y_pred_classes_deep
    history_best = history_deep

print(f"\n🏆 Best Model: {best_model_name}")
print(f"   Accuracy: {comparison_df.iloc[best_model_idx]['Accuracy']*100:.2f}%")

# Classification Report
print(f"\n[8] Classification Report - {best_model_name}")
print("="*70)
print(classification_report(y_test, y_pred_classes_best, 
                          target_names=[str(i) for i in range(10)]))

# Confusion Matrix
print("\n[9] Confusion Matrix")
cm = confusion_matrix(y_test, y_pred_classes_best)
print(cm)

# Per-digit accuracy
print("\n[10] Per-Digit Accuracy")
print("="*70)
for digit in range(10):
    digit_mask = (y_test == digit)
    digit_accuracy = accuracy_score(y_test[digit_mask], y_pred_classes_best[digit_mask])
    print(f"Digit {digit}: {digit_accuracy*100:.2f}%")

# Sample Predictions
print("\n[11] Sample Predictions with Visualization...")

fig, axes = plt.subplots(4, 5, figsize=(15, 12))
sample_indices = np.random.choice(len(X_test), 20, replace=False)

for idx, ax in enumerate(axes.flat):
    i = sample_indices[idx]
    ax.imshow(X_test[i].reshape(28, 28), cmap='gray')
    
    true_label = y_test[i]
    pred_label = y_pred_classes_best[i]
    confidence = np.max(y_pred_deep[i] if best_model_idx == 2 else 
                       y_pred_advanced[i] if best_model_idx == 1 else 
                       y_pred_simple[i]) * 100
    
    color = 'green' if true_label == pred_label else 'red'
    ax.set_title(f"True: {true_label}, Pred: {pred_label}\n({confidence:.1f}%)", 
                color=color, fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/predictions_sample.png', dpi=300, bbox_inches='tight')
print("✓ Sample predictions saved as 'predictions_sample.png'")
plt.close()

# Visualizations
print("\n[12] Generating Comprehensive Visualizations...")

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Model Accuracy Comparison
ax1 = fig.add_subplot(gs[0, 0])
models_list = ['Simple CNN', 'Advanced CNN', 'Deep CNN']
accuracies = [accuracy_simple, accuracy_advanced, accuracy_deep]
colors = ['#3498db', '#2ecc71', '#e74c3c']
bars = ax1.bar(models_list, accuracies, color=colors, alpha=0.7)
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Accuracy Comparison', fontweight='bold')
ax1.set_ylim([0.95, 1.0])
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{acc*100:.2f}%', ha='center', va='bottom')
ax1.grid(True, alpha=0.3, axis='y')
plt.setp(ax1.get_xticklabels(), rotation=15, ha='right')

# 2. Confusion Matrix
ax2 = fig.add_subplot(gs[0, 1:])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Count'}, ax=ax2)
ax2.set_title(f'Confusion Matrix - {best_model_name}', fontweight='bold')
ax2.set_ylabel('True Digit')
ax2.set_xlabel('Predicted Digit')

# 3. Training History - Accuracy
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(history_best.history['accuracy'], label='Training', linewidth=2)
ax3.plot(history_best.history['val_accuracy'], label='Validation', linewidth=2)
ax3.set_xlabel('Epoch')
ax3.set_ylabel('Accuracy')
ax3.set_title(f'Training Accuracy - {best_model_name}', fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Training History - Loss
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(history_best.history['loss'], label='Training', linewidth=2)
ax4.plot(history_best.history['val_loss'], label='Validation', linewidth=2)
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Loss')
ax4.set_title(f'Training Loss - {best_model_name}', fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Per-Digit Accuracy
ax5 = fig.add_subplot(gs[1, 2])
digit_accuracies = []
for digit in range(10):
    digit_mask = (y_test == digit)
    digit_acc = accuracy_score(y_test[digit_mask], y_pred_classes_best[digit_mask])
    digit_accuracies.append(digit_acc)

ax5.bar(range(10), digit_accuracies, color='coral', alpha=0.7)
ax5.set_xlabel('Digit')
ax5.set_ylabel('Accuracy')
ax5.set_title('Per-Digit Accuracy', fontweight='bold')
ax5.set_xticks(range(10))
ax5.set_ylim([0.95, 1.0])
ax5.grid(True, alpha=0.3, axis='y')

# 6. Misclassified Examples
ax6 = fig.add_subplot(gs[2, :])
misclassified_indices = np.where(y_test != y_pred_classes_best)[0]
if len(misclassified_indices) > 0:
    sample_misclassified = np.random.choice(misclassified_indices, min(10, len(misclassified_indices)), replace=False)
    
    for idx, i in enumerate(sample_misclassified):
        ax_sub = plt.subplot(3, 10, 21 + idx)
        ax_sub.imshow(X_test[i].reshape(28, 28), cmap='gray')
        ax_sub.set_title(f"T:{y_test[i]}\nP:{y_pred_classes_best[i]}", 
                        fontsize=8, color='red')
        ax_sub.axis('off')
    
    ax6.text(0.5, 0.5, 'Misclassified Examples (shown above)', 
            ha='center', va='center', fontsize=12, fontweight='bold')
ax6.axis('off')

plt.savefig('/mnt/user-data/outputs/character_recognition_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Comprehensive analysis saved as 'character_recognition_analysis.png'")
plt.close()

# Save best model
best_model.save('/mnt/user-data/outputs/best_character_recognition_model.h5')
print(f"✓ Best model saved as 'best_character_recognition_model.h5'")

# Save results
results_df = pd.DataFrame({
    'Model': model_names,
    'Accuracy': [f"{acc*100:.2f}%" for acc in accuracies],
    'Loss': [loss_simple, loss_advanced, loss_deep],
    'Parameters': [model_simple.count_params(), model_advanced.count_params(), model_deep.count_params()]
})
results_df.to_csv('/mnt/user-data/outputs/character_recognition_results.csv', index=False)
print("✓ Results saved as 'character_recognition_results.csv'")

# Error Analysis
print("\n[13] Error Analysis")
print("="*70)
errors = y_test != y_pred_classes_best
error_rate = errors.sum() / len(y_test)
print(f"Total Errors: {errors.sum()} out of {len(y_test)}")
print(f"Error Rate: {error_rate*100:.2f}%")

# Most confused digit pairs
print("\nMost Confused Digit Pairs:")
confusion_pairs = []
for i in range(10):
    for j in range(10):
        if i != j and cm[i][j] > 0:
            confusion_pairs.append((i, j, cm[i][j]))

confusion_pairs.sort(key=lambda x: x[2], reverse=True)
for i, j, count in confusion_pairs[:5]:
    print(f"  {i} misclassified as {j}: {count} times")

print("\n" + "="*70)
print(" "*15 + "ANALYSIS COMPLETE!")
print("="*70)
print(f"\n📊 Key Findings:")
print(f"   • Best model: {best_model_name}")
print(f"   • Test accuracy: {comparison_df.iloc[best_model_idx]['Accuracy']*100:.2f}%")
print(f"   • Total parameters: {comparison_df.iloc[best_model_idx]['Parameters']:,}")
print(f"   • Error rate: {error_rate*100:.2f}%")
print(f"\n💡 Model Performance:")
print(f"   • Successfully recognizes handwritten digits (0-9)")
print(f"   • Ready for deployment in digit recognition systems")
print(f"   • Can be extended to EMNIST for letter recognition")
print(f"\n📁 Generated Files:")
print(f"   • character_recognition_analysis.png - Comprehensive visualizations")
print(f"   • sample_digits.png - Sample training images")
print(f"   • predictions_sample.png - Sample predictions")
print(f"   • best_character_recognition_model.h5 - Trained model")
print(f"   • character_recognition_results.csv - Performance summary")
print("\n" + "="*70)
