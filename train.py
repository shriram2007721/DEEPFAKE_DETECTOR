"""
train.py  –  DeepGuard Model Training  (Fixed & Production-Ready)
=================================================================
VERSION 3.0  –  Complete rewrite fixing all known issues

BUGS FIXED vs your original train.py:
  ❌ OLD: No class_weight → model learns "always predict majority class"
  ✅ NEW: class_weight automatically computed and applied

  ❌ OLD: base_model.trainable = False → only 2 layers learn → bad accuracy
  ✅ NEW: Two-phase training:
           Phase 1: Train only head (5 epochs, fast convergence)
           Phase 2: Fine-tune last 30 layers (15 epochs, detail learning)

  ❌ OLD: EPOCHS = 15, no early stopping → overfit or underfit
  ✅ NEW: EarlyStopping + ReduceLROnPlateau → stops at the right point

  ❌ OLD: model.save("deepfake_model_v2.h5") → saves last epoch, not best
  ✅ NEW: ModelCheckpoint saves only the epoch with best validation accuracy

  ❌ OLD: No class index verification → labels could be silently swapped
  ✅ NEW: Prints class_indices at startup so you can verify them

  ❌ OLD: No learning curves saved → can't see if training went wrong
  ✅ NEW: Saves accuracy and loss graphs as PNG files

  ❌ OLD: adam with default lr=0.001 → too fast for fine-tuning
  ✅ NEW: Phase 1: lr=0.001, Phase 2: lr=0.0001 (10x slower for fine-tuning)

  ❌ OLD: predict_utils.py had labels SWAPPED (FAKE if pred>=0.5 instead of REAL)
  ✅ NEW: Correct rule: REAL if pred>=0.5 (because fake=0, real=1 alphabetically)

HOW TO RUN:
  1. Activate venv:    .\\venv\\Scripts\\Activate.ps1
  2. Install deps:     pip install -r requirements.txt
  3. Set dataset path: edit DATASET_DIR below if needed
  4. Run:              python train.py
  5. Expected time:    15–40 minutes (CPU), depends on dataset size

EXPECTED ACCURACY:
  With 7,000+ balanced images: 75–88% validation accuracy
  With the Kaggle dataset (10k): 80–90% validation accuracy
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no display needed)

# ─────────────────────────────────────────────────────────────────────────────
# Determinism – set BEFORE importing TensorFlow
# ─────────────────────────────────────────────────────────────────────────────
os.environ["TF_DETERMINISTIC_OPS"]  = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PYTHONHASHSEED"]        = "42"

import random
random.seed(42)
np.random.seed(42)

import tensorflow as tf
tf.random.set_seed(42)
tf.get_logger().setLevel("ERROR")    # hide deprecation warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.regularizers import l2

# ─────────────────────────────────────────────────────────────────────────────
# ★  CONFIGURATION  ★  Edit these values if needed
# ─────────────────────────────────────────────────────────────────────────────
DATASET_DIR   = "dataset"          # Must contain dataset/real/ and dataset/fake/
MODEL_SAVE    = "deepfake_model_v2.h5"   # Output model filename (used by app.py)
IMG_SIZE      = 224                # MobileNetV2 input size
BATCH_SIZE    = 32                 # Reduce to 16 if you run out of RAM
PHASE1_EPOCHS = 8                  # Head-only training epochs
PHASE2_EPOCHS = 20                 # Fine-tuning epochs (with early stopping)
FINE_TUNE_LAYERS = 30              # How many layers from the end to unfreeze

# ─────────────────────────────────────────────────────────────────────────────
# PRE-FLIGHT CHECKS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  DeepGuard — Training Pipeline v3.0")
print("="*60)

# Check dataset folder exists
if not os.path.exists(DATASET_DIR):
    print(f"\n  ❌  Dataset folder not found: {os.path.abspath(DATASET_DIR)}")
    print(f"      Create: {DATASET_DIR}/real/  and  {DATASET_DIR}/fake/")
    print(f"      Then put face images in each folder and rerun.")
    sys.exit(1)

# Count images in each class
class_counts = {}
for cls in sorted(os.listdir(DATASET_DIR)):
    cls_path = os.path.join(DATASET_DIR, cls)
    if os.path.isdir(cls_path):
        imgs = [f for f in os.listdir(cls_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
        class_counts[cls] = len(imgs)
        print(f"\n  Class '{cls}': {len(imgs)} images")

if len(class_counts) < 2:
    print("\n  ❌  Need exactly 2 classes: dataset/real/ and dataset/fake/")
    sys.exit(1)

total = sum(class_counts.values())
print(f"\n  Total images: {total}")
if total < 500:
    print("  ⚠️   Very small dataset. Accuracy may be low. Aim for 1000+ per class.")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: DATA GENERATORS
#
# WHY AUGMENTATION MATTERS:
#   During training, each image is randomly flipped, rotated, zoomed etc.
#   This makes the model see the same image in many different ways, preventing
#   it from memorising the training data (overfitting).
#
# VALIDATION GENERATOR:
#   Only rescaling — NO augmentation on validation data.
#   We need consistent, clean images to measure true model performance.
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Step 1] Setting up data generators...")

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,           # Normalise pixels to [0, 1]
    validation_split=0.2,          # 80% train, 20% validation
    rotation_range=15,             # Randomly rotate ±15 degrees
    zoom_range=0.15,               # Randomly zoom in/out up to 15%
    width_shift_range=0.1,         # Randomly shift horizontally up to 10%
    height_shift_range=0.1,        # Randomly shift vertically up to 10%
    horizontal_flip=True,          # Randomly mirror left↔right
    brightness_range=[0.85, 1.15], # Slightly vary brightness
    fill_mode="nearest",           # Fill new pixels created by rotation/shift
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2,
)

# flow_from_directory reads class names from subfolder names.
# IMPORTANT: It sorts alphabetically → fake=0, real=1
# This means sigmoid output of 0.0 = FAKE, 1.0 = REAL
train_data = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",           # binary: fake(0) vs real(1)
    subset="training",
    seed=42,                       # reproducible shuffling
)

val_data = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    seed=42,
)

# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL: Print and verify class index assignment
#
# This is what caused the "all FAKE" bug.
# Keras assigns class indices alphabetically:
#   fake → 0   (f comes before r)
#   real → 1
#
# With sigmoid output:
#   pred ≈ 0.0  means class 0  means FAKE
#   pred ≈ 1.0  means class 1  means REAL
#
# Correct decision rule: REAL if pred >= 0.5, else FAKE
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n  Class indices (VERIFY THIS): {train_data.class_indices}")
print(f"  Correct interpretation:")
print(f"    sigmoid output >= 0.5  →  REAL  (class 1)")
print(f"    sigmoid output  < 0.5  →  FAKE  (class 0)")

expected = {"fake": 0, "real": 1}
actual = train_data.class_indices
if actual != expected:
    print(f"\n  ⚠️   WARNING: Unexpected class order: {actual}")
    print(f"      Check your folder names. Expected: fake=0, real=1")
else:
    print(f"\n  ✅  Class order confirmed: fake=0, real=1")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: CLASS WEIGHTS (fixes imbalanced dataset)
#
# WHY THIS MATTERS:
#   If you have 1000 real + 3000 fake images, the model can reach 75% accuracy
#   by ALWAYS predicting FAKE — without learning anything useful.
#   Class weights penalise the model more heavily when it misclassifies the
#   minority class, forcing it to actually learn both classes.
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Step 2] Computing class weights...")

n_fake = class_counts.get("fake", 0)
n_real = class_counts.get("real", 0)
n_total = n_fake + n_real

# Sklearn-style balanced class weight formula:
# weight[c] = total / (n_classes × count[c])
if n_fake > 0 and n_real > 0:
    weight_fake = n_total / (2.0 * n_fake)
    weight_real = n_total / (2.0 * n_real)
    class_weight = {0: weight_fake, 1: weight_real}
    print(f"  fake weight : {weight_fake:.3f}")
    print(f"  real weight : {weight_real:.3f}")
    if abs(weight_fake - weight_real) < 0.05:
        print("  ✅  Dataset is balanced — weights are nearly equal")
    else:
        print("  ✅  Imbalance corrected using class weights")
else:
    class_weight = None
    print("  ⚠️   Could not compute class weights — check folder names")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: BUILD MODEL (MobileNetV2 + custom classification head)
#
# ARCHITECTURE EXPLAINED:
#   MobileNetV2 (pretrained on ImageNet) — learns general image features
#      ↓
#   GlobalAveragePooling2D — converts spatial features to a 1D vector
#      ↓
#   Dense(256, relu) — learns deepfake-specific patterns
#      ↓
#   BatchNormalization — stabilises training, reduces overfitting
#      ↓
#   Dropout(0.5) — randomly drops 50% of neurons → prevents memorisation
#      ↓
#   Dense(64, relu) — finer classification
#      ↓
#   Dropout(0.3)
#      ↓
#   Dense(1, sigmoid) — final output: 0.0=FAKE, 1.0=REAL
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Step 3] Building model...")

base_model = MobileNetV2(
    weights="imagenet",            # Use pretrained ImageNet weights
    include_top=False,             # Remove the original classification head
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)

# PHASE 1: Freeze ALL base model layers
# We only train the custom head first so the pretrained features are not destroyed
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)           # Compress to 1D
x = Dense(256, activation="relu",
          kernel_regularizer=l2(0.001))(x)  # L2 regularisation prevents overfit
x = BatchNormalization()(x)               # Normalise activations
x = Dropout(0.5)(x)                       # Randomly drop 50% during training
x = Dense(64, activation="relu",
          kernel_regularizer=l2(0.001))(x)
x = Dropout(0.3)(x)                       # Drop 30% in second layer
output = Dense(1, activation="sigmoid")(x)  # Binary output: 0=FAKE, 1=REAL

model = Model(inputs=base_model.input, outputs=output)

total_params = model.count_params()
trainable_params = sum(
    tf.size(v).numpy() for v in model.trainable_variables
)
print(f"  Total parameters  : {total_params:,}")
print(f"  Trainable (Phase1): {trainable_params:,}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: PHASE 1 TRAINING — Head Only
#
# Goal: Quickly train the classification head to recognise real vs fake
#       without disturbing the pretrained features in MobileNetV2.
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[Step 4] Phase 1 Training — Head only ({PHASE1_EPOCHS} epochs)...")

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

phase1_history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=PHASE1_EPOCHS,
    class_weight=class_weight,
    verbose=1,
)

p1_val_acc = max(phase1_history.history["val_accuracy"]) * 100
print(f"\n  Phase 1 best val accuracy: {p1_val_acc:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: PHASE 2 TRAINING — Fine-Tuning
#
# WHY FINE-TUNING MATTERS:
#   MobileNetV2 was trained on ImageNet (cats, dogs, furniture, etc.)
#   Its early layers learn simple features (edges, colours) that are universal.
#   Its later layers learn high-level features specific to ImageNet categories.
#   By unfreezing the last 30 layers, we allow the model to adjust those
#   high-level features to be more sensitive to deepfake artifacts like:
#   - Unnatural skin texture
#   - Blending seams at face boundaries
#   - Inconsistent lighting reflections in eyes
#
# CRITICAL: Use a much smaller learning rate (0.0001 = 10× smaller than Phase 1)
#   Otherwise the pretrained weights will be destroyed instead of refined.
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[Step 5] Phase 2 Training — Fine-tuning last {FINE_TUNE_LAYERS} layers...")

# Freeze all layers first
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze only the last FINE_TUNE_LAYERS layers
for layer in base_model.layers[-FINE_TUNE_LAYERS:]:
    layer.trainable = True

trainable_now = sum(
    tf.size(v).numpy() for v in model.trainable_variables
)
print(f"  Trainable parameters (Phase 2): {trainable_now:,}")

# Recompile with a 10× smaller learning rate for fine-tuning
model.compile(
    optimizer=Adam(learning_rate=0.0001),  # Small LR → gentle weight updates
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

# ── Callbacks ────────────────────────────────────────────────────────────────
# EarlyStopping: Stop training if validation loss does not improve for 5 epochs.
#   restore_best_weights=True → automatically restores the best epoch's weights.
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1,
)

# ReduceLROnPlateau: If val_loss stagnates, halve the learning rate.
#   This lets the optimiser make finer adjustments when it gets stuck.
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,         # Multiply LR by 0.5 when triggered
    patience=3,
    min_lr=1e-7,
    verbose=1,
)

# ModelCheckpoint: Save the model ONLY when val_accuracy improves.
#   This guarantees the saved model is always the best one, not the last one.
checkpoint = ModelCheckpoint(
    MODEL_SAVE,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

phase2_history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=PHASE2_EPOCHS,
    class_weight=class_weight,
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1,
)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: SAVE LEARNING CURVES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Step 6] Saving training graphs...")

# Combine Phase 1 and Phase 2 history
combined_acc  = (phase1_history.history["accuracy"]
                 + phase2_history.history["accuracy"])
combined_vacc = (phase1_history.history["val_accuracy"]
                 + phase2_history.history["val_accuracy"])
combined_loss = (phase1_history.history["loss"]
                 + phase2_history.history["loss"])
combined_vloss = (phase1_history.history["val_loss"]
                  + phase2_history.history["val_loss"])

epochs_range = range(1, len(combined_acc) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("DeepGuard — Training History", fontsize=14, fontweight="bold")

# Accuracy plot
ax1.plot(epochs_range, combined_acc,  "b-o", label="Train Accuracy",  markersize=4)
ax1.plot(epochs_range, combined_vacc, "r-o", label="Val Accuracy",    markersize=4)
ax1.axvline(x=PHASE1_EPOCHS + 0.5, color="gray", linestyle="--", alpha=0.5,
            label="Fine-tuning starts")
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.set_ylim([0, 1])
ax1.legend()
ax1.grid(True, alpha=0.3)

# Loss plot
ax2.plot(epochs_range, combined_loss,  "b-o", label="Train Loss",  markersize=4)
ax2.plot(epochs_range, combined_vloss, "r-o", label="Val Loss",    markersize=4)
ax2.axvline(x=PHASE1_EPOCHS + 0.5, color="gray", linestyle="--", alpha=0.5,
            label="Fine-tuning starts")
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_history.png", dpi=120, bbox_inches="tight")
print("  ✅  Saved: training_history.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: EVALUATE FINAL MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Step 7] Evaluating on validation set...")

# Load the best saved model for evaluation
best_model = tf.keras.models.load_model(MODEL_SAVE, compile=False)
best_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

loss, accuracy = best_model.evaluate(val_data, verbose=0)
print(f"  Best model validation accuracy : {accuracy*100:.2f}%")
print(f"  Best model validation loss     : {loss:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL REPORT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  TRAINING COMPLETE")
print("="*60)
print(f"\n  Model saved to  : {os.path.abspath(MODEL_SAVE)}")
print(f"  Val accuracy    : {accuracy*100:.2f}%")
print(f"  Training graph  : training_history.png")
print()
print("  IMPORTANT — Label interpretation in predict_utils.py:")
print("  ┌────────────────────────────────────────────────────┐")
print("  │  sigmoid output >= 0.5  →  REAL  (class index 1)  │")
print("  │  sigmoid output <  0.5  →  FAKE  (class index 0)  │")
print("  │                                                    │")
print("  │  The new predict_utils.py uses this correctly.    │")
print("  │  The OLD predict_utils.py had it BACKWARDS.       │")
print("  └────────────────────────────────────────────────────┘")
print()
print("  Next step:  python app.py")
print()

# Expected accuracy guide for viva
if accuracy >= 0.85:
    print("  🔥  EXCELLENT — above 85%, demo-ready!")
elif accuracy >= 0.75:
    print("  ✅  GOOD — 75-85%, acceptable for academic project")
elif accuracy >= 0.65:
    print("  ⚠️   FAIR — 65-75%, consider adding more data")
else:
    print("  ❌  LOW — below 65%")
    print("      Try: larger dataset, more epochs, or EfficientNetB0 backbone")

print("\n" + "="*60 + "\n")
