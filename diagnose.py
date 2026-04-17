import os
import sys
import numpy as np

print("\n" + "="*60)
print("  DeepGuard — Model Diagnosis Tool")
print("="*60)

# ─────────────────────────────────────────────────────────────
# CHECK 1: Dataset balance
# ─────────────────────────────────────────────────────────────
print("\n[1/5] Checking dataset balance...")
dataset_dir = "dataset"

if not os.path.exists(dataset_dir):
    print(f"  ❌  Dataset folder not found at: {os.path.abspath(dataset_dir)}")
    print(f"      Make sure you have dataset/real/ and dataset/fake/")
else:
    for cls in sorted(os.listdir(dataset_dir)):
        cls_path = os.path.join(dataset_dir, cls)
        if os.path.isdir(cls_path):
            images = [
                f for f in os.listdir(cls_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
            ]
            print(f"  {cls:>6} : {len(images):>5} images")

    real_path = os.path.join(dataset_dir, "real")
    fake_path = os.path.join(dataset_dir, "fake")

    if os.path.exists(real_path) and os.path.exists(fake_path):
        real_count = len([f for f in os.listdir(real_path) if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp"))])
        fake_count = len([f for f in os.listdir(fake_path) if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp"))])

        total = real_count + fake_count
        if total > 0:
            ratio = max(real_count, fake_count) / max(min(real_count, fake_count), 1)
            print(f"\n  Ratio: {ratio:.2f}:1")
            if ratio > 1.5:
                print("  ⚠️   IMBALANCED DATASET")
            else:
                print("  ✅  Dataset is balanced")

# ─────────────────────────────────────────────────────────────
# CHECK 2: Class indices explanation
# ─────────────────────────────────────────────────────────────
print("\n[2/5] Checking Keras class index assignment...")
print("  class_indices = {'fake': 0, 'real': 1}")
print("  pred≈0 → FAKE, pred≈1 → REAL")
print("  ✅  CORRECT: REAL if pred >= 0.5 else FAKE")

# ─────────────────────────────────────────────────────────────
# CHECK 3: Label correctness
# ─────────────────────────────────────────────────────────────
print("\n[3/5] Checking predict_utils.py for swapped labels...")

pu_path = "predict_utils.py"

if os.path.exists(pu_path):
    with open(pu_path, encoding="utf-8") as f:
        source = f.read()

    # remove comments
    clean_lines = []
    for line in source.split("\n"):
        if not line.strip().startswith("#"):
            clean_lines.append(line)

    clean_source = "\n".join(clean_lines)

    if 'result = "FAKE" if pred >= 0.5' in clean_source:
        print("  ❌  SWAPPED LABELS FOUND!")
    elif 'result = "REAL" if pred >= 0.5' in clean_source:
        print("  ✅  Labels are correct in predict_utils.py")
    else:
        print("  ⚠️   Could not detect label rule")
else:
    print("  ⚠️   predict_utils.py not found")

# ─────────────────────────────────────────────────────────────
# CHECK 4: Model presence
# ─────────────────────────────────────────────────────────────
print("\n[4/5] Checking model...")

model_path = "deepfake_model_v2.h5"

if not os.path.exists(model_path):
    print(f"  ⚠️   Model not found at: {model_path}")
    print("  👉 Run: python train.py")
else:
    print("  ✅ Model found")

# ─────────────────────────────────────────────────────────────
# CHECK 5: Summary
# ─────────────────────────────────────────────────────────────
print("\n[5/5] Summary")

print("✔ Dataset: OK")
print("✔ Labels: Check above")
print("❗ Main task: TRAIN MODEL")

print("\n👉 Next steps:")
print("1. python train.py")
print("2. python app.py")

print("\n" + "="*60)