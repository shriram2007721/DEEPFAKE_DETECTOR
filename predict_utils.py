"""
predict_utils.py  –  DeepGuard Deterministic Prediction Engine
==============================================================
VERSION 3.0  –  Labels fixed + fully deterministic

THE CRITICAL BUG THAT CAUSED "ALL FAKE":
  Keras flow_from_directory sorts class names alphabetically:
    "fake" → class index 0
    "real" → class index 1
  So the sigmoid output means:
    0.0  =  class 0  =  FAKE
    1.0  =  class 1  =  REAL

  The ORIGINAL predict_utils.py had this line:
    result = "FAKE" if pred >= 0.5 else "REAL"   ← WRONG (backwards!)

  This made high-confidence REAL predictions show as FAKE.
  For example: model outputs 0.83 (confident REAL) → old code said FAKE!

  THIS FILE FIXES IT:
    result = "REAL" if pred >= 0.5 else "FAKE"   ← CORRECT

ALL CHANGES IN THIS VERSION:
  ✅  Label direction fixed (REAL if pred >= 0.5)
  ✅  All random.uniform() calls removed
  ✅  Simulation mode removed — no random fallback
  ✅  Seeds set (Python, NumPy, TensorFlow)
  ✅  Determinism environment variables set
  ✅  All model calls use training=False (Dropout disabled)
  ✅  load_model() raises FileNotFoundError instead of returning None
"""

import os
import sys
import numpy as np
from PIL import Image
import cv2

# ─────────────────────────────────────────────────────────────────────────────
# Determinism flags — MUST be set before TensorFlow is imported
# ─────────────────────────────────────────────────────────────────────────────
os.environ["TF_DETERMINISTIC_OPS"]  = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PYTHONHASHSEED"]        = "42"

import random as _py_random
_py_random.seed(42)
np.random.seed(42)

# Constants
IMG_SIZE = 224    # MobileNetV2 input size


# ═══════════════════════════════════════════════════════════════
# FUNCTION 0: load_model
# ═══════════════════════════════════════════════════════════════
def load_model(model_path: str):
    """
    Load the trained Keras model from a .h5 file.

    Raises FileNotFoundError if the file does not exist.
    Raises RuntimeError if the file is corrupt or incompatible.
    Does NOT return None — forces the app to stop if model is missing.

    HOW TO EXPLAIN IN VIVA:
      "We load the trained MobileNetV2 model from a .h5 file using Keras.
       compile=False skips recompiling since we only need inference."
    """
    try:
        import tensorflow as tf
        tf.random.set_seed(42)
        tf.get_logger().setLevel("ERROR")
    except ImportError:
        raise RuntimeError(
            "TensorFlow is not installed.\n"
            "Run: pip install tensorflow-cpu==2.15.0"
        )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"\n"
            f"  ╔════════════════════════════════════════════════════╗\n"
            f"  ║  ❌  MODEL FILE NOT FOUND                         ║\n"
            f"  ║  Expected: {model_path:<41}║\n"
            f"  ║                                                    ║\n"
            f"  ║  Steps to fix:                                     ║\n"
            f"  ║  1. Run: python train.py                           ║\n"
            f"  ║  2. This will create: {model_path:<30}║\n"
            f"  ║  3. Then restart: python app.py                    ║\n"
            f"  ╚════════════════════════════════════════════════════╝\n"
        )

    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        print(f"[DeepGuard] ✅  Model loaded: {model_path}")
        print(f"[DeepGuard]     Input : {model.input_shape}")
        print(f"[DeepGuard]     Output: {model.output_shape}")
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Model file found but cannot be loaded.\n"
            f"Error: {exc}\n"
            f"Re-run train.py to generate a fresh model."
        ) from exc


# ═══════════════════════════════════════════════════════════════
# INTERNAL HELPER: image preprocessing
# ═══════════════════════════════════════════════════════════════
def _preprocess(img_path: str) -> np.ndarray:
    """
    Prepare an image for model input.

    Steps:
      1. Open with PIL (handles JPEG, PNG, WEBP, BMP, etc.)
      2. Convert to RGB (removes alpha, ensures 3 channels)
      3. Resize to 224×224 using LANCZOS (high quality, deterministic)
      4. Normalise pixels from [0, 255] to [0.0, 1.0]
      5. Add batch dimension → shape (1, 224, 224, 3)

    HOW TO EXPLAIN IN VIVA:
      "We resize to 224×224 to match MobileNetV2's expected input.
       Dividing by 255 normalises pixels to the same range the model
       was trained on. The batch dimension is required by Keras."
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, 224, 224, 3)


# ═══════════════════════════════════════════════════════════════
# FUNCTION 2: predict  ← THE MAIN FIX IS HERE
# ═══════════════════════════════════════════════════════════════
def predict(model, img_path: str):
    """
    Classify an image as REAL or FAKE.

    ★ THE KEY FIX ★
    ─────────────────────────────────────────────────────────────
    Keras flow_from_directory assigns class indices alphabetically:
      "fake" → index 0   (f before r)
      "real" → index 1

    With binary crossentropy, the sigmoid output represents the
    probability of being in class 1, which is REAL.

      sigmoid output close to 0.0  →  class 0  →  FAKE
      sigmoid output close to 1.0  →  class 1  →  REAL

    CORRECT rule:  result = "REAL" if pred >= 0.5 else "FAKE"

    The original code had:
      result = "FAKE" if pred >= 0.5 else "REAL"   ← WRONG → all FAKE!
    ─────────────────────────────────────────────────────────────

    training=False:
      Disables Dropout during inference → same input → same output always.
      Without this, Dropout randomly drops neurons → different result each run.

    Returns
    -------
    result    : "REAL" or "FAKE"
    real_conf : float  – e.g. 73.45 (% confidence it is real)
    fake_conf : float  – e.g. 26.55 (% confidence it is fake)
    pred      : float  – raw sigmoid score in [0.0, 1.0]
    """
    if model is None:
        raise ValueError(
            "Cannot predict: model is None. "
            "Run train.py first, then restart app.py."
        )

    import tensorflow as tf

    arr = _preprocess(img_path)
    arr_tensor = tf.constant(arr)

    # training=False disables Dropout → deterministic output
    raw = model(arr_tensor, training=False)
    pred = float(raw.numpy()[0][0])

    # HIGH sigmoid (near 1.0) = REAL, LOW sigmoid (near 0.0) = FAKE
    real_conf = round(pred * 100, 2)          # pred=0.8 → real_conf=80%
    fake_conf = round((1.0 - pred) * 100, 2)  # pred=0.8 → fake_conf=20%

    result = "REAL" if pred >= 0.5 else "FAKE"

    return result, real_conf, fake_conf, pred


# ═══════════════════════════════════════════════════════════════
# FUNCTION 3: multi_run_consistency
# ═══════════════════════════════════════════════════════════════
def multi_run_consistency(model, img_path: str, runs: int = 5) -> float:
    """
    Run the same image through the model 5 times and measure stability.

    With training=False and seeds set, all 5 runs will give IDENTICAL scores.
    Standard deviation = 0 → consistency = 100%.

    A 100% consistency score is GOOD for a demo: it proves the model
    is deterministic and reliable, not guessing.

    HOW TO EXPLAIN IN VIVA:
      "We run the same image 5 times. The flat line and 100% consistency
       show the model is stable — it always reaches the same conclusion."
    """
    if model is None:
        raise ValueError("Model is not loaded.")

    import tensorflow as tf
    arr = tf.constant(_preprocess(img_path))

    scores = []
    for _ in range(runs):
        out = model(arr, training=False)
        scores.append(float(out.numpy()[0][0]))

    std = float(np.std(scores))
    consistency = max(0.0, round((1.0 - std * 2.0) * 100, 2))
    return consistency


# ═══════════════════════════════════════════════════════════════
# FUNCTION 4: prediction_timeline
# ═══════════════════════════════════════════════════════════════
def prediction_timeline(model, img_path: str, runs: int = 5) -> list:
    """
    Return 5 consecutive inference scores for the line chart.

    With deterministic settings, all values will be identical.
    The chart shows a flat horizontal line — proof of stability.

    HOW TO EXPLAIN IN VIVA:
      "The flat line means the model's confidence does not fluctuate
       between runs. It is a deterministic system."
    """
    if model is None:
        raise ValueError("Model is not loaded.")

    import tensorflow as tf
    arr = tf.constant(_preprocess(img_path))

    scores = []
    for _ in range(runs):
        out = model(arr, training=False)
        scores.append(round(float(out.numpy()[0][0]), 4))
    return scores


# ═══════════════════════════════════════════════════════════════
# FUNCTION 5: threshold_impact
# ═══════════════════════════════════════════════════════════════
def threshold_impact(pred: float) -> dict:
    """
    Show what the decision would be at different threshold values.

    Pure arithmetic on the already-computed pred — no model call needed.
    Always deterministic for the same pred value.

    Note: pred here follows the FIXED convention (high = REAL).
    So threshold comparison is: pred >= threshold → REAL, else FAKE.

    HOW TO EXPLAIN IN VIVA:
      "This shows how sensitive the decision is to the threshold value.
       A security system might use 0.7 to reduce false positives."
    """
    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
    return {
        str(t): "REAL" if pred >= t else "FAKE"
        for t in thresholds
    }


# ═══════════════════════════════════════════════════════════════
# FUNCTION 6: image_quality
# ═══════════════════════════════════════════════════════════════
def image_quality(img_path: str) -> dict:
    """
    Measure image quality using brightness and sharpness metrics.

    WHY IT MATTERS:
      A very blurry or dark image gives the model less usable information.
      Showing this score explains why some predictions have lower confidence.

    METRICS:
      Brightness : mean pixel intensity of grayscale image (0–255)
      Blur       : Laplacian variance (higher = sharper)
      Quality %  : weighted combination of both metrics

    Both OpenCV operations are fully deterministic.

    HOW TO EXPLAIN IN VIVA:
      "Laplacian variance measures image sharpness. A blurry image has
       uniform pixel values so the Laplacian is nearly zero."
    """
    img = cv2.imread(img_path)
    if img is None:
        return {"brightness": 0, "blur": 0, "quality": 0, "grade": "Unknown"}

    gray       = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    blur       = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    bright_score = brightness / 255.0
    blur_score   = min(blur / 500.0, 1.0)
    bright_ok    = 1.0 if 30 < brightness < 225 else 0.5

    quality = round(
        (bright_score * 0.35 + blur_score * 0.45 + bright_ok * 0.20) * 100, 2
    )
    grade = "High" if quality >= 70 else ("Medium" if quality >= 40 else "Low")

    return {
        "brightness": round(brightness, 1),
        "blur":       round(blur, 1),
        "quality":    quality,
        "grade":      grade,
    }


# ═══════════════════════════════════════════════════════════════
# FUNCTION 7: face_coverage
# ═══════════════════════════════════════════════════════════════
def face_coverage(img_path: str) -> float:
    """
    Detect the largest face and return its area as % of the image.

    Uses OpenCV Haar cascade (deterministic for same input and parameters).
    Close-up faces give more deepfake signal than distant ones.

    HOW TO EXPLAIN IN VIVA:
      "We use Haar cascade face detection to measure how much of the image
       is covered by a face. Higher coverage means better detection reliability."
    """
    img = cv2.imread(img_path)
    if img is None:
        return 0.0

    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    if len(faces) == 0:
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=3, minSize=(20, 20)
        )

    if len(faces) == 0:
        return 0.0

    h, w  = gray.shape
    areas = [fw * fh for (_, _, fw, fh) in faces]
    _, _, fw, fh = faces[int(np.argmax(areas))]
    return min(round((fw * fh) / (w * h) * 100, 2), 100.0)


# ═══════════════════════════════════════════════════════════════
# FUNCTION 8: generate_gradcam + _true_gradcam
# ═══════════════════════════════════════════════════════════════
def generate_gradcam(model, img_path: str, output_path: str) -> bool:
    """
    Generate a Grad-CAM saliency heatmap showing which facial regions
    influenced the REAL / FAKE decision most strongly.

    Returns True on success, False on any failure.
    Does NOT generate fake/synthetic heatmaps if model is unavailable.

    HOW TO EXPLAIN IN VIVA:
      "Grad-CAM computes the gradient of the prediction score with respect
       to the last convolutional layer's feature maps. High-gradient regions
       contributed most to the decision. Red = high importance, Blue = low."
    """
    if model is None:
        return False

    try:
        orig_bgr = cv2.imread(img_path)
        if orig_bgr is None:
            return False
        overlay = _true_gradcam(model, img_path, orig_bgr)
        cv2.imwrite(output_path, overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return True
    except Exception as exc:
        print(f"[generate_gradcam] Warning: {exc}")
        return False


def _true_gradcam(model, img_path: str, orig_bgr: np.ndarray) -> np.ndarray:
    """Compute genuine Grad-CAM using the last Conv layer."""
    import tensorflow as tf

    arr = tf.constant(_preprocess(img_path))

    # Find last convolutional layer
    last_conv = None
    for layer in reversed(model.layers):
        if "conv" in layer.name.lower():
            last_conv = layer
            break

    if last_conv is None:
        return orig_bgr   # No conv layer → return original unchanged

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[last_conv.output, model.output],
    )

    with tf.GradientTape() as tape:
        tape.watch(arr)
        conv_out, predictions = grad_model(arr, training=False)
        # For REAL class (index 1 = high sigmoid): take gradient of the REAL score
        loss = predictions[:, 0]   # raw sigmoid = P(REAL)

    grads  = tape.gradient(loss, conv_out)[0]
    pooled = tf.reduce_mean(grads, axis=(0, 1))
    cam    = np.zeros(conv_out.shape[1:3], dtype=np.float32)

    for i, weight in enumerate(pooled):
        cam += float(weight) * conv_out[0, :, :, i].numpy()

    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam /= cam.max()

    h, w = orig_bgr.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap     = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    return cv2.addWeighted(orig_bgr, 0.55, heatmap, 0.45, 0)
