"""
app.py  –  DeepGuard Deepfake Detection System
==============================================
VERSION 3.0

Run:
    python app.py
Then open:  http://127.0.0.1:5000

Requires: deepfake_model_v2.h5 in the same folder.
If missing, run: python train.py first.
"""

import os
import sys
import json
import uuid
import traceback
from datetime import datetime

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from predict_utils import (
    load_model,
    predict,
    multi_run_consistency,
    prediction_timeline,
    threshold_impact,
    image_quality,
    face_coverage,
    generate_gradcam,
)

# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB

UPLOAD_FOLDER  = os.path.join("static", "uploads")
GRADCAM_FOLDER = os.path.join("static", "gradcam")
HISTORY_FILE   = os.path.join("static", "history.json")
ALLOWED_EXTS   = {"jpg", "jpeg", "png", "webp", "bmp"}

for folder in (UPLOAD_FOLDER, GRADCAM_FOLDER):
    os.makedirs(folder, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL — hard fail if missing
# ─────────────────────────────────────────────────────────────
MODEL_PATH = "deepfake_model_v2.h5"   # ← must match what train.py saves

try:
    model = load_model(MODEL_PATH)
except (FileNotFoundError, RuntimeError) as e:
    print(e)
    print("\n[DeepGuard] Run 'python train.py' first, then restart app.py\n")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTS

def load_history() -> list:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
    return []

def save_history(entry: dict) -> None:
    history = load_history()
    history.insert(0, entry)
    history = history[:20]
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)
    except IOError:
        pass


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", history=load_history())


@app.route("/predict", methods=["POST"])
def predict_route():
    """
    AJAX endpoint.
    Receives an image, runs deterministic model inference,
    returns JSON with all analysis results.

    Label convention (fixed in v3.0):
      sigmoid output >= 0.5  →  REAL  (class 1, alphabetically second)
      sigmoid output  < 0.5  →  FAKE  (class 0, alphabetically first)

    The confidence_pos in the response maps pred to a 0-100% scale:
      0%   = perfectly REAL (pred=1.0, real_conf=100%)
      100% = perfectly FAKE (pred=0.0, fake_conf=100%)
    This drives the spectrum bar in the UI.
    """
    # ── Validate ───────────────────────────────────────────────
    if "file" not in request.files:
        return jsonify({"error": "No file received."}), 400
    file = request.files["file"]
    if not file or not file.filename.strip():
        return jsonify({"error": "No file selected."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": f"Unsupported type. Use: {', '.join(sorted(ALLOWED_EXTS)).upper()}"}), 400

    # ── Save ───────────────────────────────────────────────────
    uid       = uuid.uuid4().hex[:10]
    ext       = file.filename.rsplit(".", 1)[1].lower()
    filename  = secure_filename(f"{uid}.{ext}")
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)

    try:
        # ── Core prediction ────────────────────────────────────
        result, real_conf, fake_conf, pred = predict(model, file_path)

        # ── Extended analysis ──────────────────────────────────
        consistency = multi_run_consistency(model, file_path)
        timeline    = prediction_timeline(model, file_path)
        threshold   = threshold_impact(pred)
        quality     = image_quality(file_path)
        face_cov    = face_coverage(file_path)

        # ── Grad-CAM ───────────────────────────────────────────
        gradcam_name = f"gc_{uid}.jpg"
        gradcam_path = os.path.join(GRADCAM_FOLDER, gradcam_name)
        gradcam_ok   = generate_gradcam(model, file_path, gradcam_path)
        gradcam_url  = f"/static/gradcam/{gradcam_name}" if gradcam_ok else None

        # ── Build response ─────────────────────────────────────
        timestamp = datetime.now().strftime("%d %b %Y, %I:%M %p")

        # confidence_pos: 0 = fully REAL, 100 = fully FAKE
        # pred=1.0 (REAL) → pos=0   pred=0.0 (FAKE) → pos=100
        confidence_pos = round((1.0 - pred) * 100, 2)

        payload = {
            "result":         result,
            "real_conf":      real_conf,
            "fake_conf":      fake_conf,
            "confidence_pos": confidence_pos,
            "consistency":    consistency,
            "timeline":       timeline,
            "threshold":      threshold,
            "quality":        quality,
            "face_cover":     face_cov,
            "image_url":      f"/static/uploads/{filename}",
            "gradcam_url":    gradcam_url,
            "timestamp":      timestamp,
        }

        save_history({
            "filename":  filename,
            "result":    result,
            "real_conf": real_conf,
            "fake_conf": fake_conf,
            "timestamp": timestamp,
            "image_url": payload["image_url"],
        })

        return jsonify(payload)

    except Exception:
        traceback.print_exc()
        if os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({"error": "Prediction failed. See server console."}), 500


@app.route("/history")
def history_route():
    return jsonify(load_history())


@app.route("/clear-history", methods=["POST"])
def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    return jsonify({"ok": True})


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════╗
║   DeepGuard v3.0  –  Deepfake Detection System       ║
║   http://127.0.0.1:5000                              ║
║   Labels: sigmoid≥0.5 = REAL  |  sigmoid<0.5 = FAKE ║
╚══════════════════════════════════════════════════════╝
""")
    app.run(debug=True, host="0.0.0.0", port=5000)
