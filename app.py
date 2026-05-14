"""
Car Damage Detection using YOLOv8
Flask web app for real-time vehicle damage detection and classification.
Upload an image → get back annotated results with detected damage classes.
"""

import io
import os
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from PIL import Image

app = Flask(__name__)

# ── Model Configuration ────────────────────────────────────────────────────────
MODEL_PATH   = os.getenv("MODEL_PATH", "models/car_damage_yolov8.pt")
CONF_THRESH  = float(os.getenv("CONF_THRESH", 0.4))
DAMAGE_CLASSES = ["dent", "scratch", "broken_glass", "broken_light", "flat_tire"]

# Lazy-load model on first request to avoid startup delay
_model = None

def load_model():
    """
    Loads the YOLOv8 model from disk.
    Falls back to a placeholder if the model file doesn't exist yet.
    """
    global _model
    if _model is not None:
        return _model
    try:
        from ultralytics import YOLO
        _model = YOLO(MODEL_PATH)
        print(f"[Model] Loaded YOLOv8 from {MODEL_PATH}")
    except Exception as e:
        print(f"[Model] Could not load model: {e} — running in placeholder mode.")
        _model = None
    return _model


# ── HTML Template ──────────────────────────────────────────────────────────────
INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Car Damage Detector</title>
  <style>
    body { font-family: sans-serif; max-width: 700px; margin: 60px auto; background: #0f0f0f; color: #f0f0f0; }
    h1   { color: #e63f6b; }
    input[type=file] { margin: 16px 0; }
    button { background: #e63f6b; color: white; border: none; padding: 12px 24px;
             border-radius: 8px; font-size: 16px; cursor: pointer; }
    #result { margin-top: 24px; background: #1c1c2b; padding: 16px; border-radius: 12px; }
  </style>
</head>
<body>
  <h1>🚗 Car Damage Detector</h1>
  <p>Upload a vehicle image to detect damage using YOLOv8.</p>
  <form id="uploadForm" enctype="multipart/form-data">
    <input type="file" id="imageInput" name="image" accept="image/*" required>
    <br>
    <button type="submit">Detect Damage</button>
  </form>
  <div id="result"></div>
  <script>
    document.getElementById('uploadForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const formData = new FormData();
      formData.append('image', document.getElementById('imageInput').files[0]);
      document.getElementById('result').innerHTML = 'Analyzing...';
      const res = await fetch('/predict', { method: 'POST', body: formData });
      const data = await res.json();
      document.getElementById('result').innerHTML =
        '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
    });
  </script>
</body>
</html>
"""


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serves the upload UI."""
    return render_template_string(INDEX_HTML)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts a multipart image upload, runs YOLOv8 inference,
    and returns detected damage in JSON format:
      {
        "detections": [
          { "class": "dent", "confidence": 0.87, "bbox": [x1, y1, x2, y2] },
          ...
        ],
        "summary": "2 damage(s) detected: dent, scratch"
      }
    Falls back to a placeholder response if model is not loaded.
    """
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file  = request.files["image"]
    image = Image.open(io.BytesIO(file.read())).convert("RGB")
    img_array = np.array(image)

    model = load_model()

    if model is None:
        # Placeholder response for development without a trained model
        detections = [
            {"class": "dent",    "confidence": 0.91, "bbox": [120, 80, 340, 260]},
            {"class": "scratch", "confidence": 0.76, "bbox": [400, 150, 580, 290]},
        ]
    else:
        results    = model.predict(img_array, conf=CONF_THRESH, verbose=False)
        detections = []
        for box in results[0].boxes:
            detections.append({
                "class":      DAMAGE_CLASSES[int(box.cls)],
                "confidence": round(float(box.conf), 3),
                "bbox":       [round(v, 1) for v in box.xyxy[0].tolist()],
            })

    classes_found = [d["class"] for d in detections]
    summary = (
        f"{len(detections)} damage(s) detected: {', '.join(classes_found)}"
        if detections else "No damage detected."
    )

    return jsonify({"detections": detections, "summary": summary})


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
