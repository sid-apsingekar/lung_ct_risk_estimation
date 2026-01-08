from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import os
from PIL import Image
from utils.gradcam_utils import generate_gradcam
import base64
import cv2

app = Flask(__name__)
CORS(app)

# =========================
# Grad-CAM Overlay Utility
# =========================
def gradcam_to_base64(image_tensor, heatmap):
    img = (image_tensor[0, :, :, 0] * 255).astype(np.uint8)
    h, w = img.shape

    heatmap = np.nan_to_num(heatmap)
    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (heatmap.max() + 1e-8)
    heatmap = cv2.resize(heatmap, (w, h))

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(img_color, 0.6, heatmap_color, 0.4, 0)

    _, buffer = cv2.imencode(".png", overlay)
    return base64.b64encode(buffer).decode("utf-8")

# =========================
# Load Model
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "cnn_model_v4_xai.keras")

model = tf.keras.models.load_model(MODEL_PATH)

# 🔑 MODEL WARM-UP (MANDATORY FOR GRAD-CAM)
_ = model(tf.zeros((1, 224, 224, 1)))
model.trainable = False

# =========================
# Image Preprocessing
# =========================
def preprocess_image_pil(pil_image):
    image = pil_image.convert("L")
    image = np.array(image).astype("float32")

    min_val = image.min()
    max_val = image.max()
    image = (image - min_val) / (max_val - min_val + 1e-7)

    image = tf.image.resize(image[..., np.newaxis], (224, 224)).numpy()
    image = np.expand_dims(image, axis=0)

    return image

# =========================
# Routes
# =========================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    try:
        image = Image.open(request.files["image"])
    except:
        return jsonify({"error": "Invalid image"}), 400

    image_tensor = preprocess_image_pil(image)
    raw_prob = float(model.predict(image_tensor)[0][0])
    cancer_prob = 1.0 - raw_prob

    if cancer_prob < 0.25:
        risk = "Low risk"
        action = "Routine follow-up recommended."
    elif cancer_prob < 0.60:
        risk = "Moderate risk"
        action = "Further screening may be considered."
    else:
        risk = "High risk"
        action = "Clinical evaluation recommended."

    return jsonify({
        "risk_level": risk,
        "cancer_probability": round(cancer_prob, 4),
        "recommended_action": action,
        "note": "Slice-level lung CT risk estimation. Research use only."
    })

@app.route("/explain", methods=["POST"])
def explain():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    try:
        image = Image.open(request.files["image"])
    except:
        return jsonify({"error": "Invalid image"}), 400

    image_tensor = preprocess_image_pil(image)
    raw_prob = float(model.predict(image_tensor)[0][0])
    cancer_prob = 1.0 - raw_prob

    # 🔒 CONSISTENT RISK LOGIC
    if cancer_prob < 0.25:
        risk = "Low risk"
    elif cancer_prob < 0.60:
        risk = "Moderate risk"
    else:
        risk = "High risk"

    # 🔑 CONFIDENCE GATE FOR GRAD-CAM
    if 0.4 < cancer_prob < 0.6:
        overlay_b64 = None
    else:
        heatmap = generate_gradcam(model, image_tensor)
        overlay_b64 = gradcam_to_base64(image_tensor, heatmap)

    return jsonify({
        "prediction": "Cancer" if cancer_prob >= 0.6 else "Normal",
        "confidence": round(cancer_prob, 4),
        "risk_level": risk,
        "gradcam_overlay": overlay_b64,
        "note": "Grad-CAM highlights regions influencing the model. Research use only."
    })

if __name__ == "__main__":
    app.run(debug=True)
