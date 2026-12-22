"""Sign-language letter recogniser: webcam frame in, letter out (hand pose -> A-Z), nothing else.

The server only reports a letter when a trained, checksum-verified model is loaded. Without one it still finds the
hand but says so instead of guessing.
"""
import base64
import io
import os
import sqlite3
from datetime import datetime
from threading import Lock

import cv2
import mediapipe as mp
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image

from asl_core import ALPHABET, HERE, load_verified_model, normalize_landmarks

MAX_IMAGE_BYTES = 2_000_000
DATABASE = os.environ.get("ASL_DB", os.path.join(HERE, "sign_language.db"))
DB_LOCK = Lock()

app = Flask(__name__)
# Only pages served from this machine may call the API (the UI is served by this app itself).
CORS(app, origins=[r"http://localhost(:\d+)?", r"http://127\.0\.0\.1(:\d+)?"])

mp_hands = mp.solutions.hands
# Each request is one independent frame, so detect from scratch every time (the same settings the model was trained with).
# Tracking mode carries landmarks over from the previous frame and breaks when frames arrive irregularly.
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
HANDS_LOCK = Lock()  # one MediaPipe graph, requests arrive on several threads

MODEL, MODEL_INFO = load_verified_model()
print("[MODEL] loaded" if MODEL is not None else f"[MODEL] none: {MODEL_INFO}")


def init_database():
    with DB_LOCK, sqlite3.connect(DATABASE) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chat_history ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, text TEXT, confidence REAL, "
            "timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)"
        )


def extract_landmarks(bgr):
    """First hand's 21 landmarks as a (21, 3) array, or None. Isolated so tests can replace it."""
    with HANDS_LOCK:
        res = hands.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not res.multi_hand_landmarks:
        return None
    return np.array([[l.x, l.y, l.z] for l in res.multi_hand_landmarks[0].landmark], dtype=np.float32)


def predict_letter(points):
    x = torch.tensor(normalize_landmarks(points)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(MODEL(x), dim=1)[0].numpy()
    order = probs.argsort()[::-1][:3]
    return ALPHABET[order[0]], float(probs[order[0]]), [{"letter": ALPHABET[i], "p": round(float(probs[i]), 3)} for i in order]


def decode_image(data_url: str):
    payload = data_url.split(",", 1)[-1]
    raw = base64.b64decode(payload, validate=True)
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("image too large")
    rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.route("/api/detect", methods=["POST"])
def detect_sign():
    data = request.get_json(silent=True) or {}
    if not isinstance(data.get("image"), str):
        return jsonify({"error": "send JSON like {\"image\": \"data:image/jpeg;base64,...\"}"}), 400
    try:
        bgr = decode_image(data["image"])
    except Exception:
        return jsonify({"error": "could not decode image"}), 400

    points = extract_landmarks(bgr)
    if points is None:
        return jsonify({"success": True, "landmarks_detected": False, "prediction": None, "confidence": 0.0,
                        "model_loaded": MODEL is not None, "message": "No hand detected"})
    if MODEL is None:
        return jsonify({"success": True, "landmarks_detected": True, "prediction": None, "confidence": 0.0,
                        "model_loaded": False, "message": f"Hand found, but no trained model is loaded: {MODEL_INFO}"})
    letter, conf, top3 = predict_letter(points)
    return jsonify({"success": True, "landmarks_detected": True, "prediction": letter, "confidence": conf,
                    "top3": top3, "model_loaded": True})


@app.route("/api/save_chat", methods=["POST"])
def save_chat():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", ""))[:2000]
    if not text.strip():
        return jsonify({"error": "text is required"}), 400
    try:
        conf = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        return jsonify({"error": "confidence must be a number"}), 400
    with DB_LOCK, sqlite3.connect(DATABASE) as conn:
        conn.execute("INSERT INTO chat_history (session_id, text, confidence) VALUES (?, ?, ?)",
                     (str(data.get("session_id", "default"))[:64], text, conf))
    return jsonify({"success": True})


@app.route("/api/get_chat_history", methods=["GET"])
def get_chat_history():
    with DB_LOCK, sqlite3.connect(DATABASE) as conn:
        rows = conn.execute(
            "SELECT text, confidence, timestamp FROM chat_history WHERE session_id = ? "
            "ORDER BY id DESC LIMIT 50", (request.args.get("session_id", "default"),)).fetchall()
    return jsonify({"success": True, "history": [{"text": t, "confidence": c, "timestamp": ts} for t, c, ts in rows]})


@app.route("/api/model_info", methods=["GET"])
def model_info():
    if MODEL is None:
        return jsonify({"success": True, "model_loaded": False, "reason": MODEL_INFO})
    return jsonify({"success": True, "model_loaded": True, "classes": len(ALPHABET),
                    "parameters": sum(p.numel() for p in MODEL.parameters()),
                    "held_out": MODEL_INFO.get("held_out"), "note": MODEL_INFO.get("note")})


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat(),
                    "model_loaded": MODEL is not None, "database": os.path.exists(DATABASE)})


init_database()

if __name__ == "__main__":
    # Debug mode exposes an interactive debugger: opt in with FLASK_DEBUG=1; listens on localhost unless HOST says otherwise.
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG", "0") == "1")
