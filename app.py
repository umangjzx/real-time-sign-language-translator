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
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from asl_core import ALPHABET, HERE, load_verified_model, normalize_landmarks

MAX_IMAGE_BYTES = 2_000_000
DATABASE = os.environ.get("ASL_DB", os.path.join(HERE, "sign_language.db"))
DB_LOCK = Lock()

app = FastAPI(title="Sign Language Translator")
# Only pages served from this machine may call the API (the UI is served by this app itself).
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class DetectRequest(BaseModel):
    image: str  # data URL or bare base64 of a JPEG/PNG frame


class ChatMessage(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    confidence: float = 0.0
    session_id: str = Field(default="default", max_length=64)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v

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


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


# Plain `def` endpoints run in FastAPI's thread pool, which is what we want for CPU-bound MediaPipe and torch work.
@app.post("/api/detect")
def detect_sign(req: DetectRequest):
    try:
        bgr = decode_image(req.image)
    except Exception:
        raise HTTPException(status_code=400, detail="could not decode image")

    points = extract_landmarks(bgr)
    if points is None:
        return {"success": True, "landmarks_detected": False, "prediction": None, "confidence": 0.0,
                "model_loaded": MODEL is not None, "message": "No hand detected"}
    if MODEL is None:
        return {"success": True, "landmarks_detected": True, "prediction": None, "confidence": 0.0,
                "model_loaded": False, "message": f"Hand found, but no trained model is loaded: {MODEL_INFO}"}
    letter, conf, top3 = predict_letter(points)
    return {"success": True, "landmarks_detected": True, "prediction": letter, "confidence": conf,
            "top3": top3, "model_loaded": True}


@app.post("/api/save_chat")
def save_chat(msg: ChatMessage):
    with DB_LOCK, sqlite3.connect(DATABASE) as conn:
        conn.execute("INSERT INTO chat_history (session_id, text, confidence) VALUES (?, ?, ?)",
                     (msg.session_id, msg.text, msg.confidence))
    return {"success": True}


@app.get("/api/get_chat_history")
def get_chat_history(session_id: str = "default"):
    with DB_LOCK, sqlite3.connect(DATABASE) as conn:
        rows = conn.execute(
            "SELECT text, confidence, timestamp FROM chat_history WHERE session_id = ? "
            "ORDER BY id DESC LIMIT 50", (session_id,)).fetchall()
    return {"success": True, "history": [{"text": t, "confidence": c, "timestamp": ts} for t, c, ts in rows]}


@app.get("/api/model_info")
def model_info():
    if MODEL is None:
        return {"success": True, "model_loaded": False, "reason": MODEL_INFO}
    return {"success": True, "model_loaded": True, "classes": len(ALPHABET),
            "parameters": sum(p.numel() for p in MODEL.parameters()),
            "held_out": MODEL_INFO.get("held_out"), "note": MODEL_INFO.get("note")}


@app.get("/api/health")
def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat(),
            "model_loaded": MODEL is not None, "database": os.path.exists(DATABASE)}


init_database()

if __name__ == "__main__":
    # Listens on localhost unless HOST says otherwise. `uvicorn app:app` works too.
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
