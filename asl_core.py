"""Shared by the server and the trainer so the two can never disagree about features or the model file."""
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn as nn

ALPHABET = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
N_LANDMARKS = 21
N_FEATURES = N_LANDMARKS * 3
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("ASL_MODEL", os.path.join(HERE, "asl_model.pth"))
META_PATH = os.path.splitext(MODEL_PATH)[0] + ".json"


def normalize_landmarks(points) -> np.ndarray:
    """21 MediaPipe landmarks (x, y, z) -> a 63-vector that ignores where the hand is and how big it looks.

    Raw landmark coordinates are image positions, so the same sign gives different numbers when the hand moves
    or the camera is closer. We move the wrist to the origin and divide by the hand's own size
    (wrist to middle-finger knuckle), which leaves only the hand's shape.
    """
    p = np.asarray(points, dtype=np.float32).reshape(N_LANDMARKS, 3)
    p = p - p[0]
    scale = float(np.linalg.norm(p[9])) or 1.0  # landmark 9 = middle-finger MCP
    return (p / scale).reshape(-1)


class ASLNet(nn.Module):
    """One hand pose in, 26 letter logits out. A pose is a single frame, so a plain MLP is the right shape
    (the old version fed an LSTM a sequence of length one)."""

    def __init__(self, hidden: int = 128, n_classes: int = len(ALPHABET), dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_model(model_path: str = MODEL_PATH, meta_path: str | None = None):
    """Return (net, meta), or (None, reason). Never returns an untrained network."""
    meta_path = meta_path or os.path.splitext(model_path)[0] + ".json"
    if not os.path.exists(model_path):
        return None, "no trained model file (asl_model.pth): run train_model.py"
    if not os.path.exists(meta_path):
        return None, "model file has no metadata (asl_model.json)"
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("sha256") != sha256(model_path):
            return None, "model file does not match its recorded checksum"
        net = ASLNet(hidden=int(meta.get("hidden", 128)))
        net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        net.eval()
        return net, meta
    except Exception as exc:  # corrupt file, wrong shapes, bad JSON
        return None, f"could not load model: {exc}"
