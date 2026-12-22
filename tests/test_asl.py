import base64
import io
import json
import os
import sys
import tempfile

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_tmp = tempfile.mkdtemp()
os.environ["ASL_DB"] = os.path.join(_tmp, "t.db")           # never touch the real chat database
os.environ["ASL_MODEL"] = os.path.join(_tmp, "none.pth")    # start with no model

import app as server  # noqa: E402
from asl_core import ALPHABET, ASLNet, load_verified_model, normalize_landmarks, sha256  # noqa: E402


def hand(seed=0):
    return np.random.default_rng(seed).uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)


def data_url(size=(32, 32), fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 80, 60)).save(buf, fmt)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture()
def client():
    return TestClient(server.app)


# ---- features -------------------------------------------------------------------------------------------------
def test_normalisation_ignores_position_and_size():
    p = hand(1)
    moved_and_scaled = p * 2.5 + np.array([0.3, -0.2, 0.1], dtype=np.float32)
    assert np.allclose(normalize_landmarks(p), normalize_landmarks(moved_and_scaled), atol=1e-5)


def test_normalisation_shape_wrist_origin_and_unit_hand_size():
    v = normalize_landmarks(hand(2))
    assert v.shape == (63,) and np.allclose(v[:3], 0)
    assert np.isclose(np.linalg.norm(v.reshape(21, 3)[9]), 1.0, atol=1e-5)


def test_degenerate_hand_does_not_divide_by_zero():
    assert np.isfinite(normalize_landmarks(np.zeros((21, 3)))).all()


# ---- model loading --------------------------------------------------------------------------------------------
def save_model(tmp_path, tamper=False, write_meta=True):
    path = tmp_path / "m.pth"
    torch.manual_seed(0)
    torch.save(ASLNet(hidden=128).state_dict(), path)
    if write_meta:
        (tmp_path / "m.json").write_text(json.dumps({"sha256": sha256(str(path)), "hidden": 128}))
    if tamper:
        with open(path, "ab") as f:
            f.write(b"x")
    return str(path)


def test_missing_model_is_reported_not_faked(tmp_path):
    net, why = load_verified_model(str(tmp_path / "absent.pth"))
    assert net is None and "train_model.py" in why


def test_model_without_metadata_or_with_wrong_checksum_is_rejected(tmp_path):
    assert load_verified_model(save_model(tmp_path, write_meta=False))[0] is None
    other = tmp_path / "x"; other.mkdir()
    assert load_verified_model(save_model(other, tamper=True))[0] is None


def test_verified_model_loads(tmp_path):
    net, meta = load_verified_model(save_model(tmp_path))
    assert net is not None and meta["hidden"] == 128
    assert net(torch.zeros(2, 63)).shape == (2, 26)


# ---- API ------------------------------------------------------------------------------------------------------
def test_health_and_model_info_say_no_model(client):
    assert client.get("/api/health").json()["model_loaded"] is False
    info = client.get("/api/model_info").json()
    assert info["model_loaded"] is False and info["reason"]


def test_no_hand_detected(client, monkeypatch):
    monkeypatch.setattr(server, "extract_landmarks", lambda bgr: None)
    r = client.post("/api/detect", json={"image": data_url()}).json()
    assert r["landmarks_detected"] is False and r["prediction"] is None


def test_hand_without_model_gives_no_letter(client, monkeypatch):
    monkeypatch.setattr(server, "extract_landmarks", lambda bgr: hand())
    monkeypatch.setattr(server, "MODEL", None)
    r = client.post("/api/detect", json={"image": data_url()}).json()
    assert r["landmarks_detected"] is True and r["prediction"] is None and r["model_loaded"] is False


def test_hand_with_model_returns_letter_and_top3(client, monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(server, "extract_landmarks", lambda bgr: hand())
    monkeypatch.setattr(server, "MODEL", ASLNet().eval())
    r = client.post("/api/detect", json={"image": data_url()}).json()
    assert r["prediction"] in ALPHABET and 0 < r["confidence"] <= 1 and len(r["top3"]) == 3
    assert r["top3"][0]["letter"] == r["prediction"]


@pytest.mark.parametrize("body", [{}, {"image": 5}, {"image": None}])
def test_wrong_request_shape_is_422(client, body):
    assert client.post("/api/detect", json=body).status_code == 422


def test_non_json_body_is_422(client):
    assert client.post("/api/detect", content="x").status_code == 422


@pytest.mark.parametrize("image", ["not base64 !!", "data:image/jpeg;base64,AAAA", ""])
def test_undecodable_images_are_400(client, image):
    r = client.post("/api/detect", json={"image": image})
    assert r.status_code == 400 and r.json()["detail"] == "could not decode image"


def test_oversized_image_is_rejected(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_IMAGE_BYTES", 10)
    assert client.post("/api/detect", json={"image": data_url()}).status_code == 400


def test_chat_round_trip_and_validation(client):
    assert client.post("/api/save_chat", json={"text": "  "}).status_code == 422
    assert client.post("/api/save_chat", json={"text": ""}).status_code == 422
    assert client.post("/api/save_chat", json={"text": "x" * 2001}).status_code == 422
    assert client.post("/api/save_chat", json={"text": "hi", "confidence": "x"}).status_code == 422
    assert client.post("/api/save_chat", json={"text": "HELLO", "confidence": 0.9, "session_id": "s1"}).status_code == 200
    h = client.get("/api/get_chat_history?session_id=s1").json()["history"]
    assert h[0]["text"] == "HELLO" and h[0]["confidence"] == 0.9
    assert client.get("/api/get_chat_history?session_id=other").json()["history"] == []


def test_cors_allows_localhost_only(client):
    ok = client.options("/api/detect", headers={"Origin": "http://localhost:5000", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5000"
    bad = client.options("/api/detect", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers
    sneaky = client.options("/api/detect", headers={"Origin": "http://localhost.evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in sneaky.headers


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "/api/detect" in r.text
