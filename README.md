# Real-Time Sign Language Translator

Flask web app that reads a webcam frame, finds a hand with MediaPipe, and classifies the hand pose into a letter (A-Z) with a small PyTorch network. Recognised letters can be composed into a message, and chat history is stored in SQLite.

## Important: no trained weights are included

The repository ships **no trained model**. Without weights the app falls back to a randomly initialised network, so predictions are not meaningful until you train one. `train_model.py` uses a real image dataset only if an `asl_dataset/` folder exists; otherwise it trains on **synthetic data**, which will not recognise real signs. For real use, supply a labelled ASL dataset and retrain.

## Run

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
python app.py                                        # http://127.0.0.1:5000
```

`mediapipe` is pinned to `<0.10.20` because `app.py` uses the legacy `mp.solutions` API.

Environment variables: `HOST` (default `127.0.0.1`), `PORT` (default `5000`), `FLASK_DEBUG=1` to enable debug mode (off by default).

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web UI (`index.html`) |
| `/api/detect` | POST | Detect a hand in an image and return the predicted letter (reports "No hand detected" when none is found) |
| `/api/save_chat`, `/api/get_chat_history` | POST, GET | Store and read chat messages |
| `/api/train_model` | POST | Trigger training |
| `/api/model_info` | GET | Model architecture and class count |
| `/api/health` | GET | Health check |

## Train

```bash
python train_model.py
```

Place a labelled dataset in `asl_dataset/` (one folder per letter) to train on real images; without it the script generates synthetic data.

## Notes

- `sign_language.db` (SQLite chat history) is tracked in the repo; avoid committing real conversations.
- Letter-level recognition only: no words, no motion signs, and accuracy has not been measured.
