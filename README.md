# Real-Time Sign Language Translator

A webcam page that recognises the **static letters of the ASL alphabet** (hand pose to A-Z). MediaPipe finds the hand
in a frame, the 21 landmarks are normalised for position and size, and a small PyTorch network picks the letter.
Letters you hold are typed into a message you can edit, save and read aloud.

**Scope, plainly:** single hand, one letter at a time. No words, no sentences, no motion. J and Z are signed with
movement in real ASL, so a still frame of them is only an approximation.

## How it works

```
browser webcam -> 320px JPEG every 100-1000 ms -> POST /api/detect
   -> MediaPipe Hands (1 hand, 21 landmarks) -> normalise (wrist at origin, divide by hand size)
   -> MLP 63 -> 128 -> 64 -> 26 -> letter + confidence + top 3
```

A letter is typed only after the same prediction repeats three frames in a row above the confidence slider, and not
again until the hand leaves or the letter changes.

**No guessing without a model.** The server loads `asl_model.pth` only if its checksum matches `asl_model.json`.
Otherwise it still finds the hand but reports `model_loaded: false` and the page says "No trained model loaded".
It never returns letters from an untrained network.

## Architecture

```mermaid
flowchart LR
    subgraph browser["Browser (index.html)"]
        Cam["Webcam via getUserMedia"]
        UI["Letter buffer, message editor<br/>speechSynthesis"]
    end
    subgraph server["FastAPI app (app.py)"]
        Detect["POST /api/detect"]
        Chat["POST /api/save_chat<br/>GET /api/get_chat_history"]
        Info["GET /api/model_info<br/>GET /api/health"]
        MP["MediaPipe Hands<br/>21 landmarks"]
        Core["asl_core.py<br/>normalize_landmarks, ASLNet"]
    end
    Weights[("asl_model.pth + asl_model.json")]
    DB[("SQLite sign_language.db<br/>chat_history")]
    HF["Hugging Face dataset<br/>fetch_dataset.py"]
    Train["train_model.py"]

    Cam --> UI
    UI -->|"JPEG frame"| Detect
    Detect --> MP
    MP --> Core
    Core -->|"letter, confidence, top 3"| Detect
    Detect -->|"JSON"| UI
    Core -->|"loads if checksum matches"| Weights
    UI -->|"save message"| Chat
    Chat --> DB
    UI --> Info
    HF -->|"asl_dataset"| Train
    Train -->|"writes"| Weights
```

* **Web UI**: `index.html` (camera capture, calls `/api/detect` and `/api/save_chat`, text-to-speech)
* **API and hand detection**: `app.py` (endpoints, MediaPipe, SQLite chat history)
* **Model and features**: `asl_core.py` (`normalize_landmarks`, `ASLNet`, checksum-verified `load_verified_model`)
* **Training pipeline**: `fetch_dataset.py` (downloads the dataset) and `train_model.py` (writes the model files)

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python fetch_dataset.py                                  # 75 MB, 10,873 labelled photos -> ./asl_dataset
python train_model.py asl_dataset                        # about 10 minutes on a laptop CPU, mostly landmark extraction
python app.py                                            # http://127.0.0.1:5000  (or: uvicorn app:app)
```

Or train on your own photos: one folder per letter (`A/`, `B/`, ... `Z/`). `mediapipe` is pinned below 0.10.20
because the code uses its legacy `mp.solutions` API.

Environment: `HOST` (default `127.0.0.1`), `PORT` (5000), `ASL_MODEL`, `ASL_DB`. Interactive API docs are at `/docs`.

## Measured results

Trained on `Marxulia/asl_sign_languages_alphabets_v03` (web photos, A-Z, about 400 per letter). MediaPipe found a hand
in **77.3%** of the images (8,409 of 10,873); the rest are skipped in training and would show "Show your hand" live.
Held-out test: 1,275 images the model never trained on (70/15/15 split per letter).

| Model | Accuracy |
|---|---|
| Guessing | 3.8% |
| Logistic regression on the same features | 66.5% |
| k-nearest-neighbours (k=5) | 79.7% |
| **MLP (shipped)** | **95.4%** |

When the model is at least 70% sure it answers 93% of the time and is right 97.8% of those; at 90% it answers 81% and
is right 99.4%. Weakest letters: Z 81%, Q 84%, X 88%, N 90%, U 90%. Most common mix-ups: N/M, U/R, Q/G, D/O.

**Read these numbers as an upper bound.** The split is random within one photo collection, so the same person, hand
and background can appear in both train and test, and I could not check for that. Real webcams, other skin tones,
lighting and camera angles are not covered, and I have not tested the page with a live camera. The API was checked on
sample images (106 of 110 detected hands classified correctly, including at the page's 320px size), but those images
may have been in training, so that is a plumbing check, not an accuracy figure.

**Licence note:** the dataset card declares no licence, so this repository ships neither the images nor weights trained
on them. Run the three commands above to produce your own model.

## What changed from the first version

The page never called the server: it picked a random letter and a random "60-100%" confidence on a timer. The server
returned predictions from random weights when no model file existed, fed an LSTM a sequence of length one, used raw
image coordinates as features, and the training endpoint was a placeholder that reported success. All of that is
replaced, and the chat database is no longer tracked in git.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web UI |
| `/api/detect` | POST | `{"image": "data:image/jpeg;base64,..."}` -> hand found?, letter, confidence, top 3, `model_loaded` (400 undecodable image, 422 wrong request shape) |
| `/api/save_chat`, `/api/get_chat_history` | POST, GET | Store and read saved messages |
| `/api/model_info` | GET | Whether a model is loaded and its held-out results |
| `/api/health` | GET | Health check |

## Tests

```bash
pytest -q        # features, model loading and checksum guard, API behaviour, input validation, CORS
```

FastAPI + pydantic request models. CORS allows only localhost origins. Images over 2 MB are refused.
