"""Train the letter classifier from a folder of labelled hand images and report honest held-out results.

    python train_model.py path/to/asl_dataset        # one sub-folder per letter: A/, B/, ... Z/

Landmarks are extracted once with MediaPipe and cached next to the dataset. Images where no hand is found are
dropped and counted. The held-out numbers come from images the model never trained on, but a random split cannot
rule out near-duplicate photos of the same person across splits, so treat them as an upper bound for new users.
"""
import json
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn

from asl_core import ALPHABET, HERE, MODEL_PATH, META_PATH, ASLNet, N_FEATURES, normalize_landmarks, sha256

SEED = 0
EPOCHS = 60
HIDDEN = 128


def extract(dataset_dir: str):
    cache = os.path.join(dataset_dir, "landmarks_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["raw"], z["y"], int(z["total"])
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    raw, y, total = [], [], 0
    for idx, letter in enumerate(ALPHABET):
        folder = os.path.join(dataset_dir, letter)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            total += 1
            img = cv2.imread(os.path.join(folder, name))
            if img is None:
                continue
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                pts = [[l.x, l.y, l.z] for l in res.multi_hand_landmarks[0].landmark]
                raw.append(np.array(pts, dtype=np.float32).reshape(-1))
                y.append(idx)
        print(f"  {letter}: {sum(1 for v in y if v == idx)} with a hand", flush=True)
    raw, y = np.stack(raw), np.array(y, dtype=np.int64)
    np.savez(cache, raw=raw, y=y, total=total)
    return raw, y, total


def stratified_split(y, rng, fracs=(0.7, 0.15, 0.15)):
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        a, b = int(len(idx) * fracs[0]), int(len(idx) * (fracs[0] + fracs[1]))
        tr += idx[:a].tolist(); va += idx[a:b].tolist(); te += idx[b:].tolist()
    return np.array(tr), np.array(va), np.array(te)


def drop_near_duplicates(X, y, tol=0.02):
    """Keep one of any same-letter pair of poses closer than tol (normalised units): web-scraped sets repeat frames."""
    keep = np.ones(len(X), bool)
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        for a in range(len(ids)):
            if not keep[ids[a]]:
                continue
            d = np.linalg.norm(X[ids[a + 1:]] - X[ids[a]], axis=1)
            keep[ids[a + 1:][d < tol]] = False
    return keep


def mirror(Xn):
    """Flip x so the model sees left and right hands (and mirrored webcams) alike."""
    m = Xn.reshape(-1, 21, 3).copy()
    m[:, :, 0] *= -1
    return m.reshape(-1, N_FEATURES)


def fit(Xtr, ytr, Xva, yva):
    torch.manual_seed(SEED)
    net = ASLNet(hidden=HIDDEN)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    lossf = nn.CrossEntropyLoss()
    Xa, ya = np.concatenate([Xtr, mirror(Xtr)]), np.concatenate([ytr, ytr])
    Xt, yt = torch.tensor(Xa), torch.tensor(ya)
    best, state = 1e9, None
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]
            noisy = Xt[b] + 0.01 * torch.randn_like(Xt[b])
            opt.zero_grad(); lossf(net(noisy), yt[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(torch.tensor(Xva)), torch.tensor(yva)).item()
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return net


def main(dataset_dir):
    t0 = time.time()
    np.random.seed(SEED)
    raw, y, total = extract(dataset_dir)
    X = np.stack([normalize_landmarks(r) for r in raw]).astype(np.float32)
    print(f"images {total}, hand found in {len(y)} ({len(y) / total:.1%})")

    keep = drop_near_duplicates(X, y)
    print(f"near-duplicate poses removed: {int((~keep).sum())}")
    X, y = X[keep], y[keep].astype(np.int64)

    rng = np.random.default_rng(SEED)
    tr, va, te = stratified_split(y, rng)
    net = fit(X[tr], y[tr], X[va], y[va])
    with torch.no_grad():
        logits = net(torch.tensor(X[te]))
        probs = torch.softmax(logits, 1).numpy()
    pred = probs.argmax(1)
    acc = float((pred == y[te]).mean())

    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    lr = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
    knn = KNeighborsClassifier(5).fit(X[tr], y[tr])
    # Confidence gate: how accurate is the model when it is at least this sure?
    conf = probs.max(1)
    gate = {}
    for t in (0.5, 0.7, 0.9):
        m = conf >= t
        gate[str(t)] = {"answered": round(float(m.mean()), 3), "accuracy_when_answered": round(float((pred[m] == y[te][m]).mean()), 3) if m.any() else None}
    per_class = {ALPHABET[c]: round(float((pred[y[te] == c] == c).mean()), 3) for c in np.unique(y[te])}
    confused = {}
    for t, p in zip(y[te], pred):
        if t != p:
            k = f"{ALPHABET[t]}->{ALPHABET[p]}"
            confused[k] = confused.get(k, 0) + 1
    report = {
        "test_images": int(len(te)),
        "chance": round(1 / len(np.unique(y)), 3),
        "knn_k5_accuracy": round(float(knn.score(X[te], y[te])), 3),
        "logistic_accuracy": round(float(lr.score(X[te], y[te])), 3),
        "mlp_accuracy": round(acc, 3),
        "confidence_gate": gate,
        "worst_letters": dict(sorted(per_class.items(), key=lambda kv: kv[1])[:5]),
        "top_confusions": dict(sorted(confused.items(), key=lambda kv: -kv[1])[:6]),
    }
    print(json.dumps(report, indent=2))

    torch.save(net.state_dict(), MODEL_PATH)
    meta = {"sha256": sha256(MODEL_PATH), "hidden": HIDDEN, "alphabet": ALPHABET,
            "images_total": total, "hand_found": int(len(keep)), "trained_on": int(len(tr)),
            "held_out": report, "note": "random split of one image dataset; optimistic for unseen people and cameras"}
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {MODEL_PATH} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
