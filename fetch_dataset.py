"""Download a public ASL alphabet image dataset and unpack it into one folder per letter.

    python fetch_dataset.py [target_dir]        # default: ./asl_dataset  (about 75 MB download)

Source: https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03 (10,873 labelled photos, A-Z).
The dataset card declares no licence, so it is downloaded to your machine for your own training and is not
redistributed by this repository (nor are weights trained on it; see README).
"""
import hashlib
import io
import os
import sys
import urllib.request

import pyarrow.parquet as pq

URL = ("https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03/"
       "resolve/main/data/train-00000-of-00001.parquet")
EXPECTED_BYTES = 74_234_826


def main(target: str) -> None:
    os.makedirs(target, exist_ok=True)
    parquet = os.path.join(target, "train.parquet")
    if not os.path.exists(parquet) or os.path.getsize(parquet) != EXPECTED_BYTES:
        print("downloading 74 MB ...")
        urllib.request.urlretrieve(URL, parquet)
    if os.path.getsize(parquet) != EXPECTED_BYTES:
        sys.exit("download is not the expected size; try again")
    table = pq.read_table(parquet).to_pylist()
    seen, kept = set(), 0
    for i, row in enumerate(table):
        raw = row["image"]["bytes"]
        digest = hashlib.md5(raw).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        letter = chr(ord("A") + int(row["label"]))
        folder = os.path.join(target, letter)
        os.makedirs(folder, exist_ok=True)
        ext = "png" if raw[:4] == b"\x89PNG" else "jpg"
        with open(os.path.join(folder, f"{i}.{ext}"), "wb") as f:
            f.write(raw)
        kept += 1
    print(f"unpacked {kept} images into {target}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "asl_dataset")
