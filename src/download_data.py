"""Download the credit card fraud dataset (about 150 MB) and verify its checksum.

Run:  python -m src.download_data
Set FRAUD_DATA_DIR to store the file somewhere other than data/raw.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.getenv("FRAUD_DATA_DIR", ROOT / "data" / "raw"))
DATA_PATH = RAW / "creditcard.csv"
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> Path:
    if DATA_PATH.exists():
        return DATA_PATH
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = DATA_PATH.with_suffix(".part")
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, tmp)
    digest = sha256(tmp)
    if digest != SHA256:
        tmp.unlink()
        raise RuntimeError(f"Checksum mismatch ({digest}); file removed.")
    tmp.replace(DATA_PATH)
    return DATA_PATH


if __name__ == "__main__":
    print(main())
