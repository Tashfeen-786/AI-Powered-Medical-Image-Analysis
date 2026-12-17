"""
Reproducible public dataset downloader for Kermany et al. (2018) Chest X-Ray (Pneumonia).

Source Mirror: https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia
Original DOI:  https://doi.org/10.17632/rscbjbr9sj.2 (Mendeley Data V2)
License:       CC BY 4.0 (Attribution 4.0 International)
No account or API key required.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("MEDICAL_AI_CACHE_DIR", Path.home() / ".cache")) / "hf_raw"
BASE_URL = "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/main/data"

SHARDS = [
    "test-00000-of-00001.parquet",
    "validation-00000-of-00001.parquet",
    "train-00000-of-00007.parquet",
    "train-00001-of-00007.parquet",
    "train-00002-of-00007.parquet",
    "train-00003-of-00007.parquet",
    "train-00004-of-00007.parquet",
    "train-00005-of-00007.parquet",
    "train-00006-of-00007.parquet",
]


def download_file(url: str, dest: Path) -> None:
    print(f"Downloading {dest.name} ...", flush=True)
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"  Saved {dest} ({dest.stat().st_size / (1024**2):.1f} MB)", flush=True)


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name in SHARDS:
        dest = CACHE_DIR / name
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"Already downloaded: {name}")
            continue
        download_file(f"{BASE_URL}/{name}", dest)
    print("\nAll shards downloaded successfully.")
    print("Next step: python scripts/prepare_and_inspect_dataset.py")


if __name__ == "__main__":
    main()
