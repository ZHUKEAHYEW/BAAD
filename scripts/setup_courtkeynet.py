"""Download the pinned public CourtKeyNet inference checkpoint and verify SHA-256."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import urllib.request


REVISION = "8254e285ed0ed496a96fa4632111c80ffb645998"
BASE_URL = f"https://huggingface.co/Cracked-ANJ/CourtKeyNet/resolve/{REVISION}/"
FILES = {
    "config.yaml": "d93ec1f0a0eae7c0df3daa0e0c5ea0bf0a319b3ed427dbfddee8ab9527548dd8",
    "finetuned/courtkeynet_finetuned.safetensors": "bcee559a41a54198110120931f7e0aa1d56aa83ab7307e86c4819029346cef57",
}


def download_weights(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for remote_name, expected_hash in FILES.items():
        target = destination / Path(remote_name).name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected_hash:
            print(f"Verified: {target}", flush=True)
            continue
        temporary = target.with_suffix(target.suffix + ".download")
        try:
            request = urllib.request.Request(
                BASE_URL + remote_name, headers={"User-Agent": "BAAD-CourtKeyNet"}
            )
            print(f"Downloading: {remote_name}", flush=True)
            digest = hashlib.sha256()
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != expected_hash:
                raise RuntimeError(f"SHA-256 verification failed: {remote_name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print("CourtKeyNet ready. Select 模型预测 · CourtKeyNet in the web UI.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path,
        default=Path(__file__).resolve().parents[1] / "weights/courtkeynet",
    )
    args = parser.parse_args()
    download_weights(args.destination)
