"""Install the pinned MDS06 contact checkpoint without importing upstream code."""
from pathlib import Path
import hashlib
import urllib.request

REVISION = "492556b03470c465298837be000d89948be3aec1"
SHA256 = "33d0b8586753b23818382a6f5f493dca17fe6b19a9062f9211760ae0b13f8e3d"
URL = f"https://raw.githubusercontent.com/bryanlje/mds06-backend/{REVISION}/models/contact_model.pth"


def main():
    destination = Path(__file__).resolve().parents[1] / "weights/contact/contact_model.pth"
    data = urllib.request.urlopen(URL, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError("击球检测权重校验失败")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
