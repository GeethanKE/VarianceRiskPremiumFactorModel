"""Fetch immutable versions where available, otherwise require an exact byte match."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

SOURCES = {
    "data_IV_USA.csv": (
        "https://huggingface.co/datasets/gauss314/options-IV-SP500/resolve/34f269b94a2680054d327a8f3c303facc7c7ed3f/data_IV_USA.csv",
        "75f36dce62c648e87a5d1bce77015b02179be49d3d60dc3c8f2fed6222bbe2cb",
    ),
    "equities.zip": (
        "https://huggingface.co/datasets/EduDevCommons/SP-500-Complete-Historical-Dataset/resolve/bb56964e8bd561a794b180bac1b767665aa8f091/S%26P%20500%20Complete%20Historical%20Dataset.zip",
        "fdc021df9e904b38d4f62d3a33017c76a6d3b4f17b9ded200c3cebdf01a4d84b",
    ),
    "vix_sample": (
        "https://datashop.cboe.com/download/sample/224",
        "7e4dc4eeea59b249b3e8a04652a5d02d0ff6aae029ae74d83b2d56ee068da3d4",
    ),
}


def verified(root, name):
    path = Path(root) / name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SOURCES[name][1]:
        raise ValueError(f"{name} differs from the research snapshot")
    return path


if __name__ == "__main__":
    root = Path("inputs")
    root.mkdir(exist_ok=True)
    for name, (url, sha) in SOURCES.items():
        path = root / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            with urlopen(url, timeout=120) as response, tmp.open("wb") as sink:
                while chunk := response.read(1024 * 1024):
                    if sink.tell() + len(chunk) > 600_000_000:
                        raise ValueError("unexpected file size")
                    sink.write(chunk)
            with tmp.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    raise ValueError(f"{name} changed at source")
            tmp.rename(path)
        print(verified(root, name))
