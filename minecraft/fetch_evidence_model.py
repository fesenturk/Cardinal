"""Fetch the public, pinned CPU NLI model used for local evidence review."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

MODEL = "cross-encoder/nli-deberta-v3-small"
REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
DEST = Path(__file__).resolve().parents[1] / "artifacts/embodied-action-policy/nli"
FILES = {
    "onnx/model_quint8_avx2.onnx": (
        172503005,
        "sha256",
        "03c2221313dc0c3eac9cec1f746d1319d33f2c2901fcce1c0f08f4daac9b6dae",
    ),
    "tokenizer.json": (8656624, "git", "12cc2e86bad0e731393847b017b32a7405ebd4f8"),
    "config.json": (1052, "git", "69a0f734d3ab525dc1eb951b46f1d0f7dd52230c"),
    "README.md": (2864, "git", "e0d26329f017dc3a92f03a99578a92fdee6c9837"),
}


def matches(path, size, kind, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = (
        hashlib.sha256()
        if kind == "sha256"
        else hashlib.sha1(f"blob {size}\0".encode())
    )
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def fetch(model, revision, dest, files):
    dest.mkdir(parents=True, exist_ok=True)
    for name, signature in files.items():
        target = dest / Path(name).name
        if matches(target, *signature):
            continue
        partial = target.with_suffix(".partial")
        with (
            urlopen(
                f"https://huggingface.co/{model}/resolve/{revision}/{name}", timeout=90
            ) as src,
            partial.open("wb") as dst,
        ):
            for block in iter(lambda: src.read(1 << 20), b""):
                dst.write(block)
        if not matches(partial, *signature):
            raise ValueError(f"Checksum mismatch for {name}")
        partial.replace(target)
        print(target.name, target.stat().st_size, flush=True)


def main():
    fetch(MODEL, REVISION, DEST, FILES)


if __name__ == "__main__":
    main()
