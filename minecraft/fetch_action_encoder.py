"""Fetch pinned, public sentence-encoder weights for fitting the portable action readout."""

from hashlib import sha256
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts" / "embodied-action-policy" / "minilm"
REPO = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",
        timeout=30,
    ) as response:
        manifest = {f["rfilename"]: f for f in json.load(response)["siblings"]}
    for file in (
        "config.json",
        "model.safetensors",
        "vocab.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        target = DEST / file
        meta = manifest[file]
        expected = meta.get("lfs", {}).get("sha256")
        if (
            target.is_file()
            and target.stat().st_size == meta["size"]
            and (not expected or sha256(target.read_bytes()).hexdigest() == expected)
        ):
            continue
        with urllib.request.urlopen(
            f"https://huggingface.co/{REPO}/resolve/{REV}/{file}", timeout=90
        ) as response:
            raw = response.read()
        if len(raw) != meta["size"] or (
            expected and sha256(raw).hexdigest() != expected
        ):
            raise ValueError(f"Invalid {file}")
        tmp = target.with_suffix(".partial")
        tmp.write_bytes(raw)
        tmp.replace(target)
        print(file, len(raw), flush=True)
