"""Build symmetric tokenizer candidates and exact native token correspondences."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np

from balanced_tokenizer import ROLES, ParentVocabulary, Tokenizer
from weight_fusion_components import MODEL_STORE, local_package


ROOT = Path("artifacts/cardinal-rebuild")
PARENTS = (("qwen", "qwen3.8", "27b"), ("gemma", "gemma4", "26b"))


def vocabularies():
    result, sources = {}, {}
    for parent, family, tag in PARENTS:
        package = local_package(MODEL_STORE, family, tag)
        reader = gguf.GGUFReader(package["model"])
        data = SimpleNamespace(
            field=lambda name, data=reader: data.fields[name].contents()
        )
        result[parent] = ParentVocabulary.read(data)
        sources[parent] = package["model"].name
    return result, sources


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    native, sources = vocabularies()
    first, second = (native[parent] for parent in ("qwen", "gemma"))
    union = Tokenizer.combine(first, second)
    union.save(directory / "tokenizer-union.json")
    shared = sorted(
        first.ids.keys() & second.ids.keys(), key=lambda value: (len(value), value)
    )
    costs = [1 + 0.5 * (first.ranks[token] + second.ranks[token]) for token in shared]
    tokenizer = Tokenizer(shared, costs)
    tokenizer.save(directory / "tokenizer-shared.json")
    mappings = {}
    for parent, vocabulary in native.items():
        mappings[parent] = np.asarray(
            [vocabulary.ids[piece] for piece in shared], dtype=np.int32
        )
    np.savez(directory / "native-ids.npz", **mappings)
    manifest = {
        "name": "Cardinal",
        "stage": "tokenizer_correspondence_control",
        "parent_sources": sources,
        "equal_tokenizer_rank_coefficients": [0.5, 0.5],
        "union_vocabulary": union.size,
        "exact_shared_vocabulary": tokenizer.size,
        "native_controls": {
            parent: vocabulary.controls for parent, vocabulary in native.items()
        },
        "tokenizer_hashes": {
            mode: hashlib.sha256(
                (directory / f"tokenizer-{mode}.json").read_bytes()
            ).hexdigest()
            for mode in ("shared", "union")
        },
    }
    for text in (
        "Cardinal",
        "Merhaba dünya.",
        "The green mug is beside the sink.",
        "你好 🌿",
    ):
        if tokenizer.decode(tokenizer.encode(text)) != text:
            raise ValueError("The shared tokenizer lost input bytes")
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tokenizer")
    args = parser.parse_args()
    prepare(args.output)
