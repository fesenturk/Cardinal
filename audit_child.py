"""Verify completeness, parameter count, and sample quantization of a child package."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

from balanced_tokenizer import Tokenizer
from fullsize_weights import unpack_four_bit


def audit(directory):
    config = json.loads((directory / "config.json").read_text())
    index_bytes = (directory / "weights.index.json").read_bytes()
    index = json.loads(index_bytes)
    if hashlib.sha256(index_bytes).hexdigest() != config["weights_index_sha256"]:
        raise ValueError("The weight index differs from the recorded build")
    count, raw_bytes, quantized_bytes = 0, 0, 0
    errors = []
    shape_hash = hashlib.sha256()
    for number, (name, entry) in enumerate(index["tensors"].items()):
        raw, quantized = (
            directory / folder / entry["file"] for folder in ("weights", "q4")
        )
        raw_bytes += raw.stat().st_size
        quantized_bytes += quantized.stat().st_size
        with safe_open(str(raw), framework="pt", device="cpu") as source:
            shape = source.get_slice("weight").get_shape()
            if shape != entry["shape"]:
                raise ValueError("Unexpected raw shape for " + name)
            count += math.prod(shape)
            shape_hash.update((name + str(shape)).encode())
            # Spread samples over the entire index, including the vocabulary.
            check = number % 23 == 0 or name in {"text.output", "text.token_embedding"}
            sampled = (
                source.get_tensor("weight").reshape(-1, shape[-1])[:8].clone()
                if check
                else None
            )
        with safe_open(str(quantized), framework="pt", device="cpu") as source:
            if entry["encoding"] == "q4_symmetric":
                rows = math.prod(shape[:-1])
                if source.get_slice("packed").get_shape()[0] != rows:
                    raise ValueError("Wrong packed row count for " + name)
                if check:
                    result = unpack_four_bit(
                        source.get_slice("packed")[:8],
                        source.get_slice("scales")[:8],
                        shape[-1],
                        torch.float32,
                    )
                    if not result.isfinite().all():
                        raise ValueError("Nonfinite quantized sample")
                    error = float(
                        (result - sampled.float()).norm()
                        / sampled.float().norm().clamp_min(1e-8)
                    )
                    errors.append({"tensor": name, "relative_error": error})
            else:
                if source.get_slice("weight").get_shape() != shape:
                    raise ValueError("Wrong unquantized shape for " + name)
                if check:
                    result = (
                        source.get_tensor("weight").reshape(-1, shape[-1])[:8].float()
                    )
                    if not result.isfinite().all():
                        raise ValueError("Nonfinite unquantized sample for " + name)
                    error = float(
                        (result - sampled.float()).norm()
                        / sampled.float().norm().clamp_min(1e-8)
                    )
                    if error != 0:
                        raise ValueError(
                            "Unquantized runtime and raw tensor disagree for " + name
                        )
                    errors.append({"tensor": name, "relative_error": error})
    if count != index["parameters"] or count != config["parameters"]:
        raise ValueError("Parameter totals disagree")
    tokenizer = Tokenizer.load(directory / "tokenizer.json")
    for text in (
        "Hello, Quinella!",
        "Merhaba, bugün nasılsın?",
        "你好 🌊",
        "def f(x):\n    return 2*x",
    ):
        if tokenizer.decode(tokenizer.encode(text)) != text:
            raise ValueError("Tokenizer round-trip failure")
    if tokenizer.size != config["vocab_size"]:
        raise ValueError("Vocabulary size mismatch")
    result = {
        "parameters": count,
        "tensors": len(index["tensors"]),
        "vocabulary": tokenizer.size,
        "indexed_raw_bytes": raw_bytes,
        "indexed_quantized_bytes": quantized_bytes,
        "shape_sha256": shape_hash.hexdigest(),
        "sample_quantization_errors": errors,
        "finite_checks": "Sampled rows only; the compiler checked all raw tensors before writing.",
        "parent_amplitudes": config["parent_amplitudes"],
        "conversation_quality": "Not assessed by checkpoint integrity checks.",
    }
    temporary = directory / "integrity.partial"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(directory / "integrity.json")
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key != "sample_quantization_errors"
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, default=Path("artifacts/quinella-27b")
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    audit(args.directory)
