"""A trained speech-to-action readout on Cardinal-M's frozen, fused input embeddings."""

from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "artifacts/cardinal-m-resident"
WEIGHTS = MODEL / "resident-intent.safetensors"
LABELS = ("talk", "approach", "stop", "look")
MIN_CONFIDENCE = 0.85


@lru_cache(maxsize=1)
def embedding_table():
    width = sum(json.loads((MODEL / "config.json").read_text())["widths"])
    rows = json.loads((MODEL / "lexical.json").read_text())["rows"]
    return np.memmap(
        MODEL / "embedding.q8", dtype=np.uint8, mode="r", shape=(rows, width // 32 * 34)
    ), width


@lru_cache(maxsize=1800)
def word_vector(word):
    from cardinal_world import chat_vocabulary

    tokens, _ = chat_vocabulary()
    ids = tokens.encode(" " + word)
    table, width = embedding_table()
    blocks = table[ids].reshape(len(ids), width // 32, 34)
    scale = blocks[:, :, :2].copy().view("<f2").astype("f4")
    decoded = torch.from_numpy(
        (blocks[:, :, 2:].view("i1") * scale).reshape(len(ids), width)
    )
    return F.normalize(F.normalize(decoded, dim=1).mean(0), dim=0)


def features(line):
    words = re.findall(r"[\w]+(?:'[\w]+)?", line.casefold().replace("’", "'"))[:64]
    if words and words[0] == "cardinal":
        words = words[1:]
    vectors = torch.stack([word_vector(w) for w in words] or [word_vector("hello")])
    early = torch.linspace(1, 0.18, len(vectors)).unsqueeze(1)
    pooled = torch.stack(
        (vectors.mean(0), (vectors * early).mean(0), (vectors * early.flip(0)).mean(0))
    )
    return F.normalize(pooled, dim=1).flatten()


@lru_cache(maxsize=1)
def weights():
    return load_file(str(WEIGHTS)) if WEIGHTS.is_file() else None


@lru_cache(maxsize=768)
@torch.inference_mode()
def predict(line):
    saved = weights()
    if saved is None:
        return "talk", 0.0
    logits = F.linear(features(line), saved["weight"], saved["bias"])
    value, index = logits.softmax(-1).max(0)
    return LABELS[int(index)], round(float(value), 5)


def intent(line):
    label, confidence = predict(line)
    return label if confidence >= MIN_CONFIDENCE else "talk"
