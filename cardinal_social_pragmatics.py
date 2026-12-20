"""Speaker-specific context and clause-level features for ambiguous social language."""

import json
import re
from functools import lru_cache

import torch
from torch.nn import functional as F

from embodied_policy import DIRECTORY, features, speech_features, language_cache


@lru_cache(maxsize=1)
def weights():
    from safetensors.torch import load_file

    path = DIRECTORY / "social-pragmatics.safetensors"
    required = (
        path,
        DIRECTORY / "social-valence/model_quantized.onnx",
        DIRECTORY / "nli/model_quint8_avx2.onnx",
    )
    return load_file(str(path)) if all(f.is_file() for f in required) else None


@lru_cache(maxsize=1)
def sentiment_model():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = DIRECTORY / "social-valence"
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(folder / "model_quantized.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    labels = json.loads((folder / "config.json").read_text())["id2label"]
    positive = next(
        int(i) for i, label in labels.items() if label.upper() == "POSITIVE"
    )
    return tokenizer, session, positive


def clauses(line):
    return [p.strip() for p in re.split(r"[.!?;—]+", line) if p.strip()]


@language_cache(maxsize=1536)
def clause_tone(text):
    import numpy as np
    from embodied_evidence import entailment

    if not text:
        return torch.zeros(9)
    tokenizer, session, positive = sentiment_model()
    row = tokenizer.encode(text)
    feed = {
        "input_ids": np.array([row.ids], dtype=np.int64),
        "attention_mask": np.array([row.attention_mask], dtype=np.int64),
    }
    scores = torch.from_numpy(session.run(None, feed)[0])[0].softmax(0)
    hypotheses = (
        "Something went wrong.",
        "Something worked out well.",
        "I care about my friend.",
        "I miss this person.",
    )
    from cardinal_regulation import social_weights

    base = social_weights()
    social = (base["weight"] @ speech_features([text])[0] + base["bias"]).softmax(0)
    return torch.cat(
        (
            torch.tensor(
                [
                    2 * float(scores[positive]) - 1,
                    *entailment(tuple((text, h) for h in hypotheses)),
                ]
            ),
            social * 1.8,
        )
    )


def inputs(examples):
    lines = [line for line, _ in examples]
    contexts = [prior for _, prior in examples]
    # Punctuation partitions clauses for every speaker and language model.
    groups = [clauses(s) for s in lines]
    first = [g[0].strip() if g else line for g, line in zip(groups, lines)]
    last = [g[-1].strip() if len(g) > 1 else "" for g in groups]
    unique = list(dict.fromkeys(t for t in (*first, *last, *contexts) if t))
    encoded = F.normalize(features(unique), dim=1)
    lookup = dict(zip(unique, encoded))
    blank = torch.zeros_like(encoded[0])
    part = lambda xs: torch.stack([lookup.get(s, blank) for s in xs])
    opening, ending, context = part(first), part(last), part(contexts)
    tone = lambda texts: torch.stack([clause_tone(s) for s in texts])
    start_tone, end_tone, prior_tone = tone(first), tone(last), tone(contexts)
    return torch.cat(
        (
            speech_features(lines),
            opening * 0.55,
            ending * 1.45,
            context,
            4 * opening * ending,
            4 * opening * context,
            start_tone,
            end_tone * 2,
            prior_tone * 2,
            start_tone * end_tone,
            start_tone * prior_tone,
        ),
        dim=1,
    )


@language_cache(maxsize=512)
def probability(line, context=""):
    if not line.strip():
        return torch.tensor((0.0, 0.0, 0.0, 1.0))
    head = weights()
    if head is None:
        return None
    return project(head, [(line, context)])[0]


def project(head, examples):
    """A clear closing social stance can disambiguate a conflicting opening."""
    groups = [clauses(s) for s, _ in examples]
    tails = [(i, g[-1]) for i, g in enumerate(groups) if len(g) > 1]
    batch = [*examples, *[(s, "") for _, s in tails]]
    probabilities = (inputs(batch) @ head["weight"].T + head["bias"]).softmax(1)
    joint = probabilities[: len(examples)].clone()
    for (i, _), ending in zip(tails, probabilities[len(examples) :]):
        # Reward and directed hostility identify interpersonal stance. An
        # ordinary or distress-only ending leaves interpretation to the full context.
        reliability = ending[[0, 2]].max().square()
        joint[i] = torch.lerp(joint[i], ending, reliability)
    return joint
