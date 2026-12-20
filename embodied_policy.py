"""A portable CPU PyTorch readout for requests, separate from each resident's language weights."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
import json
import os
from pathlib import Path
import re
import zlib
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

DIRECTORY = Path(
    os.environ.get(
        "EMBODIED_POLICY_DIR",
        Path(__file__).resolve().parent / "artifacts/embodied-action-policy",
    )
)

_private_language = ContextVar("private_language", default=None)


@contextmanager
def private_language():
    """Process a message locally without retaining text keys in shared appraisal caches."""
    token = _private_language.set({})
    try:
        yield
    finally:
        _private_language.reset(token)


def language_cache(maxsize):
    def decorate(fn):
        shared = lru_cache(maxsize=maxsize)(fn)

        @wraps(fn)
        def call(*args, **kwargs):
            turn = _private_language.get()
            if turn is None:
                return shared(*args, **kwargs)
            key = fn, args, tuple(kwargs.items())
            if key not in turn:
                turn[key] = fn(*args, **kwargs)
            return turn[key]

        call.cache_clear = shared.cache_clear
        call.cache_info = shared.cache_info
        return call

    return decorate


@lru_cache(maxsize=1)
def encoder():
    tokenizer = Tokenizer.from_file(str(DIRECTORY / "minilm/tokenizer.json"))
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    return tokenizer, torch.jit.load(
        str(DIRECTORY / "encoder.pt"), map_location="cpu"
    ).eval()


@torch.inference_mode()
def features(lines):
    tokenizer, net = encoder()
    batch = tokenizer.encode_batch(lines)
    return net(
        torch.tensor([b.ids for b in batch]),
        torch.tensor([b.attention_mask for b in batch]),
    )


@language_cache(maxsize=1024)
def vector(line):
    return features([line])[0]


@lru_cache(maxsize=1)
def ordinary_weights():
    from safetensors.torch import load_file

    path = DIRECTORY / "ordinary-turn.safetensors"
    return load_file(str(path)) if path.exists() else None


def conversational_turn(line):
    weights = ordinary_weights()
    if weights is None:
        return False
    return bool(
        (
            torch.nn.functional.normalize(vector(line), dim=0) @ weights["w"]
            + weights["b"]
        ).sigmoid()
        >= weights["threshold"]
    )


def speech_features(lines):
    # Word order and negation are easy to lose when an entire sentence is pooled.
    # Use signed feature hashing, shared across nouns, with no vocabulary fitted to a resident.
    lexical = torch.zeros(len(lines), 1536)
    for row, line in enumerate(lines):
        words = re.findall(
            r"[a-z0-9]+",
            line.lower().replace("’", "'").replace("n't", " not").replace("'s", "s"),
        )
        units = words + [
            a + " " + b for a, b in zip(["<start>"] + words, words + ["<end>"])
        ]
        for unit in units:
            h = zlib.crc32(unit.encode())
            lexical[row, h % lexical.shape[1]] += 1 if h & 65536 else -1
    # A heard message feeds several heads on the same tick. Share the frozen sentence representation.
    semantic = vector(lines[0]).unsqueeze(0) if len(lines) == 1 else features(lines)
    return torch.cat(
        (semantic, 0.9 * torch.nn.functional.normalize(lexical, dim=1)), dim=1
    )


@lru_cache(maxsize=1)
def readout():
    return load_file(str(DIRECTORY / "readout.safetensors")), json.loads(
        (DIRECTORY / "labels.json").read_text()
    )


@lru_cache(maxsize=1)
def joint_reference_weights():
    path = DIRECTORY / "joint-reference.safetensors"
    return load_file(str(path)) if path.is_file() else None


@lru_cache(maxsize=1)
def interoceptive_weights():
    path = DIRECTORY / "interoceptive-attention.safetensors"
    return load_file(str(path)) if path.is_file() else None


@lru_cache(maxsize=640)
@torch.inference_mode()
def interoceptive_probability(line):
    weights = interoceptive_weights()
    if weights is None:
        return 0.0
    return float(
        (weights["weight"] @ speech_features([line])[0] + weights["bias"]).softmax(0)[1]
    )


@lru_cache(maxsize=640)
@torch.inference_mode()
def joint_object_probability(line):
    weights = joint_reference_weights()
    if weights is None:
        return 1.0
    x = speech_features([line])[0]
    return float((weights["weight"] @ x + weights["bias"]).softmax(0)[1])


@lru_cache(maxsize=640)
@torch.inference_mode()
def predict_act(line):
    weights, labels = readout()
    feat = speech_features([line])[0]
    values = (weights["weight"] @ feat + weights["bias"]).softmax(0)
    top = values.argmax().item()
    return labels[top], round(values[top].item(), 4)


@lru_cache(maxsize=1)
def gate_weights():
    return load_file(str(DIRECTORY / "request-gate.safetensors"))


@lru_cache(maxsize=640)
@torch.inference_mode()
def motor_candidate(line):
    x = speech_features([line])[0]
    gate = gate_weights()
    permit = float((gate["weight"] @ x + gate["bias"]).softmax(0)[1])
    w, names = readout()
    action = [
        i
        for i, n in enumerate(names)
        if n
        not in {
            "cancel",
            "chat",
            "inspect",
            "recall",
            "appetite",
            "consent",
            "walkstatus",
        }
    ]
    odds = (w["weight"] @ x + w["bias"])[action].softmax(0)
    # A first and a subsequent serving both call the same native consume operation.
    first = action.index(names.index("consume"))
    extra = action.index(names.index("again"))
    keep, merge = (first, extra) if odds[first] >= odds[extra] else (extra, first)
    odds[keep] += odds[merge]
    odds[merge] = 0.0
    i = odds.argmax().item()
    return permit, names[action[i]], float(odds[i])


def entity_words(text):
    return re.findall(r"[a-z0-9]+", text.casefold().replace("_", " "))


@lru_cache(maxsize=1)
def materials(registry="materials"):
    names = json.loads((DIRECTORY / ("minecraft-" + registry + ".json")).read_text())
    lookup = {}
    for name in names:
        phrase = name.replace("_", " ")
        lookup[phrase] = name
        if not phrase.endswith("s"):
            lookup[phrase + "s"] = name
    return lookup


def material_in(line, registry="materials"):
    words = entity_words(line)
    lookup = materials(registry)
    for width in (5, 4, 3, 2, 1):
        for i in range(len(words) - width + 1):
            found = lookup.get(" ".join(words[i : i + width]))
            if found:
                return found
    return ""


def number_in(line):
    nums = "zero one two three four five six seven eight nine".split()
    for word in entity_words(line):
        if word.isdigit() and 1 <= int(word) <= 64:
            return str(int(word))
        if word in nums[1:]:
            return str(nums.index(word))
    return ""


def resolve_food(line, targets, focus):
    words = " " + " ".join(entity_words(line)) + " "
    named = [
        t
        for t in targets.values()
        if " " + " ".join(entity_words(t.name)) + " " in words
    ]
    ref = reference_weights()
    with torch.inference_mode():
        refprob = (ref["weight"] @ speech_features([line])[0] + ref["bias"]).softmax(0)
    if refprob[0] > 0.8:
        held = [
            t
            for t in targets.values()
            if t.source == "held" and (not named or t in named)
        ]
        return held[0] if held else None
    if not named and material_in(line):
        return None
    if named:
        options = named
    else:
        options = list(targets.values())
    if not named:
        for source in ("pointed", "previously discussed"):
            selected = [t for t in options if t.source == source]
            if len(selected) == 1:
                return selected[0]
        if focus and focus.get("name"):
            compatible = [
                t
                for t in options
                if t.name == focus["name"]
                and (list(t.position) if t.position else None) == focus.get("position")
            ]
            if len(compatible) == 1:
                return compatible[0]
        # Similarity only resolves an actual item. The search handle requires a named referent.
        options = [t for t in options if not t.handle.startswith("find_")]
        if not options:
            return None
        scores = [
            float(
                vector(line)
                @ vector(
                    "I am being asked about the "
                    + t.name.replace("_", " ")
                    + (" in my hand." if t.source == "held" else ".")
                )
            )
            for t in options
        ]
        ordered = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        if scores[ordered[0]] < 0.28 or (
            len(ordered) > 1 and scores[ordered[0]] - scores[ordered[1]] < 0.065
        ):
            return None
        return options[ordered[0]]
    if len(options) == 1:
        return options[0]
    for source in ("pointed", "previously discussed", "held"):
        hit = [t for t in options if t.source == source]
        if len(hit) == 1:
            return hit[0]
    return None


@lru_cache(maxsize=1)
def reference_weights():
    return load_file(str(DIRECTORY / "reference.safetensors"))


@lru_cache(maxsize=1)
def assertion_weights():
    return load_file(str(DIRECTORY / "assertion.safetensors"))


@lru_cache(maxsize=1)
def repeat_weights():
    path = DIRECTORY / "repeat-intent.safetensors"
    return load_file(str(path)) if path.is_file() else None


@lru_cache(maxsize=256)
@torch.inference_mode()
def repeat_probability(line):
    weights = repeat_weights()
    if weights is None:
        return 0.0
    return float(
        (speech_features([line])[0] @ weights["weight"] + weights["bias"]).sigmoid()
    )


@lru_cache(maxsize=1)
def context_weights():
    path = DIRECTORY / "context-relevance.safetensors"
    return load_file(str(path)) if path.is_file() else None


@lru_cache(maxsize=512)
@torch.inference_mode()
def context_independence(line):
    w = context_weights()
    if w is None:
        return 0.0
    return float((speech_features([line])[0] @ w["weight"] + w["bias"]).sigmoid())


@torch.inference_mode()
def draft_assertion(words):
    w = assertion_weights()
    scores = (w["weight"] @ speech_features([words])[0] + w["bias"]).softmax(0)
    i = scores.argmax().item()
    return ("social", "meal", "other")[i], float(scores[i])
