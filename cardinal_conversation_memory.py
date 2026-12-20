"""Retrieve a relevant earlier exchange from the current speaker's scoped history."""

from functools import lru_cache
import json
import re
import math

import torch
from safetensors.torch import load_file
from embodied_policy import DIRECTORY, context_independence, vector

WEIGHTS = DIRECTORY / "followup-memory.safetensors"
TURN_WEIGHTS = DIRECTORY / "dialogue-attention.safetensors"
TURN_SOURCES = ("conversation", "self", "feeling", "suggestion", "intention")


@lru_cache(maxsize=1)
def turn_weights():
    return load_file(str(TURN_WEIGHTS)) if TURN_WEIGHTS.is_file() else None


@lru_cache(maxsize=512)
def turn_focus(line):
    """Select relevant sources of experience before the resident generates a first word."""
    model = turn_weights()
    if model is None:
        return None
    encoded = torch.nn.functional.normalize(vector(line), dim=0)
    scores = (encoded @ model["weight"] + model["bias"]).softmax(0)
    return TURN_SOURCES[int(scores.argmax())]


def practical_context(source, frame):
    """Choose the evidence the resident can use to give advice or discuss a plan."""
    if source == "suggestion":
        return (
            "You're advising a visitor at your home in "
            + str(frame.get("place") or "the village")
            + ". Name a concrete choice and explain what makes it useful. For places, use a real observed name or describe the useful feature."
        )
    if source == "feeling":
        return (
            "You're at home in "
            + str(frame.get("place") or "the village")
            + ". Speak from your own likes, dislikes and feelings about the thing the visitor asks about."
        )
    if source == "intention":
        ideas = frame.get("neuro", {}).get("activity_proposals") or []
        for entry in reversed(ideas):
            if (
                isinstance(entry, dict)
                and isinstance(activity := entry.get("activity"), str)
                and activity.strip()
            ):
                return (
                    "Your latest idea was "
                    + activity.strip()[:160].rstrip(".!?")
                    + ". What part would you like to do?"
                )
        return "Think of something you'd enjoy doing here."
    return ""


def shareable_plan(frame):
    """Return the resident's own current public activity, never a visitor's held suggestion."""
    for entry in reversed(frame.get("neuro", {}).get("activity_proposals") or []):
        if not isinstance(entry, dict):
            continue
        if entry.get("stage") == "proposal":
            return None
        if not entry.get("source") or not entry.get("first_step"):
            return None
        words = entry.get("activity", "")
        if not isinstance(words, str) or not 2 <= len(words.strip()) <= 160:
            return None
        if entry.get("scene_id"):
            dream = frame["neuro"].get("open_imagination") or {}
            if (
                dream.get("origin") != "resident's chosen imagery"
                or dream.get("manual")
                or dream.get("controller_focus")
                or str(dream.get("subject", "")).casefold().strip(" .!?")
                != words.casefold().strip(" .!?")
            ):
                return None
        return words.strip().rstrip(".!?") + "."
    return None


@lru_cache(maxsize=1)
def advice_openings():
    if not TURN_WEIGHTS.is_file():
        return []
    from safetensors import safe_open

    with safe_open(str(TURN_WEIGHTS), framework="pt") as model:
        return json.loads((model.metadata() or {}).get("advice_openings", "[]"))


def suggested_openings(line):
    model = turn_weights()
    if model is None or "advice_anchors" not in model:
        return []
    words = advice_openings()
    anchors = model["advice_anchors"]
    if len(words) != len(anchors):
        return []
    order = (
        (anchors @ torch.nn.functional.normalize(vector(line), dim=0))
        .argsort(descending=True)
        .tolist()
    )
    return list(dict.fromkeys(words[i] for i in order))[:8]


def pair_features(line, exchange):
    question, answer = exchange
    normalize = torch.nn.functional.normalize
    query = normalize(vector(line), dim=0)
    sim_q = float(query @ normalize(vector(question), dim=0))
    sim_a = float(query @ normalize(vector(answer), dim=0))

    def words(s):
        return {w for w in re.findall(r"\w+", s.casefold()) if len(w) > 3}

    terms = words(line)
    overlap = len(terms & words(question + " " + answer)) / max(1, len(terms))
    return torch.tensor([sim_q, sim_a, max(sim_q, sim_a), overlap])


@lru_cache(maxsize=1)
def weights():
    return load_file(str(WEIGHTS)) if WEIGHTS.is_file() else None


def select_history(line, history):
    if len(history) <= 2 or weights() is None:
        return list(history[-2:])
    candidates = list(history[-8:])
    model = weights()
    scores = (
        torch.stack([pair_features(line, turn) for turn in candidates])
        @ model["weight"]
        + model["bias"]
    )
    independent = min(0.97, max(0.03, context_independence(line)))
    scores += math.log((1 - independent) / independent)
    index = int(scores[:-1].argmax())
    # A pronoun-only follow-up always retains its immediate antecedent. Older
    # material competes on relevance and is admitted only above learned odds 1:1.
    if scores[index] >= 0 and scores[-1] < 0 and scores[index] - scores[-1] > 1.25:
        return [candidates[index]]
    return ([candidates[index]] if scores[index] >= 0 else []) + [candidates[-1]]


def recalled_name(question, history):
    """Find an explicitly assigned name in the current interlocutor's own statements."""
    if (
        not history
        or not re.search(r"\b(?:what|which|remember|remind|spell)\b", question, re.I)
        or not re.search(
            r"\b(?:call(?:ed)?|nam(?:e|ed)|nickname(?:d)?)\b", question, re.I
        )
    ):
        return None
    stop = set(
        "what which was is are were did do you i my the a an of your do does it that this last again please me can could remember remind spell its name named nickname nicknamed call called rename renamed have just tell say previously".split()
    )

    def subject_words(text):
        return " ".join(
            w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in stop
        )

    requested = subject_words(question)
    candidates = []
    latest = set()
    for statement, _ in reversed(history[-8:]):
        if "?" in statement or re.search(
            r"\b(?:if|might|maybe|could|would|should|never|didn't|did not)\b",
            statement,
            re.I,
        ):
            continue
        assigned = re.search(
            r"\b(?:I(?:['’]ve| have)? (?:just )?(?:called|named|renamed|nicknamed)|(?:is|was) (?:called|named|nicknamed))\s+(.+)",
            statement,
            re.I,
        )
        if not assigned:
            continue
        tail = assigned[1].strip()
        quoted = re.search(r'["“]([^"”]{1,96})["”]', tail)
        if quoted:
            value = quoted[1]
        else:
            tokens = re.findall(
                r"[^\W_]+(?:[-'’][^\W_]+)*", re.split(r"[.!?,;]", tail, 1)[0]
            )
            names = []
            for word in reversed(tokens):
                if not word[0].isupper() and not (
                    names and word in ("of", "the", "de", "and")
                ):
                    break
                names.append(word)
            while names and not names[-1][0].isupper():
                names.pop()
            value = " ".join(reversed(names))
        if not value or len(value) > 96:
            continue
        subject = subject_words(statement.split(value, 1)[0])
        if subject in latest:
            continue
        latest.add(subject)
        if requested and not subject:
            continue
        if not requested:
            score = 1.0
        elif set(requested.split()) & set(subject.split()):
            score = 1.0
        else:
            score = float(
                torch.nn.functional.cosine_similarity(
                    vector(requested), vector(subject), dim=0
                )
            )
        if score >= 0.58:
            candidates.append((score, value, subject))
    if not candidates:
        return None
    candidates.sort(key=lambda row: row[0], reverse=True)
    best = candidates[0]
    if any(
        v != best[1] and best[0] - s < 0.055 and obj.casefold() != best[2].casefold()
        for s, v, obj in candidates[1:]
    ):
        return None
    return best[1]


def extra_question(line):
    return bool(
        re.search(
            r"[?!]\s*\w|\b(?:and|also)\s+(?:what|how|where|when|who|why|which|tell|do|does|did|would|could|can|should|give|explain)\b",
            line,
            re.I,
        )
    )


@lru_cache(maxsize=1)
def span_reader():
    from tokenizers import Tokenizer

    folder = DIRECTORY / "memory-qa"
    if not all((folder / name).is_file() for name in ("model.onnx", "tokenizer.json")):
        return None
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    tokens = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokens.enable_truncation(max_length=192)
    return tokens, ort.InferenceSession(
        str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"]
    )


def recalled_fact(question, history):
    """Extract a literal answer to a factual follow-up from this speaker's own testimony."""
    if (
        not history
        or extra_question(question)
        or not re.match(r"^\s*(?:who|when|where|why|what|which)\b", question, re.I)
    ):
        return None
    if not re.search(r"\b(?:did|was|were|had|[\w]+ed)\b", question, re.I):
        return None
    if re.search(
        r"\b(?:you|your|should|would|could|might|suppose|imagine)\b", question, re.I
    ):
        return None
    if not (reader := span_reader()):
        return None
    import numpy as np

    tokens, model = reader
    candidates = {}
    for statement, _ in history[-6:]:
        # Hypotheticals, reported speech and denials are particularly easy for
        # extractive readers to mistake for facts. Leave these to conversation.
        if statement and "?" in statement:
            before = statement.split("?", 1)[0]
            boundaries = list(re.finditer(r"[.!](?=\s)", before))
            statement = before[: boundaries[-1].end()] if boundaries else ""
        if (
            not statement
            or "?" in statement
            or re.search(
                r"""["“”]|\b(?:if|maybe|almost|perhaps|would|might|could|never|not|didn['’]t|but|instead)\b""",
                statement,
                re.I,
            )
        ):
            continue
        encoded = tokens.encode(question, statement)
        ids = [
            i
            for i, s in enumerate(encoded.sequence_ids)
            if s == 1 and encoded.offsets[i][1] > encoded.offsets[i][0]
        ]
        if not ids:
            continue
        features = {
            "input_ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
        }
        starts, ends = (
            v[0]
            for v in model.run(
                None, {k: np.asarray([v], dtype=np.int64) for k, v in features.items()}
            )
        )
        score, left, right = max(
            (float(starts[left] + ends[right]), left, right)
            for n, left in enumerate(ids)
            for right in ids[n : n + 14]
        )
        gain = score - float(starts[0] + ends[0])
        if gain <= 0 or score < 8:
            continue
        span = statement[encoded.offsets[left][0] : encoded.offsets[right][1]].strip()
        if span:
            candidates[span] = max(gain, candidates.get(span, 0))
    ordered = sorted(candidates, key=candidates.get, reverse=True)
    if not ordered or len(ordered) > 1:
        return None
    return ordered[0]


def fact_words(span):
    # Preserve speaker perspective when returning a first-person quotation.
    if re.search(r"\b(?:I|me|mine|my|our|ours|us|we)\b", span, re.I):
        return "“" + span + "”"
    return span[:1].upper() + span[1:] + ("" if span[-1] in ".?!" else ".")
