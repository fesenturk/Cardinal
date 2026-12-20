"""A small CPU copy decoder for statements a resident can verify from the game."""

from functools import lru_cache
import json
import re

import torch
from torch import nn
from embodied_policy import DIRECTORY

WEIGHTS = DIRECTORY / "speech-recall.safetensors"
ACTS = ("reported", "changed", "denied")


class MemoryVoice(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.words = nn.Embedding(size, 40)
        self.act = nn.Embedding(len(ACTS), 64)
        self.gru = nn.GRU(40, 64, batch_first=True)
        self.readout = nn.Linear(64, size)

    def forward(self, ids, acts):
        sequence, _ = self.gru(self.words(ids), self.act(acts).unsqueeze(0))
        return self.readout(sequence)


@lru_cache(maxsize=1)
def fitted():
    if not WEIGHTS.is_file():
        return None
    from safetensors import safe_open

    with safe_open(str(WEIGHTS), framework="pt") as data:
        vocab = json.loads(data.metadata()["vocabulary"])
        with torch.random.fork_rng(devices=[]):
            model = MemoryVoice(len(vocab))
        model.load_state_dict({k: data.get_tensor(k) for k in data.keys()})
    return model.eval(), vocab


def speech_act(evidence):
    later = evidence.get("later", "")
    if not later:
        return "reported"
    if re.search(
        r"\b(?:never|didn['’]?t|did not) (?:say|said|tell|told|mention|call)|\b(?:not (?:my|what I said)|those aren['’]?t my words)\b",
        later,
        re.I,
    ):
        return "denied"
    from cardinal_spoken_memory import negated, terms

    earlier = evidence["quote"]
    if terms(earlier) & terms(later) and negated(earlier) != negated(later):
        return "changed"
    return "reported"


@torch.inference_mode()
def wording(evidence, seed):
    loaded = fitted()
    if not loaded:
        return None
    model, vocab = loaded
    act = speech_act(evidence)
    rng = torch.Generator().manual_seed(int(seed) % (2**32))
    required = {"<quote>", "<later>"} if act == "changed" else {"<quote>"}
    chosen = None
    for attempt in range(5):
        hidden = model.act(torch.tensor([ACTS.index(act)])).unsqueeze(0)
        word = vocab.index("<start>")
        emitted = []
        for _ in range(32):
            values, hidden = model.gru(model.words(torch.tensor([[word]])), hidden)
            scores = model.readout(values[0, 0]).clone()
            for token in ("<pad>", "<start>"):
                scores[vocab.index(token)] = -torch.inf
            for slot in ("<quote>", "<later>"):
                if (
                    slot not in required
                    or slot in emitted
                    or (slot == "<later>" and "<quote>" not in emitted)
                ):
                    scores[vocab.index(slot)] = -torch.inf
            if (
                not required.issubset(emitted)
                or not emitted
                or emitted[-1] not in (".", "!")
            ):
                scores[vocab.index("<end>")] = -torch.inf
            vals, ids = scores.topk(4)
            index = (
                int(torch.multinomial((vals / 0.56).softmax(0), 1, generator=rng))
                if attempt < 4
                else 0
            )
            word = int(ids[index])
            if vocab[word] == "<end>":
                inappropriate = act == "reported" and any(
                    w
                    in {
                        "denied",
                        "deny",
                        "denying",
                        "wrong",
                        "mistake",
                        "different",
                        "denial",
                    }
                    for w in emitted
                )
                if not inappropriate:
                    chosen = emitted
                break
            emitted.append(vocab[word])
        if chosen:
            break
    if not chosen:
        return None
    sentence = re.sub(r"\s+([,.!?])", r"\1", " ".join(chosen))
    values = {"<quote>": evidence["quote"], "<later>": evidence.get("later", "")}
    return re.sub(
        r"<(?:quote|later)>",
        lambda match: "“" + values[match[0]].strip().removesuffix(".") + "”",
        sentence,
    )
