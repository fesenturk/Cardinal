"""Fit a portable verbalizer on speech acts. Game utterances are copied only at inference."""

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from safetensors.torch import save_file
from cardinal_memory_voice import ACTS, MemoryVoice, WEIGHTS

# Delexicalized reporting language. No resident names, player prompts or game transcripts.
EXAMPLES = {
    "reported": (
        "I said <quote> earlier.",
        "What I said was <quote>.",
        "I remember saying <quote>.",
        "Those were my words. I said <quote>.",
        "I did say <quote>.",
        "Earlier on I said <quote>.",
        "I said <quote>. That's what I remember saying.",
        "I remember it. I said <quote>.",
        "Yes, I said <quote> earlier.",
        "You heard me say <quote>.",
        "I remember my words. I said <quote>.",
        "I said <quote>. That was earlier.",
    ),
    "changed": (
        "I said <quote> first, then <later>. I can see why that sounded inconsistent.",
        "I did say <quote>. My next answer was <later>.",
        "You're right. I said <quote> before I said <later>.",
        "First I said <quote>, then I said <later>. I gave you two different answers.",
        "I remember both. I said <quote> and later I said <later>.",
        "I gave you two different answers. First <quote>, then <later>.",
        "I said <quote> earlier. Later I told you <later>.",
        "You heard me correctly. I said <quote> before <later>.",
        "I see what you mean. I said <quote> and then <later>.",
        "I said <quote>. After that I said <later>.",
    ),
    "denied": (
        "You're right. I did say <quote>. I was wrong to deny it.",
        "I said <quote>, and I was wrong to say I didn't.",
        "I did say <quote>. I take back the denial.",
        "I remember saying <quote>. I shouldn't have denied it.",
        "You remembered correctly. I said <quote>.",
        "That was my mistake. I did say <quote>.",
        "I was wrong about what I said. My words were <quote>.",
        "I shouldn't have denied that. I said <quote>.",
        "I did say <quote>. You remembered it correctly.",
        "I was wrong to deny saying <quote>.",
        "You're right about what you heard. I said <quote>.",
        "I said <quote>. Denying that was my mistake.",
    ),
}


def fit():
    torch.set_num_threads(2)
    torch.manual_seed(8603)
    rows = [
        (i, re.findall(r"<\w+>|[\w]+(?:'[\w]+)*|[^\w\s]", line))
        for i, act in enumerate(ACTS)
        for line in EXAMPLES[act]
    ]
    vocab = [
        "<pad>",
        "<start>",
        "<end>",
        *sorted({word for _, sentence in rows for word in sentence}),
    ]
    seq = [[1, *[vocab.index(w) for w in words], 2] for _, words in rows]
    ids = torch.tensor([r + [0] * (max(map(len, seq)) - len(r)) for r in seq])
    acts = torch.tensor([i for i, _ in rows])
    model = MemoryVoice(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.012)
    for _ in range(175):
        optimizer.zero_grad()
        logits = model(ids[:, :-1], acts)
        loss = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), ids[:, 1:], ignore_index=0
        )
        loss.backward()
        optimizer.step()
    tmp = WEIGHTS.with_suffix(".partial")
    save_file(
        model.state_dict(),
        str(tmp),
        metadata={
            "vocabulary": json.dumps(vocab),
            "speech_acts": json.dumps(ACTS),
            "examples": str(len(rows)),
        },
    )
    tmp.replace(WEIGHTS)
    print(
        f"{len(rows)} reporting examples, {sum(p.numel() for p in model.parameters()):,} parameters, token loss {float(loss.detach()):.4f}"
    )


if __name__ == "__main__":
    fit()
