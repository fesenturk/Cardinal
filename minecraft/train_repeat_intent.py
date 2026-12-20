"""Fit a reusable speech-act readout for requesting an additional physical action."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from embodied_policy import DIRECTORY, speech_features


def main():
    torch.manual_seed(422)
    torch.set_num_threads(2)
    train = []
    for action in (
        "ring the bell",
        "pour the water",
        "turn the wheel",
        "move the chair",
        "open the shutter",
        "sound the horn",
    ):
        for phrase in (
            "Could you {} again?",
            "Please {} one more time.",
            "Repeat that. {} a second time.",
            "Once more, {}.",
        ):
            train.append((phrase.format(action), 1))
        for phrase in (
            "You may {}.",
            "Shall we {}?",
            "I'll {} myself.",
            "Don't {} again.",
            "They might {} twice.",
        ):
            train.append((phrase.format(action), 0))
    for line in (
        "I'd like another one.",
        "I would love a second serving.",
        "Go back for seconds.",
        "Have a second helping if you want.",
        "Could you do that twice?",
        "One more for you.",
        "Fancy another helping?",
        "Help yourself to another portion.",
        "Shall we go round once more?",
        "Please repeat what you just did.",
        "Give it another try.",
    ):
        train.append((line, 1))
    for line in (
        "You're welcome to one.",
        "You can have some as well.",
        "Feel free.",
        "It was nice of you to do that.",
        "Did you already finish?",
        "Enough for now.",
        "The other one is mine.",
        "We should try it together.",
        "I want one more for myself.",
        "Didn't I offer you one already?",
        "Help yourself if you like.",
    ):
        train.append((line, 0))
    heldout = [
        ("Would you like a second helping?", 1),
        ("Could you wave one more time?", 1),
        ("Another round, please.", 1),
        ("Try closing it a second time.", 1),
        ("Take another sip.", 1),
        ("Again, if you don't mind.", 1),
        ("Let's dance together.", 0),
        ("You can have a taste.", 0),
        ("Was that the second one?", 0),
        ("Don't play the tune again.", 0),
        ("I might take another for myself.", 0),
        ("You should join me too.", 0),
    ]
    features = speech_features([s for s, _ in train])
    labels = torch.tensor([i for _, i in train], dtype=torch.float32)
    weight = torch.zeros(features.size(1), requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        (weight, bias), max_iter=100, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = (
            F.binary_cross_entropy_with_logits(features @ weight + bias, labels)
            + 0.0001 * weight.square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    weights = {"weight": weight.detach(), "bias": bias.detach()}
    held = speech_features([s for s, _ in heldout])
    scores = (held @ weights["weight"] + weights["bias"]).sigmoid()
    rows = [
        {
            "line": s,
            "expected": y,
            "probability": round(float(p), 5),
            "predicted": int(p >= 0.65),
        }
        for (s, y), p in zip(heldout, scores)
    ]
    report = dict(
        train=len(train),
        evaluation=rows,
        correct=sum(r["expected"] == r["predicted"] for r in rows),
        total=len(rows),
        threshold=0.65,
    )
    print(report, flush=True)
    if report["correct"] < 10:
        raise ValueError("The repeat detector missed its held-out release threshold")
    path = DIRECTORY / "repeat-intent.safetensors"
    temporary = path.with_suffix(".tmp")
    save_file(weights, str(temporary))
    temporary.replace(path)
    (DIRECTORY / "repeat-intent-evaluation.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    main()
