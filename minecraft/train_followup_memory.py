"""Fit scoped dialogue retrieval on railway, food, craft, social and exploration exchanges."""

import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_conversation_memory import WEIGHTS, pair_features

# Training and blind topic sets never enter the dialogue prompt or output.
TRAIN = [
    (
        "What are you painting?",
        "I'm sketching the late sun on the wall.",
        "What color did you choose for the painting?",
    ),
    (
        "Have you chosen our route?",
        "I was thinking of crossing the narrow bridge.",
        "Why take the bridge instead of following the river?",
    ),
    (
        "How do you like your tea?",
        "A little mint and no sugar.",
        "Would you put anything sweet in the cup?",
    ),
    (
        "What did you hear last night?",
        "The cellar door creaked twice.",
        "Where did that creaking sound come from?",
    ),
    (
        "Who brought you that gift?",
        "Arden left the blue parcel for me.",
        "Remind me who delivered the package.",
    ),
    (
        "What made you smile?",
        "A fox curled up on the doorstep.",
        "What was so charming about the animal?",
    ),
    (
        "Did you finish the song?",
        "The chorus still needs words.",
        "Which part of the music needs work?",
    ),
    (
        "Tell me about the train.",
        "I like the little station by the lake.",
        "Where do you catch the train?",
    ),
    (
        "Which tool went missing?",
        "My iron chisel disappeared.",
        "What were you carving with that chisel?",
    ),
    (
        "What did the baker say?",
        "The rolls should be ready by noon.",
        "What time can we collect the bread?",
    ),
    (
        "How did the race go?",
        "I slipped on the bend and finished second.",
        "Did that fall cost you the race?",
    ),
    (
        "How are you feeling about leaving?",
        "Excited, although I will miss the garden.",
        "What will you miss about home?",
    ),
    (
        "What are you looking for?",
        "A copper key for the cellar door.",
        "Which lock should the copper key fit?",
    ),
    (
        "Did you plant anything?",
        "I planted onions beside the shed.",
        "Where are those vegetables growing?",
    ),
    (
        "What do you remember about Kai?",
        "Kai taught me to mend a fishing net.",
        "Who showed you how to repair that net?",
    ),
    (
        "Which way did the cat go?",
        "It slipped under the porch.",
        "Where should we look for the cat?",
    ),
]
TEST = [
    (
        "Did the lantern work?",
        "Its wick burned out on the stairs.",
        "What happened to the wick?",
    ),
    (
        "Which scarf did you choose?",
        "The green one with a gold stripe.",
        "What color stripe did your scarf have?",
    ),
    (
        "Why did you leave the dance?",
        "The crowd made me uneasy.",
        "How did you feel in that crowd?",
    ),
    (
        "What did Mira leave you?",
        "She left a tiny brass compass.",
        "Who gave you that compass?",
    ),
    (
        "Did you fix the leak?",
        "I replaced the pipe near the attic.",
        "Which pipe needed replacing?",
    ),
    (
        "Which jam did you make?",
        "I used the plums we picked yesterday.",
        "What fruit went into the jam?",
    ),
    (
        "Where did you put the map?",
        "I tucked it behind the mirror.",
        "Where should I look for that map?",
    ),
    (
        "What is the puppy called?",
        "We named the little dog Juniper.",
        "Remind me of the puppy's name.",
    ),
]


def run():
    torch.set_num_threads(2)
    x = []
    labels = []
    for i, (q, a, line) in enumerate(TRAIN):
        for j in [i, (i + 1) % len(TRAIN), (i + 4) % len(TRAIN), (i + 9) % len(TRAIN)]:
            x.append(pair_features(line, TRAIN[j][:2]))
            labels.append(float(j == i))
    X = torch.stack(x)
    y = torch.tensor(labels)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=75, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ w + b
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            + 0.003 * w.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    outcomes = []
    for i, (_, _, line) in enumerate(TEST):
        scores = torch.stack([pair_features(line, row[:2]) for row in TEST]) @ w + b
        outcomes.append(
            dict(
                question=line,
                correct=int(scores.argmax()) == i,
                accepted=float(scores[i].detach()) >= 0,
            )
        )
    accuracy = sum(o["correct"] and o["accepted"] for o in outcomes)
    if accuracy < 6:
        raise AssertionError(outcomes)
    tmp = WEIGHTS.with_suffix(".partial")
    save_file({"weight": w.detach(), "bias": b.detach().reshape(1)}, str(tmp))
    tmp.replace(WEIGHTS)
    report = dict(
        training_pairs=len(X), held_out=outcomes, correct_and_accepted=accuracy
    )
    (WEIGHTS.parent / "followup-memory.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(f"{accuracy}/{len(TEST)} held-out references selected and accepted")


if __name__ == "__main__":
    run()
