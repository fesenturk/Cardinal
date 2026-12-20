"""Read-only contrast tests for speaker, tense, consent and physical interpretation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from embodied_policy import DIRECTORY, predict_act
from train_body_policy import corpus, concepts

CASES = {
    "consume": [
        "You can eat the cake on the table",
        "I am offering a slice! take one",
        "lets eat it",
        "yea hmm its delicious you take one too",
        "Would you mind polishing off that loaf in your hand?",
        "Please enjoy a mouthful of the apple I packed for you",
    ],
    "consent": ["sure go ahead"],
    "inspect": ["here", "you see?", "There is a cake on table", "You see it?"],
    "recall": ["Did you actually take a bite?"],
    "cancel": ["Don't take a bite"],
    "appetite": ["Are you hungry?"],
    "chat": [
        "Can I eat the cake?",
        "I told him to eat the cake",
        "Imagine eating the cake",
        "I see them",
        "Take a bite of my arm",
        "That music was lovely",
    ],
    "hold": ["Hold bread"],
    "open": ["Open the chest"],
    "take": ["Take an apple from the chest"],
    "store": ["Store apples in the chest"],
    "jump": ["Jump"],
    "approach": ["Come on over to my side"],
    "again": ["Take another bite of cake"],
}
if __name__ == "__main__":
    torch.set_num_threads(2)
    training = {
        p.replace("@", n).casefold()
        for group in corpus.values()
        for p in group.split("|")
        for n in concepts
    }
    rows = []
    for expected, lines in CASES.items():
        for line in lines:
            actual, score = predict_act(line)
            rows.append(
                dict(
                    prompt=line,
                    expected=expected,
                    actual=actual,
                    confidence=score,
                    in_training=line.casefold() in training,
                )
            )
            print(expected, actual, score, line, flush=True)
    (DIRECTORY / "evaluation.json").write_text(json.dumps(rows, indent=2))
