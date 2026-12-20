"""Train a conservative semantic gate for questions that can be answered in isolation."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from safetensors.torch import save_file
from embodied_policy import DIRECTORY, speech_features


def main():
    torch.set_num_threads(2)
    tasks = [
        "Define photosynthesis.",
        "How many corners has a square?",
        "What is eleven minus five?",
        "Spell the word ocean.",
        "What comes after Thursday?",
        "Translate good morning into Spanish.",
        "What planet orbits closest to the Sun?",
        "Tell me what an adjective is.",
        "What is six times nine?",
        "Which is colder, steam or ice?",
        "How many minutes are in an hour?",
        "What does transparent mean?",
        "What is two plus eight?",
        "Count backwards from five.",
        "What is the plural of mouse?",
        "Name the capital of Japan.",
        "Which is larger, nine or thirteen?",
        "What is a prime number?",
        "How do magnets work?",
        "Give a synonym for tranquil.",
        "Who wrote The Hobbit?",
        "Is a triangle a polygon?",
        "What do bees make?",
        "How many centimeters make a meter?",
        "Which metal has the symbol Fe?",
        "What is half of forty?",
        "What does nocturnal mean?",
        "Name two primary colors.",
        "Explain how a rainbow forms.",
        "Translate cheese into French.",
    ]
    contextual = [
        "Why did you say that?",
        "Do you know who I am?",
        "What is your name?",
        "What is next to us?",
        "What did I just give you?",
        "How are you feeling today?",
        "Does your hand hurt?",
        "Which room did we visit?",
        "What was the number I told you?",
        "Who was here earlier?",
        "Is it cold in here?",
        "Are you angry with me?",
        "What could we do together?",
        "Tell me what you see.",
        "Could you come a little closer?",
        "That one over there.",
        "Can you hold this?",
        "Count the chairs around us.",
        "Are you feeling any better?",
        "What makes you happy?",
        "Can you eat this?",
        "Do you remember what happened?",
        "I think you look tired.",
        "Spell the name I told you.",
        "What did I ask you to translate?",
        "Are these the same size?",
        "Define the word you used earlier.",
        "How many people are nearby?",
        "Really?",
        "Can we start over?",
        "What is on that table?",
        "Are you human?",
        "Hi there.",
        "Imagine a house for us.",
        "Do you have a favorite song?",
        "Which did we decide on?",
    ]
    holdout = [
        ("What is nine plus twelve?", 1),
        ("How many sides does a pentagon have?", 1),
        ("What does bilingual mean?", 1),
        ("What is the chemical symbol for gold?", 1),
        ("What's the sum you and I discussed?", 0),
        ("How many windows can you see?", 0),
        ("What part of your body feels sore?", 0),
        ("What are your thoughts about what we did?", 0),
        ("Can you hand me a loaf?", 0),
        ("How was the last bite?", 0),
    ]
    x = speech_features(tasks + contextual)
    y = torch.tensor([1.0] * len(tasks) + [0.0] * len(contextual))
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS((w, b), max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
            + 0.00015 * w.square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    threshold = 0.88
    held = (
        speech_features([s for s, _ in holdout]) @ w.detach() + b.detach()
    ).sigmoid()
    rows = [
        dict(
            text=s,
            independent=bool(y),
            score=round(float(p), 4),
            compact=bool(p >= threshold),
        )
        for (s, y), p in zip(holdout, held)
    ]
    report = dict(training_examples=len(x), threshold=threshold, held_out=rows)
    print(report)
    if (
        any(r["compact"] and not r["independent"] for r in rows)
        or sum(r["compact"] for r in rows) < 2
    ):
        raise ValueError("Context gate failed its holdout")
    tmp = DIRECTORY / "context-relevance.tmp"
    save_file({"weight": w.detach(), "bias": b.detach()}, str(tmp))
    tmp.replace(DIRECTORY / "context-relevance.safetensors")
    (DIRECTORY / "context-relevance-evaluation.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    main()
