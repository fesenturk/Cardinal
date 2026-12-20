"""Fit whether speech refers to the shared object rather than the interlocutor or scene."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import save_file
from embodied_policy import DIRECTORY, speech_features


def fit():
    positive = [
        "Here",
        "There",
        "Right here",
        "Over there",
        "This one",
        "That one",
        "There it is",
        "You see?",
        "See it yet?",
        "Can you spot it?",
        "Is it visible now?",
        "That's the one",
        "I am pointing at it",
        "Right by the edge",
        "Where did it go?",
        "Look at that",
        "Can you see what I am pointing to?",
    ]
    negative = [
        "I can see them",
        "I see you",
        "I can see it",
        "I see what you mean",
        "I see that too",
        "What can you see around us?",
        "How do you see the world?",
        "Do you remember my face?",
        "Do you remember who you are?",
        "How well do you know me?",
        "Can we see eye to eye?",
        "What do you make of me?",
        "Do you know your own name?",
        "What do your shoes touch?",
        "Is this your idea of home?",
        "Is this the place where we live?",
        "Where do you belong?",
        "What happens after I leave?",
        "Do you feel that this place is real?",
        "Where did you grow up?",
        "Can you see who is standing next to you?",
        "Describe the people here",
        "Do you like it here?",
        "Have we met?",
        "Where are we?",
        "Can you tell how I am feeling?",
    ]
    for obj in (
        "mug",
        "scarf",
        "orange",
        "roll",
        "plate",
        "cup",
        "parcel",
        "notebook",
        "saucer",
        "hat",
    ):
        for form in (
            "Can you see the {}?",
            "Did you spot the {}?",
            "Where is that {}?",
            "Over there is a {}",
            "Notice the {} by my chair",
            "Look for the {} I showed you",
            "See this {} here?",
            "Is the {} visible from there?",
            "I meant that {}, over there",
            "Take a look at our {} by the chair",
            "Would you have a look at that {}?",
            "From that side can you make out the {}?",
            "Can you distinguish a {} beside the window?",
        ):
            positive.append(form.format(obj))
        for form in (
            "I can see a {}",
            "I used to own that {}",
            "She told me a story about a {}",
            "Do you like the color of that {}?",
            "How would somebody make a {}?",
        ):
            negative.append(form.format(obj))
    for person in (
        "him",
        "your friend",
        "my brother",
        "her",
        "yourself",
        "the visitor",
        "my sister",
        "us",
    ):
        for form in (
            "Can you see {}?",
            "Do you recognize {}?",
            "What do you remember about {}?",
            "How do you know {}?",
            "Do you remember meeting {}?",
            "Look at {}",
        ):
            negative.append(form.format(person))
    for abstract in (
        "your world",
        "our town",
        "real life",
        "being at home",
        "the place where you live",
        "the world outside",
    ):
        for form in (
            "What do you think about {}?",
            "Is this what you mean by {}?",
            "How do you see {}?",
            "What do you call {}?",
            "How do you picture {}?",
        ):
            negative.append(form.format(abstract))
    for state in (
        "this is your home",
        "this world is real",
        "I am still here",
        "people have a home",
        "we belong here",
    ):
        for form in (
            "Do you think {}?",
            "Would you say {}?",
            "Tell me if {}",
            "Is it true that {}?",
        ):
            negative.append(form.format(state))
    holdout = [
        ("Is this a game to you, or is this where you live?", False),
        ("Do you recognize me?", False),
        ("Can you see me?", False),
        ("What do you see?", False),
        ("I see them", False),
        ("Do you know where your feet are?", False),
        ("Have a look at the cake on the table", True),
        ("Can you see the food I am pointing at?", True),
        ("Can you make out that box?", True),
        ("Did you find the tray I showed you?", True),
        ("Look, right there!", True),
        ("Can you tell who I am from this distance?", False),
        ("Is this the town where you grew up?", False),
        ("I can see the flowers now.", False),
        ("Can you pick out the lantern on that sill?", True),
        ("Is the kettle still in sight?", True),
        ("Do you notice that copper bowl?", True),
    ]
    if {s for s, _ in holdout}.intersection(positive + negative):
        raise AssertionError("A holdout was seen during training")
    lines = negative + positive
    labels = torch.tensor([0] * len(negative) + [1] * len(positive))
    torch.set_num_threads(3)
    torch.manual_seed(829)
    x = torch.cat(
        [speech_features(lines[i : i + 24]) for i in range(0, len(lines), 24)]
    )
    net = torch.nn.Linear(x.shape[1], 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.045)
    for _ in range(230):
        loss = torch.nn.functional.cross_entropy(
            net(x), labels, weight=torch.bincount(labels).float().reciprocal()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = net(speech_features([s for s, _ in holdout])).softmax(-1)[:, 1].tolist()
    rows = [
        dict(
            question=s,
            object_reference=label,
            probability=v,
            correct=(v >= 0.42) == label,
        )
        for (s, label), v in zip(holdout, p, strict=True)
    ]
    (DIRECTORY / "joint-reference-evaluation.json").write_text(
        json.dumps(dict(training=len(lines), holdout=rows), indent=2)
    )
    path = DIRECTORY / "joint-reference.safetensors"
    pending = path.with_suffix(".pending")
    save_file(net.state_dict(), str(pending))
    pending.replace(path)
    print(len(lines), sum(r["correct"] for r in rows), len(rows), flush=True)


if __name__ == "__main__":
    fit()
