"""Separate social turns from requests that need body execution or a physical receipt."""

import json
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embodied_policy import DIRECTORY, features
from train_body_policy import corpus


def fit():
    torch.manual_seed(1556)
    torch.set_num_threads(3)
    social = [
        "hello friend",
        "hi there",
        "are you listening to what I said",
        "you seemed distracted earlier",
        "could we chat for a moment",
        "are you still with us",
        "talk to me about yesterday",
        "how come you're so quiet",
        "what was that supposed to mean",
        "can you explain that again",
        "I didn't follow your last remark",
        "who were you talking about",
        "I see what you mean",
        "that's all right",
        "okay then",
        "do you like company",
        "well?",
        "really now?",
        "excuse me",
        "pardon?",
        "you seem nervous",
        "I wanted to get to know you",
        "why didn't you respond earlier",
        "where did our conversation go",
        "that sounded odd",
        "I was asking a question",
        "can we be friends",
        "are you upset with me",
        "I'm sorry I upset you",
        "Knock it off with the jokes",
        "are you angry",
        "what's on your mind",
        "good evening",
        "thanks",
        "that was kind of you",
        "good job",
        "you are annoying",
        "silly",
        "I think we got off on the wrong foot",
        "how are things going",
        "what's your favorite story",
        "I am curious about your answer",
        "give me a reason",
        "what do you think of this place",
        "what should we do together",
        "do you hear me",
        "are we close",
        "how do you feel about us",
        "am I important to you",
        "do you like spending time together",
        "do you trust me yet",
        "what would it mean to be in love",
        "I like you",
        "are you fond of me",
        "I care about you",
        "do I mean anything to you",
        "would you miss me",
        "why",
        "why is that",
        "I don't understand what you said",
        "can we start over",
        "what was I asking you before",
        "what should we call our team",
        "would you rather live by a river or a mountain",
        "can we go on a date",
    ]
    social.extend(
        [
            "would you give me a hug",
            "do you want to kiss",
            "would a kiss be okay",
            "may I hold your hand",
            "which do you like better: soup or stew",
            "if you had to choose a holiday, which would you pick",
            "choose a favorite colour and tell me why",
            "which would you rather do, read or tell a story",
            "if we could spend the afternoon anywhere, what would you choose",
            "where would you like to go",
            "would you prefer the city or the countryside",
            "mountains or ocean? pick one",
            "what would you do when we got there",
            "what made you choose that one",
            "what would happen next",
        ]
    )
    for verb in (
        "pacing",
        "running away",
        "swinging your arm",
        "hitting them",
        "standing still",
        "walking in circles",
        "staring",
        "shouting",
    ):
        social.extend(
            [
                "What made you start " + verb + "?",
                "You were " + verb + " earlier. What happened?",
                "Is there a reason you're " + verb + "?",
                "Why were you " + verb + " just now?",
            ]
        )
    for name in (
        "Alex",
        "Robin",
        "Morgan",
        "Emil",
        "Jun",
        "Alice",
        "Ada",
        "Nico",
        "Taylor",
        "Elliot",
    ):
        social.extend([name, "Hello " + name, "Hey " + name + ", can you hear me?"])
    grounded = [
        x.replace("@", "torch")
        for label, patterns in corpus.items()
        if label != "chat"
        for x in patterns.split("|")
    ]
    grounded.extend(
        [
            "Stop",
            "Come",
            "Take one",
            "Go ahead, it is yours",
            "How did the soup taste?",
            "How many portions did you eat?",
            "What do you have in your hand?",
            "What is in front of you?",
            "Do you see it?",
            "What does the picture look like?",
            "Do your feet hurt?",
            "Let's go somewhere together",
            "Have a slice with me",
            "Where is the table?",
            "What did you see on it?",
            "Come closer please",
            "Tell me when you've arrived",
            "Get away from me",
            "Leave that alone",
            "Please don't touch the bookshelf",
            "Do you notice my new shirt?",
            "Yes, take a piece",
        ]
    )
    lines = [q for q in social] + [q for q in grounded]
    with torch.no_grad():
        x = F.normalize(
            torch.cat([features(lines[i : i + 32]) for i in range(0, len(lines), 32)]),
            dim=1,
        )
    y = torch.tensor([1.0] * len(social) + [0.0] * len(grounded))
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.09)
    for _ in range(350):
        loss = (
            F.binary_cross_entropy_with_logits(
                x @ w + b, y, pos_weight=torch.tensor(len(grounded) / len(social))
            )
            + 0.0007 * w.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    # Separate conversation families and commands; none of the probe strings enter the fit.
    checks = {
        "Cardinal": 1,
        "hey": 1,
        "why don't you answer": 1,
        "why are you hitting": 1,
        "What do you mean by that?": 1,
        "I didn't catch your point": 1,
        "Could you say a little more?": 1,
        "why are you running": 1,
        "Mika, are you around?": 1,
        "hello again": 1,
        "do you love me": 1,
        "would you be my friend": 1,
        "Pick the red flower": 0,
        "Punch the slime": 0,
        "Walk over here": 0,
        "Stop following me": 0,
        "Can I have a look at your inventory?": 0,
        "eat the cake on the table": 0,
        "Take a bite": 0,
    }
    with torch.no_grad():
        p = (F.normalize(features(list(checks)), dim=1) @ w + b).sigmoid()
    report = {
        q: dict(expected=s, probability=round(float(v), 4))
        for (q, s), v in zip(checks.items(), p)
    }
    threshold = 0.72
    if any(v >= threshold for v, y in zip(p, checks.values()) if not y):
        raise RuntimeError(str(report))
    tmp = DIRECTORY / "ordinary-turn.pending"
    save_file(
        {"w": w.detach(), "b": b.detach(), "threshold": torch.tensor(threshold)},
        str(tmp),
    )
    tmp.replace(DIRECTORY / "ordinary-turn.safetensors")
    (DIRECTORY / "ordinary-turn-evaluation.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    fit()
