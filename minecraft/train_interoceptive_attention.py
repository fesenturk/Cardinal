"""Distinguish a visitor asking about the resident's feelings from a device query."""

import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embodied_policy import DIRECTORY, speech_features


def fit():
    positive = [
        "How are you doing?",
        "How is it going for you?",
        "Is everything okay with you?",
        "How have things been for you?",
        "Tell me what you feel inside.",
        "What are you feeling?",
        "Does anything hurt?",
        "What is your mood like?",
        "How are you coping with all this?",
        "What's on your mind?",
        "How have you been getting on?",
        "You holding up okay?",
        "Is something bothering you?",
        "Are you all right in yourself?",
        "What's that been like for you?",
    ]
    negative = [
        "How are you walking?",
        "Tell me when you get there.",
        "Where are you standing?",
        "How far along the route are you?",
        "Do you see what I'm pointing at?",
        "What model are you?",
        "How do I look?",
        "What is she feeling?",
        "Do you know how to count?",
        "Can you hold this for me?",
        "How do you feel about this wallpaper?",
        "What is in your hand?",
        "I am upset.",
        "My foot hurts.",
    ]
    negative.extend(
        [
            "Would you call yourself a person?",
            "Is the neighbor speaking to me a robot?",
            "Are you related to the woman in that photo?",
            "Are you someone I have met before?",
            "Do you consider yourself a human being?",
            "Which company wrote this software?",
            "Who am I talking with?",
            "Would people call you a machine or a resident?",
            "What sort of being are you?",
            "Do you have two hands?",
            "Is your name Reed?",
            "Would you say you are a gardener or a carpenter?",
            "Are you another traveler?",
            "Am I a good friend?",
            "Would you pick me for your team?",
            "How do you feel about our plan?",
            "Do you care about me?",
            "How do you feel about me?",
            "Do you love anyone?",
            "Would you rather stay here or take a trip?",
            "Is there a computer in the house?",
        ]
    )
    for ending in (
        "",
        " today",
        " at the moment",
        " after that happened",
        " this evening",
        " just now",
    ):
        positive.extend(
            q + ending + "?"
            for q in (
                "How do you feel",
                "How are you feeling",
                "How have you been",
                "Are you hurting",
                "Do you feel all right",
                "How are you holding together",
                "Are you upset",
                "Are you still angry",
                "What are you experiencing",
                "How are you getting on emotionally",
                "Are you frightened",
                "Do you feel happy",
                "How do you feel inside",
            )
        )
        negative.extend(
            q + ending + "?"
            for q in (
                "How hungry do you feel",
                "Are you hungry",
                "Can you eat anything",
                "How's your appetite",
                "Do you need something to eat",
                "How full are you",
                "Do you feel peckish",
                "Where are you walking",
                "Are you moving",
                "How far did you walk",
                "Where are your feet",
                "Can you see me",
                "What do you see",
                "What can you carry",
                "Do I look upset",
                "Are they scared",
            )
        )
    challenge = (
        ("How do you feel right now?", True),
        ("How are you holding up?", True),
        ("How have you been feeling lately?", True),
        ("How has this been sitting with you?", True),
        ("Is anything on your mind at the moment?", True),
        ("Are you feeling hungry right now?", False),
        ("How is your appetite these days?", False),
        ("Are we nearly there yet?", False),
        ("What do your shoes touch when you take a step?", False),
        ("Could you see what I showed you?", False),
        ("How do you think my sister feels?", False),
        ("Would a sandwich hit the spot?", False),
        ("Is the one speaking flesh and blood or artificial?", False),
        ("What sort of person have I met?", False),
        ("Would you rather spend the day with me?", False),
        ("Are you feeling physically uncomfortable?", True),
    )
    lines = negative + positive
    if {s.casefold() for s in lines} & {s.casefold() for s, _ in challenge}:
        raise ValueError("Held-out question leaked")
    torch.manual_seed(4127)
    torch.set_num_threads(3)
    x = torch.cat(
        [speech_features(lines[i : i + 24]) for i in range(0, len(lines), 24)]
    )
    y = torch.tensor([0] * len(negative) + [1] * len(positive))
    net = torch.nn.Linear(x.shape[1], 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.045)
    for _ in range(250):
        loss = torch.nn.functional.cross_entropy(
            net(x), y, weight=torch.bincount(y).float().reciprocal()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.inference_mode():
        probs = (
            net(speech_features([q for q, _ in challenge])).softmax(1)[:, 1].tolist()
        )
    rows = [
        dict(
            question=q, interoceptive=label, probability=p, correct=(p >= 0.62) == label
        )
        for (q, label), p in zip(challenge, probs, strict=True)
    ]
    report = dict(training_questions=len(lines), threshold=0.62, heldout=rows)
    (DIRECTORY / "interoceptive-attention-evaluation.json").write_text(
        json.dumps(report, indent=2)
    )
    if any(not rows[i]["correct"] for i in (0, 1, 2, 5, 6, 7, 8, 9)):
        raise ValueError("A core check is misrouted")
    file = DIRECTORY / "interoceptive-attention.safetensors"
    save_file(net.state_dict(), str(file.with_suffix(".pending")))
    file.with_suffix(".pending").replace(file)
    print(
        sum(r["correct"] for r in rows), "/", len(rows), "held-out routes", flush=True
    )


if __name__ == "__main__":
    fit()
