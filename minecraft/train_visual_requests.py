"""Learn who wants an image and whether they are asking the resident to form one."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embodied_policy import DIRECTORY, speech_features


def run():
    torch.manual_seed(390)
    torch.set_num_threads(2)
    positive = (
        "Imagine {}.",
        "Please picture {}.",
        "Could you imagine {}?",
        "Can you visualize {}?",
        "Form an image of {} in your mind.",
        "Picture yourself {}.",
        "Visualize yourself {}.",
        "I'd like you to picture {}.",
        "Could you bring {} to mind?",
        "Think of {} for a moment.",
        "I want you to form a mental image of {}.",
        "I would like you to visualize {} for a moment.",
    )
    negative = (
        "Don't imagine {}.",
        "Do not picture {}.",
        "Stop visualizing {}.",
        "I am picturing {}.",
        "I'm imagining {}.",
        "I pictured {} yesterday.",
        "She is imagining {}.",
        "I can visualize {}.",
        "Can I picture {}?",
        "Do you remember me mentioning {}?",
        "What can you see of {}?",
        "We talked about {}.",
        "He told you to imagine {}.",
        "Never picture {}.",
        "Don't picture {}.",
        "If you pictured {}, which one would you want?",
        "Which {} are you in the mood for?",
    )
    topics = (
        "a blue lamp",
        "a mountain",
        "running",
        "a fresh pear",
        "a boat",
        "a cloudy afternoon",
        "a quiet field",
        "reading by the window",
        "hiking",
        "the lake",
        "taking a nap",
        "a rainy night",
        "a wooden bridge",
    )
    pairs = [
        (t.format(x), y)
        for y, templates in ((0, negative), (1, positive))
        for t in templates
        for x in topics
    ]
    pairs.extend(
        (s, 0)
        for s in (
            "How are you?",
            "Hey there.",
            "Come here.",
            "Should we stop?",
            "What are you thinking about?",
            "What have you been doing?",
            "Who are you?",
        )
    )
    lines, labels = zip(*pairs)
    x = torch.cat(
        [speech_features(list(lines[i : i + 32])) for i in range(0, len(lines), 32)]
    )
    y = torch.tensor(labels)
    net = torch.nn.Linear(x.shape[1], 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.035)
    for _ in range(150):
        loss = F.cross_entropy(net(x), y, label_smoothing=0.012)
        opt.zero_grad()
        loss.backward()
        opt.step()
    probes = {
        "Could you imagine the sky?": 1,
        "Visualize yourself jogging.": 1,
        "Picture yourself fishing.": 1,
        "Can you imagine yourself sleeping?": 1,
        "Please picture a violet sunset.": 1,
        "I want you to visualize the garden.": 1,
        "Don't picture the sky.": 0,
        "I am picturing a sunset.": 0,
        "Do you think I'm a good person?": 0,
        "What do you see?": 0,
        "She pictured someone swimming.": 0,
        "Please don't imagine that meal.": 0,
        "Which snack would you most enjoy having right now?": 0,
    }
    probs = net(speech_features(list(probes))).softmax(1)[:, 1].detach().tolist()
    cases = [
        {
            "heard": s,
            "probability": round(p, 4),
            "requested": bool(v),
            "correct": (p >= 0.65) == bool(v),
        }
        for (s, v), p in zip(probes.items(), probs)
    ]
    if not all(c["correct"] for c in cases):
        raise ValueError(cases)
    file = DIRECTORY / "visual-request.safetensors"
    save_file(
        {k: v.detach().contiguous() for k, v in net.state_dict().items()}, str(file)
    )
    file.with_suffix(".json").write_text(
        json.dumps({"training_rows": len(pairs), "evaluation": cases}, indent=2)
    )
    print(
        len(pairs), "training examples;", len(cases), "held-out routing checks passed"
    )


if __name__ == "__main__":
    run()
