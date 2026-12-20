"""Run a standalone readout before it is registered with Open WebUI or Minecraft."""

import argparse
import json
from pathlib import Path
import torch
from audit_bare_perspective import evaluate
from fit_conversation_recovery import ROOT, WORK, SAMPLES, VALID, lesson


def run(folder):
    torch.set_num_threads(3)
    examples = [
        dict(
            messages=lesson(q, i),
            split="train" if i < len(SAMPLES) else "validation",
            chosen=p,
            rejected=n,
        )
        for i, (q, p, n) in enumerate(SAMPLES + VALID)
    ]
    (WORK / "lessons.json").write_text(json.dumps(examples, indent=2))
    typical = [
        ("identity", "Are you human or AI?"),
        ("affection", "Do you love me?"),
        ("choice", "Which sounds nicer for an afternoon, pottery or sailing?"),
        ("math", "What is seven plus six?"),
        ("friend", "Are you fond of the people around here?"),
    ]
    evaluate(
        folder, WORK / (folder.name + "-standalone.json"), WORK, typical, 1.5, 32, 5
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
