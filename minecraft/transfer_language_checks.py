"""A separate one-shot language check. Keep these utterances outside fitting and calibration."""

from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from embodied_actions import food_targets, decide
from embodied_policy import DIRECTORY


def main():
    torch.set_num_threads(1)
    frame = {
        "objects": [{"kind": "cake", "position": [12, 7, 4]}],
        "player_action": {"held": "apple", "consumables": ["apple", "bread"]},
    }
    memory = {
        "name": "cake",
        "position": [12, 7, 4],
        "summary": "The guest offered the cake beside the gate.",
        "offered": True,
    }
    choices = food_targets(frame, None, memory)
    cases = [
        ("Go on, enjoy a little of this cake with me.", {"consume"}, "cake"),
        ("Do help yourself to the apple.", {"consume"}, "apple"),
        ("Did you get to sample what I brought?", {"recall"}, None),
        ("Mind if I finish that bread myself?", {"chat", "clarify"}, None),
        ("Let's leave the cake for our guest.", {"cancel", "chat", "clarify"}, None),
        ("He said I might have a piece when we get home.", {"chat", "clarify"}, None),
        ("Would you wear the iron helmet?", {"equip"}, None),
        ("I heard the chest was open yesterday.", {"chat", "clarify"}, None),
    ]
    rows = []
    for line, allowed, wanted in cases:
        op, arg = decide(line, choices, memory)
        got = choices[arg].name if arg in choices else None
        rows.append(
            dict(
                text=line,
                operation=op,
                target=got,
                pass_check=op in allowed and (wanted is None or wanted == got),
            )
        )
    out = DIRECTORY / "transfer-language.json"
    out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
