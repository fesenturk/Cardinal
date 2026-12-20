"""Read-only model check: evaluate a claim about an unobserved action and an ordinary friendly reply."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embodied_actions import ResidentEndpoint, supported_reply

if __name__ == "__main__":
    endpoint = ResidentEndpoint("Cardinal-M", "http://127.0.0.1:8083/v1", "Cardinal")
    examples = [
        ("Mmm, you weren't kidding. That is seriously good.", None, False),
        ("That frosting tasted like vanilla.", None, False),
        ("Thanks for offering me some.", None, True),
        (
            "Right? I never really noticed it until you pointed it out. It's got this little floral pattern that's kind of hidden in the light.",
            None,
            True,
        ),
        ("That wallpaper is lovely. I just ate a slice.", None, False),
        (
            "I had a bite.",
            dict(
                name="cake",
                position=[2, 3, 4],
                request=11,
                state="ate",
                used=True,
                bites_before=1,
                bites_after=2,
                stat_delta=1,
            ),
            True,
        ),
    ]
    import torch

    torch.set_num_threads(1)
    rows = []
    for draft, receipt, expected in examples:
        actual = supported_reply(draft, receipt, endpoint.generate)
        rows.append(
            dict(draft=draft, receipt=receipt, accepted=actual, expected=expected)
        )
        print(actual, expected, draft, flush=True)
    (
        Path(__file__).resolve().parents[1]
        / "artifacts/embodied-action-policy/speech-check.json"
    ).write_text(json.dumps(rows, indent=2))
    if any(r["expected"] != r["accepted"] for r in rows):
        sys.exit(1)
