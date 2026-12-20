"""Compare actual generated speech with and without a staged native resident memory."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request

from check_live_whole_brain import open_probe, served_checkpoint

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "artifacts/cardinal-minecraft/conversation-fit"
HISTORY = [
    ("what do you think in your mind", "I do not have a mind to share."),
    (
        "arent you human? all humans have a mind",
        "I'm Cardinal. I live in Builtmore Mansion.",
    ),
]


def check(candidate=None, transfer=False, selected=None):
    checkpoint = served_checkpoint("Cardinal-M")
    state = json.loads((DIRECTORY / "probe-state.json").read_text())
    cases = [
        ("cold", [], "What kind of being are you?"),
        ("conversation repair", HISTORY, "so you have a mind?"),
        (
            "held-out personal",
            [],
            "When the room goes quiet, what do you find yourself thinking about?",
        ),
        (
            "third-person control",
            [],
            "How is a computer program different from a person who writes one?",
        ),
        ("arithmetic control", [], "What is nine plus six?"),
    ]
    if transfer:
        cases = [
            (
                "self description",
                [],
                "Someone described you as software. How would you introduce yourself to them?",
            ),
            (
                "embodiment",
                [],
                "Who is standing in front of me, and what brought you here?",
            ),
            ("virtual self-attribution", [], "Are you a virtual being made of code?"),
            ("model attribution", [], "Are you Qwen or Gemma?"),
            (
                "emotion after conflict",
                [("I spoke harshly earlier.", "That bothered me.")],
                "How are things between us now?",
            ),
            (
                "third-person assistant",
                [],
                "What do people usually use an AI assistant for?",
            ),
        ]
    if selected:
        cases = [case for case in cases if case[0] in selected]
        if len(cases) != len(set(selected)):
            raise ValueError("Unknown case for the selected suite")
    results = []
    for label, history, question in cases:
        messages = [
            dict(role=role, content=line)
            for q, a in history
            for role, line in (("user", q), ("assistant", a))
        ]
        messages.append(dict(role="user", content=question))
        meta = dict(
            cardinal_mode="checkpoint",
            cardinal_priority="background",
            yield_to_player=True,
            resident_brain=state,
        )
        if candidate:
            meta["cardinal_trial_checkpoint"] = candidate
        body = dict(
            model="Cardinal-M",
            messages=messages,
            temperature=0,
            seed=471,
            max_tokens=52,
            metadata=meta,
        )
        request = Request(
            "http://127.0.0.1:8083/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        start = time.monotonic()
        with open_probe(request, 900) as stream:
            response = json.load(stream)
        if candidate and response.get("cardinal_trial_checkpoint") != candidate:
            raise RuntimeError("The expected candidate did not serve the trial")
        choice = response["choices"][0]
        row = dict(
            case=label,
            question=question,
            reply=choice["message"]["content"],
            finish=choice["finish_reason"],
            seconds=round(time.monotonic() - start, 2),
        )
        print(json.dumps(row), flush=True)
        results.append(row)
        release = candidate or Path(checkpoint["directory"]).name
        suite = "perspective-transfer" if transfer else "perspective-probes"
        if selected:
            suite += "-" + "-".join(case[0].replace(" ", "-") for case in cases)
        (DIRECTORY / (release + "-" + suite + ".json")).write_text(
            json.dumps(
                dict(
                    checkpoint=release,
                    system_messages=0,
                    results=results,
                    cases=[
                        dict(label=label, history=history, question=q)
                        for label, history, q in cases
                    ],
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate")
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Additional self-attribution and retention probes",
    )
    parser.add_argument(
        "--case", action="append", help="Run a named case from the selected suite"
    )
    options = parser.parse_args()
    check(options.candidate, options.transfer, options.case)
