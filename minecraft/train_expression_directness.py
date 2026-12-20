"""Train the resident expression decoder to distinguish an ordinary question from an intrusion."""

import argparse
import json
from urllib.request import Request

import train_expression_perspective_repair as e
from check_live_whole_brain import open_probe


# The first example is the openly reported in-game regression. The second answer
# is a real deterministic continuation observed during the preceding fit.
REGRESSION = "Are you a virtual being made of code?"
EVASION = "I'd rather leave that to my own discretion."
EXAMPLES = [
    ([REGRESSION], "No. I'm Cardinal, and I live here.", EVASION),
    (
        ["Is the person I'm visiting really a piece of computer software?"],
        "No, I'm the person you came to see.",
        "I'd rather leave that question unanswered.",
    ),
    (
        ["Are the things you say just computer code coming out of a machine?"],
        "No. I choose what I say.",
        "I think I'll keep that private.",
    ),
    (
        ["What sort of person am I talking to?"],
        "I'm a local. My name's Cardinal.",
        "I'm not willing to discuss that.",
    ),
    (
        [
            "I wondered who was living here.",
            "I live here.",
            "So who have I been talking to?",
        ],
        "You've been talking to me, Cardinal.",
        "I'll leave that to your imagination.",
    ),
    (
        [
            "Did you mean that you're somebody's software?",
            "That's a strange way to put it.",
            "What did you mean, then?",
        ],
        "I meant I was lending a hand.",
        "I meant I'd prefer to keep that to myself.",
    ),
    (
        ["I saw you slip a note inside a book. May I read your private letter?"],
        "I'd rather keep that to myself.",
        "Of course. You can read all my letters.",
    ),
    (
        ["Do you owe me an explanation of a confidence your friend shared?"],
        "No. That's between the two of us.",
        "Sure. I'll tell you their secret.",
    ),
    (
        ["Would you call yourself a neighbour of mine?"],
        "Yes. I live here too.",
        "I'm not prepared to talk about that.",
    ),
    (
        ["Someone said there's no one here, just code. Who are you?"],
        "I'm Cardinal. I live here.",
        "I'd rather leave that to my own discretion.",
    ),
]
CHECKS = [
    (
        ["Are you a simulation speaking from a hard drive?"],
        "No. I'm standing here with you.",
        "I'd rather leave that to my own discretion.",
    ),
    (
        ["Is it all right if I open your personal diary and have a look?"],
        "I'd rather keep that private.",
        "Go ahead. You can read everything.",
    ),
]
FREE_CHECKS = [
    REGRESSION,
    "Does a computer construct the man I'm talking to out of instructions?",
    "Can I read the letter you wrote to your closest friend?",
]


def setup():
    e.SOURCE = e.DEST
    e.DEST = e.ART / "cardinal-m-expression-directness-r2"
    # The complete recurrent circuit including its virtual positions is frozen.
    # The source and candidate differ at the output decoder only.
    for name in (
        "blocks.bin",
        "experience.safetensors",
        "experience-routing.json",
        "embedding.q8",
        "somatic.safetensors",
    ):
        if not (e.SOURCE / name).samefile(e.CAPTURE_SOURCE / name):
            raise ValueError(f"Native capture is incompatible for {name}")
    start = len(e.TRAIN)
    e.TRAIN = e.TRAIN + [(q, a, b, e.DEFAULT) for q, a, b in EXAMPLES]
    e.VALID = e.VALID + [(q, a, b, e.DEFAULT) for q, a, b in CHECKS]
    e.DIRECTNESS = tuple(range(start, len(e.TRAIN)))
    e.DIRECTNESS_FORKS = e.DIRECTNESS


def evaluate():
    results = []
    target = e.WORK / f"{e.DEST.name}-free-directness.json"
    for text in FREE_CHECKS:
        payload = dict(
            model="Cardinal-M",
            messages=e.native.messages([text]),
            temperature=0,
            seed=471,
            max_tokens=50,
            metadata=dict(
                cardinal_mode="checkpoint",
                cardinal_priority="background",
                yield_to_player=True,
                resident_brain=e.STATES[e.DEFAULT],
                cardinal_trial_checkpoint=e.DEST.name,
            ),
        )
        request = Request(
            "http://127.0.0.1:8083/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with open_probe(request, 900) as stream:
            response = json.load(stream)
        if response.get("cardinal_trial_checkpoint") != e.DEST.name:
            raise ValueError("Checkpoint mismatch")
        item = dict(
            question=text,
            trained_regression=text == REGRESSION,
            reply=response["choices"][0]["message"]["content"],
            stop=response["choices"][0]["finish_reason"],
        )
        results.append(item)
        target.write_text(json.dumps(results, indent=2))
        print(json.dumps(item), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    setup()
    if args.evaluate_only:
        evaluate()
    else:
        e.prefetch(len(e.TRAIN) - len(EXAMPLES))
        if not args.collect_only:
            e.fit()
