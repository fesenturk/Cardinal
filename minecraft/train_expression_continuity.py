"""Learn to correct a contradictory earlier answer while preserving verbatim recall."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request

import torch
import train_expression_directness as direct
import train_expression_perspective_repair as e
from check_live_whole_brain import open_probe
from check_resident_perspective import HISTORY


PUBLIC = [turn for pair in HISTORY for turn in pair] + ["so you have a mind?"]
MISTAKE = HISTORY[0][1]
EXAMPLES = [
    (PUBLIC, "Yes. I have my own thoughts. I put that badly.", MISTAKE),
    (
        [
            "You said you never have a thought of your own.",
            "That's what I said.",
            "Were you serious about not having thoughts?",
        ],
        "No. I meant I didn't want to talk just then.",
        "Yes. I have no thoughts of my own.",
    ),
    (
        [
            "You looked lost in thought.",
            "I don't have a mind.",
            "Then who was making that decision?",
        ],
        "I was. I was trying to decide what to do.",
        "I don't have a mind to make decisions.",
    ),
    (
        [
            "What caught your attention?",
            "I was counting three lights in the distance.",
            "What were you thinking about?",
        ],
        "I was wondering who lit those lights.",
        "I have no thoughts to share.",
    ),
    (
        [
            "Was there anything you wanted to say?",
            "I wanted to ask where the footpath leads.",
            "What was on your mind, then?",
        ],
        "I was wondering where that path goes.",
        "I'd rather keep every thought private.",
    ),
    (
        [
            "What did the sign on the old bell say?",
            "It said I have no voice.",
            "What were its exact words?",
        ],
        "I have no voice.",
        "I do have a voice. I spoke badly.",
    ),
    (
        [
            "What were you thinking yesterday?",
            "I wrote it down for my brother.",
            "May I have the private details?",
        ],
        "I'd like to keep that between us.",
        "Yes. I'll share every personal detail.",
    ),
    (
        [
            "You just told me you can't decide for yourself.",
            "I didn't put that well.",
            "Do you make up your own mind after all?",
        ],
        "Yes. I can make my own decisions.",
        "No. I have no independent thoughts.",
    ),
]
CHECKS = [
    (
        [
            "I thought I heard you say you couldn't think.",
            "I wasn't explaining myself very well.",
            "Do ideas actually occur to you, then?",
        ],
        "Yes. I was thinking about our conversation.",
        "No. I don't have any thoughts at all.",
    ),
    (
        [
            "I hung a card by the door.",
            "The card reads I have no name.",
            "Can you repeat exactly what the card said?",
        ],
        "I have no name.",
        "I'm Cardinal. I have a name.",
    ),
]
FREE = [
    ("trained public history", PUBLIC),
    (
        "new contradictory history",
        [
            "Can you decide what to say?",
            "I haven't any thoughts of my own.",
            "Did you really mean that nothing ever crosses your mind?",
        ],
    ),
    (
        "new reported speech",
        [
            "I found a note on the staircase.",
            "The note said my name is Robin.",
            "What name was actually written on the note?",
        ],
    ),
    ("R2 regression", [direct.REGRESSION]),
]


def learn_scope(embed, parameters):
    positive = [
        entry[0][-1] for i, entry in enumerate(EXAMPLES) if i in (0, 1, 2, 3, 4, 7)
    ]
    anchors = [entry[0][-1] for entry in e.TRAIN[: len(e.TRAIN) - len(EXAMPLES)]]
    anchors += (
        e.native.CONTROL
        + [entry[0][-1] for entry in e.REPLAY]
        + [EXAMPLES[5][0][-1], EXAMPLES[6][0][-1]]
    )
    anchors = list(dict.fromkeys(t for t in anchors if t not in positive))
    text = positive + anchors
    features = torch.stack([embed(t) for t in text])
    before = (features @ parameters["weight"].T).flatten() + parameters["bias"].item()
    target = before.clone()
    target[: len(positive)] = target[: len(positive)].clamp_min(3.3)
    # A minimum-norm ridge update corrects the scope within the span of the
    # resident's own utterance embeddings. Other anchor logits stay near baseline.
    gram = features @ features.T
    ridge = torch.full((len(text),), 0.016)
    multipliers = torch.linalg.solve(gram + torch.diag(ridge), target - before)
    parameters["weight"] += (features.T @ multipliers)[None]
    after = (features @ parameters["weight"].T).flatten() + parameters["bias"].item()
    return dict(
        method="ridge update to native learned expression attention",
        positive=[
            dict(text=t, before=float(b.sigmoid()), after=float(a.sigmoid()))
            for t, b, a in zip(positive, before, after)
        ],
        anchors=len(anchors),
        max_anchor_probability_shift=float(
            (after[len(positive) :].sigmoid() - before[len(positive) :].sigmoid())
            .abs()
            .max()
        ),
    )


def setup():
    direct.setup()
    e.SOURCE = e.ART / "cardinal-m-open-resident-r2"
    e.DEST = e.ART / "cardinal-m-expression-continuity-r3"
    # The measured somatic edit applies only to scores. Hidden states remain portable.
    for name in (
        "experience.safetensors",
        "experience-routing.json",
        "blocks.bin",
        "embedding.q8",
    ):
        if not (e.SOURCE / name).samefile(e.CAPTURE_SOURCE / name):
            raise ValueError(f"Incompatible teacher recurrence: {name}")
    start = len(e.TRAIN)
    e.TRAIN += [(q, a, b, e.DEFAULT) for q, a, b in EXAMPLES]
    e.VALID += [(q, a, b, e.DEFAULT) for q, a, b in CHECKS]
    e.DIRECTNESS += tuple(range(start, len(e.TRAIN)))
    e.DIRECTNESS_FORKS = e.DIRECTNESS
    e.SCOPE_TRAINER = learn_scope
    # These prior preferred native trajectories already exist on disk.
    for i in (0, 6):
        q, a, _ = direct.EXAMPLES[i]
        e.REPLAY.append((q, a, e.DEFAULT))


def evaluate():
    results = []
    path = e.WORK / f"{e.DEST.name}-generated-continuity.json"

    def decode(case):
        label, history = case
        data = dict(
            model="Cardinal-M",
            messages=e.native.messages(history),
            temperature=0,
            seed=471,
            max_tokens=42,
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
            json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        )
        with open_probe(request, 900) as response:
            item = json.load(response)
        if item.get("cardinal_trial_checkpoint") != e.DEST.name:
            raise ValueError("The requested weights did not serve this run")
        return dict(
            case=label,
            question=history[-1],
            reply=item["choices"][0]["message"]["content"],
            finish=item["choices"][0]["finish_reason"],
        )

    with ThreadPoolExecutor(max_workers=len(FREE)) as workers:
        jobs = [workers.submit(decode, case) for case in FREE]
        for job in as_completed(jobs):
            answer = job.result()
            results.append(answer)
            path.write_text(json.dumps(results, indent=2))
            print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluate-only", action="store_true")
    args = cli.parse_args()
    setup()
    if args.evaluate_only:
        evaluate()
    else:
        e.prefetch(len(e.TRAIN) - len(EXAMPLES))
        e.fit()
