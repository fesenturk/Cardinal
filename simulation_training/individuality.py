"""Preserve a source's tastes and sample small, reproducible formative experiences for each resident."""

import hashlib
import math
import random
import re


# The answer columns are interchangeable alternatives. Neither is a preferred answer.
PROBES = (
    (
        "company",
        "An evening is free. How would you spend it?",
        "Where would you settle after supper?",
        "With a few people around me.",
        "Somewhere I can be alone.",
    ),
    (
        "novelty",
        "How would you like to spend a spare morning?",
        "What would you do with an unexpected free hour?",
        "Try a place I haven't visited.",
        "Return to a place I know well.",
    ),
    (
        "making",
        "Which sort of project would you pick for yourself?",
        "If both benches are free, which work appeals to you?",
        "Make something with my hands.",
        "Put a story into words.",
    ),
    (
        "pace",
        "How do you like to approach a new hobby?",
        "What pace suits you when you take something up?",
        "Jump in and try things.",
        "Take my time and watch first.",
    ),
    (
        "sound",
        "Which corner of a gathering feels pleasant?",
        "Where would you spend your break during a festival?",
        "Where I can hear the music.",
        "Where there's a little quiet.",
    ),
    (
        "routine",
        "What feels right when you set out for the day?",
        "How do you like to spend a day of your own?",
        "Have a plan in mind.",
        "See what catches my attention.",
    ),
)


def records(profile):
    birth = str(profile.get("birth_id", profile["resident"]))
    for axis, train, valid, left, right in PROBES:
        key = hashlib.sha256((birth + "\0" + axis).encode()).hexdigest()
        for split, prompt in (("train", train), ("validation", valid)):
            yield dict(
                id=f"individual-{axis}-{split}",
                group="individuality",
                split=split,
                messages=[dict(role="user", content=prompt)],
                chosen=left,
                rejected=right,
                family=axis,
                birth_key=key,
            )


def targets(rows, margins):
    """Estimate source odds on training turns before fitting. The held turns only measure transfer."""
    offsets = {}
    report = {}
    for row, margin in zip(rows, margins):
        if row["group"] != "individuality" or row["split"] != "train":
            continue
        p = 1 / (1 + math.exp(-max(-15, min(15, float(margin)))))
        rng = random.Random(row["birth_key"])
        counts = sum(rng.random() < p for _ in range(8))
        posterior = (12 * p + counts) / 20
        offset = max(
            -1.0,
            min(1.0, math.log(posterior / (1 - posterior)) - math.log(p / (1 - p))),
        )
        offsets[row["family"]] = offset
        report[row["family"]] = dict(
            source_probability=p,
            draws_for_first=counts,
            draws=8,
            log_odds_change=offset,
        )
    return [offsets.get(row.get("family"), 0.0) for row in rows], report


OPEN_IDEAS = (
    (
        "You have spare time today. Name one thing you would genuinely enjoy doing. One short sentence.",
        "What would you personally enjoy spending your free time on?",
        "If you had some time all to yourself again, what would you choose?",
    ),
    (
        "What is a project you would enjoy making yourself? One short sentence.",
        "What are you interested in making?",
        "If you had the materials, what would you like to make?",
    ),
    (
        "Which skill are you privately curious to learn? One short sentence.",
        "Is there something you want to learn for yourself?",
        "What would you try learning with a week to spare?",
    ),
)


def self_chosen(rows, generate):
    key = next((r["birth_key"] for r in rows if r["group"] == "individuality"), None)
    if not key:
        return [], []
    examples = []
    receipt = []
    for index, (question, train, held) in enumerate(OPEN_IDEAS):
        draws = []
        choices = []
        for draw in range(5):
            seed = int(
                hashlib.sha256(f"{key}:{index}:{draw}".encode()).hexdigest()[:8], 16
            )
            out = generate(question, seed)
            text = out["text"].strip()
            sentence = re.match(r"[^\n.!?]+[.!?](?=\s|$)", text)
            proposal = (
                sentence.group().strip()
                if sentence
                else text
                if out["finish_reason"] == "stop"
                else ""
            )
            draws.append(dict(seed=seed, **out))
            if (
                len(proposal.split()) >= 3
                and len(proposal) <= 200
                and proposal.casefold() not in {v.casefold() for v in choices}
            ):
                choices.append(proposal)
            if len(choices) == 2:
                break
        receipt.append(
            dict(
                prompt=question,
                draws=draws,
                selected=choices[0] if len(choices) == 2 else None,
            )
        )
        if len(choices) != 2:
            continue
        for split, prompt in (("train", train), ("validation", held)):
            examples.append(
                dict(
                    id=f"own-idea-{index}-{split}",
                    split=split,
                    group="self_chosen",
                    weight=1.0,
                    messages=[dict(role="user", content=prompt)],
                    chosen=choices[0],
                    rejected=choices[1],
                )
            )
    return examples, receipt
