"""Replay private, unscripted Minecraft turns against the running resident checkpoint."""

import argparse
import json
import statistics
import time
from pathlib import Path
from urllib.request import urlopen

from cardinal_regulation import AXES, regulating
from cardinal_shared_speech import shared_reply, voluntary_remark
from cardinal_world import Resident, chat_length, checkpoint_request


def run(holdout=False):
    results = []
    folder = Path(__file__).resolve().parents[1] / "artifacts/cardinal-performance"
    destination = folder / (
        "first-drafts-held-out.json" if holdout else "first-drafts.json"
    )
    destination.parent.mkdir(exist_ok=True, parents=True)
    room = dict(
        day=True,
        sheltered=True,
        wet=False,
        underfoot="smooth_sandstone",
        ahead="stone_bricks",
        precipitation="none",
        surroundings=["sea lantern", "oak door"],
    )
    state = dict.fromkeys(AXES, 0.12)
    state.update(curiosity=0.65, affiliation=0.4)
    cases = [
        (206, "HazelFinch", "Would you rather go outside or stay here?", []),
        (
            209,
            "SlateWren",
            "I was thinking of calling this room Lantern Hall. What do you think?",
            [],
        ),
        (
            214,
            "HazelFinch",
            "What did I suggest we call the bridge?",
            [
                (
                    "I think the bridge should be called Willow Crossing.",
                    "I like that name.",
                )
            ],
        ),
        (81, None, None, []),
        (238, "MintOwl", None, []),
        (271, "SlateWren", "Which block are you standing on?", []),
    ]
    if holdout:
        cases = [
            (721, "GroveBirch", "Do you want to head out or wait until morning?", []),
            (
                739,
                "AmberSwift",
                "What was the name of the boat I mentioned?",
                [
                    (
                        "I've named my new boat Silver Minnow.",
                        "That's a good name for a boat.",
                    )
                ],
            ),
            (746, "GroveBirch", "What's the ground beneath your feet made of?", []),
            (757, None, None, []),
            (765, "BayLark", None, []),
            (783, "ValeRowan", "I'm new here. What should I call you?", []),
        ]
    for tick, visitor, question, history in cases:
        drafts = []
        frame = dict(room, tick=tick, neuro=dict(regulation=state))

        def generate(messages, budget, *, social):
            start = time.perf_counter()
            with urlopen(
                checkpoint_request(messages, budget, False, social=social), timeout=240
            ) as response:
                packet = json.load(response)
            words = packet["choices"][0]["message"]["content"].strip()
            drafts.append(
                dict(
                    words=words,
                    wall_s=round(time.perf_counter() - start, 2),
                    **packet["timings"],
                )
            )
            return words

        with regulating(frame):
            if question:
                if holdout and tick == 783:
                    from cardinal_dialogue import speech_context, conversational_context

                    resident = Resident()
                    frame.update(body_type="player", place="mansion")
                    messages, controls = speech_context(
                        resident, frame, question, visitor, chat_length
                    )
                    messages = conversational_context(
                        messages,
                        controls,
                        frame,
                        visitor,
                        "Cardinal",
                        question,
                        history=history,
                    )
                    controls["use_checkpoint_memory"] = True
                else:
                    messages, controls = shared_reply(
                        "Cardinal",
                        visitor,
                        question,
                        frame,
                        {"channel": "public"},
                        history,
                        "",
                        None,
                        chat_length,
                        1024,
                    )
                answer = generate(messages, 48, social=controls)
            else:
                answer = voluntary_remark(frame, "Cardinal", visitor, [], generate)
        row = dict(
            visitor=visitor,
            question=question or ("opening" if visitor else "alone"),
            drafts=drafts,
            delivered=answer,
        )
        results.append(row)
        stats = dict(
            completed=len(results),
            first_attempts=sum(len(x["drafts"]) == 1 for x in results),
            median_first_draft_seconds=round(
                statistics.median(x["drafts"][0]["wall_s"] for x in results), 2
            ),
        )
        report = dict(
            method="Private replay through the live checkpoint with simulated public observations. No game chat sent.",
            results=results,
            **stats,
        )
        pending = destination.with_suffix(".pending")
        pending.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
        )
        pending.replace(destination)
        print(json.dumps(row, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    run(parser.parse_args().holdout)
