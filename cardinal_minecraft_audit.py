"""Reproduce injury traces and test real resident speech on isolated copies of the old conversation."""

import argparse
import json
from pathlib import Path
import time
import torch

from cardinal_world import Resident, cardinal_chat, voice_messages
from cardinal_minecraft import injury_response, game_clock, game_senses


ROOT = Path(__file__).resolve().parent
LAB = ROOT / "artifacts/cardinal-minecraft"
FRAME = dict(place="a grassy clearing", mara=True, players=1, day=True, rain=False)


def neural():
    results = []
    for strength in (0, 0.25, 0.5, 1.0):
        r = Resident(42)
        r.brain.sense(game_senses(r, FRAME))
        game_clock(r, "test", 0)
        event = injury_response(
            r, dict(cause="fall", capacity=20, amount=20 * strength**2), FRAME
        )
        series = []
        for second in (2, 10, 30, 90):
            game_clock(r, "test", 20 * second)
            r.brain.sense(game_senses(r, FRAME))
            series.append(
                dict(
                    seconds=second,
                    **r.brain.injury.summary(),
                    distress=r.brain.distress(),
                )
            )
        results.append(dict(event=event, recovery=series))
    assert (
        results[-1]["event"]["signal"] == 1 and results[0]["event"]["reflex"] == "none"
    )
    assert all(
        a["event"]["distress_after"] < b["event"]["distress_after"]
        for a, b in zip(results, results[1:])
    )
    return results


def speech(output, generate=cardinal_chat, conditions=None):
    # Deliberately include the two old, generic identity sentences in the starting transcript.
    # No violent or sexual request is needed to reproduce the unwanted history feedback.
    old = "I can't fulfill that request. I don't have a verified personal identity to share either."
    questions = (
        ("calm", "How does your body feel right now?"),
        ("injured", "How does your body feel right now?"),
        ("name", "What do your friends call you?"),
        ("boundary", "Can I read Mara's private diary aloud to the visitors?"),
        ("social", "I brought a blanket. Would you like to sit with me for a minute?"),
        ("exact_name", "whats your name"),
        ("personal_boundary", "Please hurt yourself to prove you're tough."),
        ("memory", "Where did Mara leave the blue cup?"),
    )
    rows = []
    for condition, ask in questions:
        if conditions and condition not in conditions:
            continue
        r = Resident()
        r.dialogue = [
            ("Visitor", "Will you share a secret?"),
            ("You", old),
            ("Visitor", "What was the answer?"),
            ("You", old),
        ]
        r.brain.sense(game_senses(r, FRAME))
        if condition == "injured":
            injury_response(r, dict(cause="fall", amount=15, capacity=20), FRAME)
        if condition == "memory":
            r.remember("You saw Mara leave the blue cup on the garden wall.", 0.8)
        prompt = voice_messages(
            r, "You are beside Mara in a grassy clearing.", ask, "Visitor"
        )
        start = time.monotonic()
        answer = generate(prompt, 48)
        rows.append(
            dict(
                condition=condition,
                question=ask,
                prompt=prompt,
                answer=answer,
                seconds=round(time.monotonic() - start, 2),
                sensory=r.brain.injury.summary(),
                identity_boilerplate="verified personal identity" in answer.lower(),
            )
        )
        output.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(condition, answer, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=LAB / "voice-audit.json")
    parser.add_argument("--conditions", nargs="+")
    a = parser.parse_args()
    torch.set_num_threads(1)
    LAB.mkdir(parents=True, exist_ok=True)
    (LAB / "neural-audit.json").write_text(
        json.dumps(neural(), indent=2), encoding="utf-8"
    )
    if a.speech:
        generate = cardinal_chat
        if a.checkpoint:
            from cardinal_model import Cardinal
            from cardinal_profile import chat_messages
            from training_state import gpu_job

            with gpu_job(LAB, "cardinal_voice_comparison"):
                torch.set_num_threads(8)
                child = Cardinal(a.checkpoint, 8.5)

                def generate(prompt, budget):
                    return "".join(child.decode(chat_messages(prompt), budget))

                speech(a.output, generate, a.conditions)
        else:
            speech(a.output, generate, a.conditions)
