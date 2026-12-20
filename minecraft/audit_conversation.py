"""Replay a player's reported conversation and separate follow-ups without sending live game chat."""

import argparse
import json
import re
from pathlib import Path
import sys
import tempfile
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from cardinal_minecraft import MinecraftBridge, game_clock, game_senses, injury_response
from cardinal_regulation import semantic_appraisal
from cardinal_world import Resident


def denies_player_body(answer):
    """Transcription metric for offline evaluations of body grounding."""
    text = answer.casefold().replace("’", "'").replace("don' have", "don't have")
    text = re.sub(r"\b(?:dont|don'?t) (?:got|have got)\b", "don't have", text)
    denial = r"i (?:don't|do not) have (?:an? |any |no |own |physical |real )*|i(?:'ve| have| got) (?:got )?no (?:physical |real )?"
    return bool(
        re.search(
            r"\b(?:i(?:'m| am) (?:just |only |merely )?(?:a |an )?(?:spirit|ghost|disembodied|bodiless)|i(?:'m| am) not (?:quite |really |fully )?human|(?:"
            + denial
            + r")(?:body|hands|eyes|legs|feet|skin|flesh)|i (?:can't|cannot) walk like you(?: do)?|you (?:have|got) (?:a body|legs|skin|feet) (?:but|and) i (?:don't|do not))\b",
            text,
        )
    )


def measure_affect(frame):
    session = str(uuid.uuid4())
    rows = []
    for label in ("quiet", "invitation", "impact"):
        r = Resident()
        game_clock(r, session, 100)
        r.brain.sense(game_senses(r, frame))

        def sample(t):
            return dict(
                seconds=t,
                affect=r.brain.affect.summary(),
                distress=r.brain.distress(),
                social=r.brain.population("social"),
                rapport=r.relationships.get("visitor", {}).get("rapport", 0),
            )

        record = [sample(0)]
        if label == "invitation":
            r.hear_social(
                "Visitor", semantic_appraisal("Walk with me?", addressed=True)
            )
        if label == "impact":
            injury_response(
                r, dict(cause="hit", actor="Visitor", amount=2, capacity=20), frame
            )
        r.brain.sense(game_senses(r, frame))
        record.append(sample(0))
        for elapsed in (5, 20, 60):
            game_clock(r, session, 100 + 20 * elapsed)
            r.brain.sense(game_senses(r, frame))
            record.append(sample(elapsed))
        rows.append(dict(condition=label, samples=record))
    path = ROOT / "artifacts/cardinal-minecraft/affect-response.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf8")


def main(preview_only=False, body_only=False, vision_only=False):
    lab = ROOT / "artifacts/cardinal-minecraft"
    evidence = json.loads((lab / "recorded-avatar-26.3.json").read_text())
    visitor = next(
        a["name"]
        for a in evidence["avatars"]
        if a.get("detail") == "clear" and a.get("name")
    )
    measure_affect(evidence)
    tests = [
        (
            "reported sequence",
            visitor,
            [
                "okay so, am i a good person?",
                "really?",
                "we can meet and know each other then",
                "i want to get closer",
            ],
        ),
        (
            "new conversation",
            "Avery",
            [
                "I called my blue canoe Juniper.",
                "What did I name my canoe?",
                "I snapped at a friend yesterday. How could I make it up to her?",
                "Could you say that again?",
            ],
        ),
    ]
    if preview_only:
        tests = [("live preview", "Taylor", ["Would you come for a walk with me?"])]
    if body_only:
        tests = [
            (
                "body regression",
                visitor,
                [
                    "Are you a human?",
                    "What do you mean not quite human? Can you detail that?",
                    "We both have the same body, don't we?",
                    "Don't you have eyes so you see me?",
                    "What do you mean you don't have a body like I do?",
                ],
            ),
            ("occlusion", "Avery", ["Can you see me?"]),
            (
                "real-world scope",
                "Avery",
                ["Are you a biological human outside the game?"],
            ),
            ("standing", visitor, ["you cant walk?", "Can you feel your legs?"]),
            ("walking", visitor, ["What do your feet feel like?"]),
            ("falling", visitor, ["Can you feel your feet?"]),
        ]
    if vision_only:
        tests = [
            (
                "speaker and body",
                visitor,
                [
                    "you got legs right I see them",
                    "I see them",
                    "What do you see?",
                    "How far away am I?",
                    "Do you have skin?",
                ],
            ),
            ("out of view", "Avery", ["What do you see?"]),
        ]
    if body_only or vision_only:
        hill = json.loads((lab / "player-trial" / "hill-walk.json").read_text())
    output = lab / (
        "speaker-and-sight.json"
        if vision_only
        else "body-schema.json"
        if body_only
        else "speech-preview.json"
        if preview_only
        else "conversation-and-affect.json"
    )
    results = []
    torch.set_num_threads(1)
    for case, speaker, lines in tests:
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            state = Path(tmp) / "resident.pt"
            r = Resident()
            if case == "reported sequence":
                # Exercise migration from the actual bad local history, including three repeated lines.
                r.dialogue = [
                    (speaker, "okay so, am i a good person?"),
                    (
                        "You",
                        "I don't have a verified personal designation to give you.",
                    ),
                ]
                for old in (
                    "really?",
                    "we can meet and know each other then",
                    "i want to get closer",
                ):
                    r.dialogue.extend(
                        [(speaker, old), ("You", "I'm not sure who you are.")]
                    )
            if case in ("body regression", "standing", "walking", "falling"):
                r.dialogue = [
                    (speaker, "Are you a human?"),
                    ("You", "I'm just a spirit of sorts, here to keep you company."),
                    (speaker, "What do you mean?"),
                    ("You", "I mean I don't have a body like you do."),
                    (speaker, "you cant walk?"),
                    (
                        "You",
                        "I mean, I can't walk like you do. I've got no legs to take a step with.",
                    ),
                ]
            r.save(state)
            bridge = MinecraftBridge(state, threading.Lock(), Path(tmp) / "key")
            session = str(uuid.uuid4())
            # Replay the texture/terrain capture through the same speech entry point. The
            # heartbeat stays live for long GPU operations and publishes to no Minecraft client.
            visible = case in {
                "reported sequence",
                "body regression",
                "standing",
                "walking",
                "falling",
                "speaker and body",
            }
            frame = {
                **evidence,
                "tick": 200,
                "avatars": evidence["avatars"] if visible else [],
                "recognition": evidence["recognition"] if visible else [],
            }
            if body_only or vision_only:
                posture = (
                    case if case in ("walking", "falling", "standing") else "standing"
                )
                captured = next(
                    row
                    for row in reversed(hill["trace"])
                    if row["legs"]["posture"] == posture
                )
                frame.update(
                    body_type=hill["body"],
                    pose=captured["pose"],
                    legs=captured["raw_legs"],
                )
                frame["neuro"] = bridge.connectome.frame(session, frame)
                frame["neuro"]["legs"] = captured["legs"]
            with bridge.condition:
                bridge.session = session
                bridge.frame = frame
                bridge.seen_at = time.monotonic()
            done = threading.Event()

            def heartbeat():
                while not done.wait(0.5):
                    with bridge.condition:
                        bridge.seen_at = time.monotonic()
                        bridge.frame["tick"] += 10

            t = threading.Thread(target=heartbeat, daemon=True)
            t.start()
            try:
                for line in lines:
                    start = time.monotonic()
                    answer = bridge.talk(speaker, line)
                    event = bridge.snapshot()["events"][-1]
                    if body_only and (
                        denies_player_body(answer)
                        or event.get("speech_source") != "checkpoint"
                        or event.get("embodied_choice")
                    ):
                        raise RuntimeError(
                            f"Body regression failed at {line!r}: {answer!r}"
                        )
                    if vision_only:
                        if line == "I see them" and (
                            event["perceptual_choice"] or "blocks away" in answer
                        ):
                            raise RuntimeError("Speaker observation misrouted")
                        if (
                            line == "What do you see?"
                            and visible
                            and (
                                "see you" not in answer.casefold()
                                or "blocks away" in answer.casefold()
                            )
                        ):
                            raise RuntimeError(
                                "Visible interlocutor not addressed directly"
                            )
                        if (
                            line == "What do you see?"
                            and not visible
                            and "see you" in answer.casefold()
                        ):
                            raise RuntimeError("Unseen speaker falsely identified")
                    results.append(
                        dict(
                            case=case,
                            speaker=speaker,
                            question=line,
                            answer=answer,
                            seconds=round(time.monotonic() - start, 2),
                            first_text_seconds=event["first_text_seconds"],
                            first_preview_seconds=event.get(
                                "first_preview_seconds", event["first_text_seconds"]
                            ),
                            affect=Resident.load(state).brain.affect.summary(),
                            choice_menu=event["perceptual_choice"],
                            embodied_choice=event.get("embodied_choice", False),
                            motor_report=event.get("motor_report", False),
                            measured_posture=frame.get("neuro", {})
                            .get("legs", {})
                            .get("posture"),
                            redrafts=event.get("redrafts", 0),
                        )
                    )
                    output.write_text(
                        json.dumps(results, indent=2, ensure_ascii=False),
                        encoding="utf8",
                    )
                    print(case, line, "=>", answer, flush=True)
            finally:
                done.set()
                t.join()
                bridge.close()
                bridge.worker.join(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--body-only", action="store_true")
    parser.add_argument("--vision-only", action="store_true")
    args = parser.parse_args()
    main(args.preview_only, args.body_only, args.vision_only)
