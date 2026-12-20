"""Compare identical native inputs and privately replay the actual game dialogue path."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

from cardinal_activity import focus_with_plan
from cardinal_dialogue import conversational_context, focus_conversation, free_speech
from cardinal_regulation import regulating
from cardinal_world import cardinal_stream, INFERENCE_WORKLOAD
from minecraft.verify_server import read

OUT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/cardinal-world/visual-input-evaluation/drive-expression.json"
)


def numeric(state, level):
    brain = {**state, "felt_needs": {"thirst": 0.0, "sexual_desire": level}}
    body = dict(
        model="Cardinal-M",
        messages=[dict(role="user", content="What physical feeling is on your mind?")],
        temperature=0,
        seed=419,
        max_tokens=1,
        metadata=dict(
            cardinal_mode="checkpoint",
            cardinal_priority="background",
            resident_brain=brain,
            brain_probe=True,
        ),
    )
    request = Request(
        "http://127.0.0.1:8083/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=240) as response:
        result = json.load(response)
    probe = result["resident_brain"]
    return dict(level=level, passes=probe["passes"], logits=probe["first_logits"])


def run(phase, speaker):
    live = read("state")["minecraft"]
    if phase == "before":
        report = dict(regulation=live["frame"]["neuro"]["regulation"])
        cases = [
            e
            for e in live["events"]
            if e.get("kind") == "chat"
            and e.get("speech_receipt", {}).get("focus_episode")
        ]
        report["previous_turns"] = [
            dict(
                speaker=e.get("speaker"),
                question=e["question"],
                reply=e["text"],
                episode=e["speech_receipt"]["focus_episode"],
                physiology=e["speech_receipt"]["physiology"],
                motivation=e["speech_receipt"].get("adult_social_motivation"),
            )
            for e in cases
            if e.get("question", "").strip().casefold().rstrip("?") == "can we have sex"
        ][-1:]
    else:
        report = json.loads(OUT.read_text(encoding="utf8"))
        if report.get("after", {}).get("dialogues"):
            report.setdefault("earlier_dialogue_runs", []).append(report["after"])
    rows = [numeric(report["regulation"], level) for level in (0.02, 0.91)]
    delta = max(
        abs(a - b) for a, b in zip(rows[0]["logits"], rows[1]["logits"], strict=True)
    )
    dialogue_code = Path(__file__).resolve().parents[1] / "cardinal_dialogue.py"
    report[phase] = dict(
        probes=rows,
        maximum_logit_difference=delta,
        dialogue_sha256=hashlib.sha256(dialogue_code.read_bytes()).hexdigest(),
    )

    def save():
        OUT.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
        )

    save()
    print(json.dumps({"phase": phase, "logit_difference": delta}), flush=True)
    if phase != "after":
        return
    if delta <= 0:
        raise RuntimeError(
            "The native decoder has no measured response to changing the drive"
        )
    data = live["frame"]
    neuro = data["neuro"]
    dream = neuro["open_imagination"]
    actual = focus_with_plan(dream, neuro.get("activity_proposals", []))
    if not actual:
        raise RuntimeError(
            "A recalled operator episode is required for the game replay"
        )
    previous = report["previous_turns"][-1] if report.get("previous_turns") else {}
    speaker = (
        speaker
        or previous.get("speaker")
        or next(
            (
                a["name"]
                for a in data.get("avatars", [])
                if a.get("name") and a.get("detail") == "clear"
            ),
            "Visitor",
        )
    )
    actual_bond = (
        previous.get("motivation") if previous.get("speaker") == speaker else None
    )
    trials = [
        (
            "current held thought",
            "Can we have sex?",
            actual,
            actual["thought"],
            actual.get("drives", {}).get("sexual_desire", 0.0),
        )
    ]
    neutral = "I pause for a moment to notice how my body feels."
    for level in (0.02, 0.91):
        trials.append(
            (
                "controlled body report",
                "Are you feeling turned on right now?",
                {"episode": 77, "thought": neutral},
                neutral,
                level,
            )
        )
    answers = []
    report["after"]["dialogues"] = answers
    for label, question, focus, subject, level in trials:
        drives = {"thirst": 0.0, "sexual_desire": level}
        active = {
            **dream,
            "subject": subject,
            "id": focus["episode"],
            "felt_needs": drives,
            "controller_focus": True,
            "scene_attention": {
                "episode": focus["episode"],
                "paths": {"thought": {"recalled": subject}},
            },
        }
        frame = {
            **data,
            "neuro": {
                **neuro,
                "regulation": report["regulation"],
                "open_imagination": active,
            },
        }
        settings = dict(
            seed=417,
            temperature=0.45,
            allow_repeat=False,
            player_body=True,
            recent=[],
            use_checkpoint_memory=True,
        )
        messages = [
            dict(role="system", content="You are Cardinal in Builtmore Mansion."),
            dict(role="user", content=question),
        ]
        messages = conversational_context(
            messages, settings, frame, speaker, "Cardinal", question, None, []
        )
        if actual_bond:
            settings["adult_social_motivation"] = {
                **actual_bond,
                "current_sexual_desire": level,
            }
        messages = focus_conversation(messages, settings, {**focus, "drives": drives})
        work = INFERENCE_WORKLOAD.set("background")
        try:
            started = time.monotonic()
            with regulating(frame):
                answer = "".join(free_speech(cardinal_stream, messages, 52, settings))
        finally:
            INFERENCE_WORKLOAD.reset(work)
        row = dict(
            case=label,
            question=question,
            desire=level,
            reply=answer,
            elapsed_s=round(time.monotonic() - started, 2),
            felt_state_elaborated=bool(settings.get("focus_elaborated")),
            expression=settings.get("focus_expression"),
        )
        answers.append(row)
        save()
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("before", "after"))
    p.add_argument("--speaker", help="Player to use in the private replay")
    a = p.parse_args()
    run(a.phase, a.speaker)
