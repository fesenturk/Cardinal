"""Replay captured Paper observations through the installed checkpoint without sending game chat."""

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cardinal_minecraft import game_senses
from cardinal_world import Resident, cardinal_stream, chat_length
from cardinal_dialogue import speech_context, free_speech
from cardinal_regulation import regulating
import torch


def main():
    lab = ROOT / "artifacts/cardinal-minecraft"
    sighting = lab / "recorded-avatar-26.3.json"
    game = (
        json.loads(sighting.read_text())
        if sighting.exists()
        else json.loads((lab / "integration-report.json").read_text())["current_frame"]
    )
    recordings = json.loads(
        (lab / "server/plugins/CardinalBridge/vision-trial.json").read_text()
    )["cases"]
    questions = []
    if game.get("avatars") and game["avatars"][0].get("skin"):
        questions.append(
            (
                "signed-in player",
                game,
                "What colors are my top and trousers?",
                game["avatars"][0]["name"],
            )
        )
    for label, q in (
        ("blue", "What changed about my outfit?"),
        ("wall", "Can you see what I'm wearing from where you are?"),
    ):
        row = next(x for x in recordings if x["case"] == label)
        questions.append(
            (label, {**game, **row, "players": len(row["avatars"])}, q, "TrialVisitor")
        )
    questions.append(
        ("terrain", game, "What kind of ground is under your feet?", "Visitor")
    )
    rows = []
    for label, frame, q, who in questions:
        r = Resident.load(ROOT / "artifacts/cardinal-world/resident.pt")
        r.brain.sense(game_senses(r, frame))
        messages, social = speech_context(r, frame, q, who, chat_length)
        began = time.monotonic()
        first = None
        text = ""
        with regulating(frame):
            for piece in free_speech(
                cardinal_stream, messages, min(64, 1024 - chat_length(messages)), social
            ):
                text += piece
                if first is None and text.strip():
                    first = round(time.monotonic() - began, 3)
        rows.append(
            dict(
                case=label,
                question=q,
                answer=text.strip(),
                first_text_seconds=first,
                seconds=round(time.monotonic() - began, 3),
                input=messages,
                speech_source="checkpoint",
            )
        )
        (lab / "vision-answers-26.3.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(label, text.strip(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
