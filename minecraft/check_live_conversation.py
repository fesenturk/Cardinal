"""Replay nearby conversation with the running fused decoder and a private copy of resident history."""

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from cardinal_dialogue import (
    CONVERSATION_VERSION,
    conversational_context,
    exchanges,
    free_speech,
    speech_context,
)
from cardinal_regulation import regulating
from cardinal_world import Resident, cardinal_stream, chat_length
from cardinal_denoising import FOLDER


def run(speaker=None):
    torch.set_num_threads(1)
    with urlopen("http://127.0.0.1:8084/state", timeout=15) as response:
        game = json.load(response)["minecraft"]
    frame = dict(game["frame"])
    speaker = speaker or next(
        (
            a["name"]
            for a in frame.get("avatars", [])
            if a.get("name") and a.get("detail") == "clear"
        ),
        "Visitor",
    )
    resident_name = frame.get("body") or "Cardinal"
    frame["own_movement"] = {
        k: game["motor"][k] for k in ("action", "source") if k in game["motor"]
    }
    frame["recent_hand_action"] = next(
        (
            {k: e[k] for k in ("verb", "outcome", "tick") if k in e}
            for e in reversed(game["events"])
            if e.get("kind") == "native action feedback"
            and frame["tick"] - e["tick"] <= 600
        ),
        {},
    )
    resident = Resident.load(ROOT / "artifacts/cardinal-world/resident.pt")
    rows = []
    for line in (
        "do you love me",
        "Why?",
        "Can we talk for a minute?",
        "If we could visit a forest or the sea, which would you pick?",
    ):
        start = time.monotonic()
        m, c = speech_context(
            resident, frame, line, speaker, chat_length, picture_at_contact={}
        )
        m = conversational_context(
            m,
            c,
            frame,
            speaker,
            resident_name,
            line,
            resident.relationships.get(speaker.casefold()),
            exchanges(resident, speaker, version=CONVERSATION_VERSION),
        )
        if m[0]["role"] == "system":
            c["compact_native"] = False
        first = None

        def preview(_):
            nonlocal first
            if first is None:
                first = round(time.monotonic() - start, 2)

        try:
            with regulating(frame):
                answer = "".join(
                    free_speech(cardinal_stream, m, 48, c, on_preview=preview)
                )
            resident.record_speech(speaker, line, answer, "Cardinal-M")[
                "conversation_version"
            ] = CONVERSATION_VERSION
            error = None
        except (OSError, RuntimeError, ValueError) as exc:
            answer = ""
            error = str(exc)
        row = dict(
            question=line,
            reply=answer,
            error=error,
            seconds=round(time.monotonic() - start, 2),
            first_preview_s=first,
            input_tokens=chat_length(m),
            motor=frame["own_movement"],
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
        (FOLDER / "conversation-replay.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--speaker",
        help="Player to use in the private replay. Defaults to a visible visitor.",
    )
    run(parser.parse_args().speaker)
