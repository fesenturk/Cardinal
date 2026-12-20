"""Check a single explicitly offered, currently visible block on the private live server."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
import uuid
from local_server import LAB, ROOT

sys.path.insert(0, str(ROOT))
from cardinal_food import verified_bite


def game():
    with urllib.request.urlopen("http://127.0.0.1:8084/state", timeout=8) as response:
        return json.load(response)["minecraft"]


def save(path, data):
    temp = path.with_suffix(".next")
    temp.write_text(json.dumps(data, indent=2), encoding="utf8")
    temp.replace(path)


def hear(session, tick, prompt, pos, event):
    payload = dict(
        session=session,
        tick=tick,
        speaker="TableCheck",
        text=prompt,
        event_id=event,
        pointed_target=dict(kind="cake", position=pos),
    )
    auth = (LAB / "bridge.key").read_text().strip()
    req = urllib.request.Request(
        "http://127.0.0.1:8084/minecraft/hear",
        json.dumps(payload).encode(),
        {"X-Cardinal-Bridge": auth, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        if not json.load(response).get("queued"):
            raise RuntimeError("Live request was not queued")


def run(pos):
    path = LAB / "meal-offer-live.json"
    original = game()
    frame = original["frame"]
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous.get("verified") and previous["position"] == pos:
            print("Existing verified live bite", previous["before"], previous["after"])
            return
        if (
            previous.get("session") != original["session"]
            or previous.get("position") != pos
        ):
            raise RuntimeError(
                "A previous operator request is unresolved; inspect it before sending another"
            )
    else:
        previous = {}
    cake = next(
        (
            o
            for o in frame.get("objects", [])
            if o["position"] == pos and o["kind"] == "cake"
        ),
        None,
    )
    if (
        not original["connected"]
        or math.dist(pos, frame["position"]) > 5
        or "cake" not in frame.get("searchable_food", [])
    ):
        raise RuntimeError(
            "The chosen table is not within reach of the updated live player"
        )
    if not cake and not previous:
        hear(
            original["session"],
            frame["tick"],
            "Can you see the cake?",
            pos,
            str(uuid.uuid4()),
        )
        until = time.monotonic() + 15
        while not cake and time.monotonic() < until:
            time.sleep(0.4)
            frame = game()["frame"]
            cake = next(
                (
                    o
                    for o in frame.get("objects", [])
                    if o["position"] == pos and o["kind"] == "cake"
                ),
                None,
            )
        if not cake:
            raise RuntimeError("The player could not get a visual on that block")
    event_id = previous.get("event_id") or str(uuid.uuid4())
    prompt = "I am offering a slice! take one"
    record = previous or dict(
        session=original["session"],
        position=pos,
        before=cake["bites"],
        event_id=event_id,
        utc=datetime.now(timezone.utc).isoformat(),
        speaker="TableCheck",
        prompt=prompt,
        verified=False,
        note="Operator-supplied target, one native interaction in the live mansion.",
    )
    if not previous:
        save(path, record)
        hear(original["session"], frame["tick"], prompt, pos, event_id)
    deadline = time.monotonic() + 70
    while time.monotonic() < deadline:
        current = game()
        if current["session"] != record["session"]:
            raise RuntimeError("Session changed before readback")
        e = next(
            (
                r
                for r in reversed(current["events"])
                if r.get("question") == prompt and r.get("speaker") == "TableCheck"
            ),
            None,
        )
        if e:
            receipt = e.get("table", {})
            after = next(
                (
                    o
                    for o in current["frame"].get("objects", [])
                    if o["position"] == pos
                ),
                None,
            )
            clean = (
                verified_bite(receipt)
                and receipt["position"] == pos
                and receipt["bites_before"] == record["before"]
            )
            observed = (
                after is not None and receipt.get("bites_after") == after["bites"]
            )
            record.update(
                verified=bool(clean and observed),
                receipt=receipt,
                after=after["bites"] if after else None,
                reply=e["text"],
                observed_tick=current["frame"]["tick"],
            )
            save(path, record)
            print(json.dumps(record, ensure_ascii=True))
            if not record["verified"]:
                raise RuntimeError(
                    "The server and visual readback did not both confirm the bite"
                )
            return
        time.sleep(0.35)
    raise TimeoutError("No finished live meal found; do not replay automatically")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("position", type=int, nargs=3)
    run(p.parse_args().position)
