"""Sample an existing desktop multiplayer session without injecting events or chat."""

import argparse
import json
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def manager(action=None):
    base = "http://127.0.0.1:8085"
    with urlopen(base, timeout=5) as response:
        token = re.search(r'token="([^"]+)"', response.read().decode()).group(1)
    request = Request(
        base + ("/multiplayer" if action else "/multiplayer/status"),
        data=json.dumps(action or {}).encode(),
        headers={
            "Origin": base,
            "Content-Type": "application/json",
            "X-Cardinal-Desktop": token,
        },
    )
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def snapshot(brain=False, eye_output=None):
    row = manager()
    result = {
        key: row[key]
        for key in (
            "phase",
            "busy",
            "profile",
            "resident",
            "persona",
            "version",
            "steps",
            "distance",
            "motor",
            "received",
            "delivered",
            "speech_kind",
            "channel",
            "last_line",
            "message",
            "echo_format",
            "delivery_issue",
            "eyesight",
            "journey",
        )
        if key in row
    }
    if (brain or eye_output) and row.get("phase") == "connected":
        with urlopen("http://127.0.0.1:8084/state", timeout=8) as response:
            live = json.load(response).get("minecraft", {})
        frame, initiative = live.get("frame", {}), live.get("initiative", {})
        if frame.get("account_name") != row.get("profile") or not frame.get(
            "account_name"
        ):
            return result
        result["scene"] = {
            k: frame[k]
            for k in (
                "roleplay_persona",
                "place",
                "position",
                "x",
                "y",
                "z",
                "journey",
                "underfoot",
                "ahead",
                "health",
                "food",
                "within_earshot",
                "chat_mode",
            )
            if k in frame
        }
        eye = (
            frame.get("neuro", {}).get("open_imagination", {}).get("resident_eye") or {}
        )
        if eye and eye.get("session") == live.get("session", frame.get("session")):
            result["eye"] = {
                k: eye[k]
                for k in (
                    "width",
                    "height",
                    "stamp",
                    "session",
                    "source",
                    "asset_version",
                    "sample_count",
                    "measured_cells",
                )
                if k in eye
            }
            if eye_output:
                query = urlencode(
                    {"kind": "eye", "id": eye["stamp"], "session": eye["session"]}
                )
                try:
                    with urlopen(
                        "http://127.0.0.1:8084/brain/visual-exposure.png?" + query,
                        timeout=8,
                    ) as response:
                        pixels = response.read()
                    if pixels.startswith(b"\x89PNG\r\n\x1a\n"):
                        eye_output.write_bytes(pixels)
                except HTTPError as error:
                    if error.code not in (404, 409):
                        raise
        result["motor_source"] = live.get("motor", {}).get("source")
        result["initiative"] = {
            k: initiative[k]
            for k in (
                "state",
                "kind",
                "unacknowledged",
                "next_in_seconds",
                "draft_checks",
                "outcome",
            )
            if k in initiative
        }
        result["undelivered"] = [
            e.get("text")
            for e in live.get("events", [])
            if e.get("kind") == "speech undelivered"
        ][-2:]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seconds", type=int, default=0)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--brain", action="store_true")
    cli.add_argument(
        "--until-checkpoint",
        action="store_true",
        help="Finish early when the server menu confirms the return destination.",
    )
    cli.add_argument(
        "--brief",
        action="store_true",
        help="Print position and route progress to the console; keep full observations in the JSON file.",
    )
    cli.add_argument(
        "--eye-output",
        type=Path,
        help="Save the latest neurally decoded PNG for this remote session.",
    )
    cli.add_argument(
        "--session",
        choices=("connect", "disconnect"),
        help="Use the previously approved desktop settings.",
    )
    args = cli.parse_args()
    if args.session:
        current = manager()
        prefs = current["settings"]
        if prefs.get("address") not in ("mc.lotc.co", "mc.lotc.co:25565") or prefs.get(
            "approved_roleplay_account"
        ) != prefs.get("account"):
            cli.error(
                "Select the approved Lord of the Craft profile in the desktop manager first."
            )
        manager(dict(prefs, action=args.session))
    start = time.monotonic()
    samples = []
    while True:
        row = snapshot(args.brain, args.eye_output)
        elapsed = round(time.monotonic() - start)
        if not samples or row != samples[-1]["state"]:
            samples.append(dict(elapsed=elapsed, state=row))
            observation = samples[-1]
            trip = {
                **(row.get("journey") or {}),
                **(row.get("scene", {}).get("journey") or {}),
            }
            if args.brief:
                observation = dict(
                    elapsed=elapsed,
                    phase=row.get("phase"),
                    position=row.get("scene", {}).get("position"),
                    state=trip.get("state"),
                    remaining=trip.get("remaining"),
                    road=trip.get("road_index"),
                    waypoint=trip.get("waypoint"),
                    checkpoint=trip.get("checkpoint", {}).get("status"),
                )
            print(json.dumps(observation, ensure_ascii=True), flush=True)
        verified = (row.get("journey") or {}).get("checkpoint", {}).get("verified")
        if (
            elapsed >= args.seconds
            or not row.get("busy")
            or (args.until_checkpoint and verified)
        ):
            break
        time.sleep(min(4, args.seconds - elapsed))
    if args.output:
        args.output.write_text(json.dumps(samples, indent=2) + "\n", encoding="utf8")
