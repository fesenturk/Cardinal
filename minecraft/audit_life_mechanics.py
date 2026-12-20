"""Operate the four desktop posture controls and read the game's physical and neural receipts."""

import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

from local_server import LAB

BASE = "http://127.0.0.1:8085"


def run():
    with urlopen(BASE, timeout=8) as response:
        page = response.read().decode()
    token = re.search(r'token="([\w-]+)"', page).group(1)
    rows = []
    for verb, expected in (
        ("sit", "sitting"),
        ("stand", "standing"),
        ("lie", "lying"),
        ("stand", "standing"),
        ("crawl", "crawling"),
        ("stand", "standing"),
    ):
        command = Request(
            BASE + "/posture",
            json.dumps({"posture": verb}).encode(),
            {
                "Content-Type": "application/json",
                "Origin": BASE,
                "X-Cardinal-Desktop": token,
            },
        )
        with urlopen(command, timeout=10) as response:
            ticket = json.load(response)["request"]
        start = time.monotonic()
        while time.monotonic() - start < 12:
            with urlopen("http://127.0.0.1:8084/state", timeout=6) as response:
                frame = json.load(response)["minecraft"]["frame"]
            action = frame.get("player_action", {})
            if (
                action.get("request") == ticket
                and action["state"] == "done"
                and frame["life"]["posture"] == expected
                and frame["neuro"]["legs"]["posture"] == expected
            ):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError(
                f"The game did not confirm {verb}: {action}, {frame.get('life')}"
            )
        row = dict(
            requested=verb,
            request=ticket,
            tick=frame["tick"],
            posture=frame["life"]["posture"],
            neural_posture=frame["neuro"]["legs"]["posture"],
            receipt=action["state"],
            season=frame["life"]["season"],
            temperature_c=frame["life"]["temperature_c"],
        )
        rows.append(row)
        print(verb, row["posture"], row["temperature_c"], flush=True)
    path = LAB / "player-trial/desktop-life-mechanics.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
