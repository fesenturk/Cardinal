"""Inspect an autonomous activity and isolate the effect of the held item on the prior."""

import argparse
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_desire import preferences


def main(after_tick=None):
    deadline = time.monotonic() + 210
    while True:
        with urlopen("http://127.0.0.1:8084/state", timeout=8) as response:
            game = json.load(response)["minecraft"]
        proposal = game.get("plan") or {}
        history = (
            (game.get("frame") or {}).get("neuro", {}).get("activity_proposals", [])
        )
        if after_tick is None or (
            proposal.get("tick", -1) > after_tick
            and history
            and history[-1]["tick"] == proposal["tick"]
        ):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "No new autonomous proposal within the observation period"
            )
        time.sleep(3)
    if not game["connected"]:
        raise RuntimeError("Minecraft has no live player-body frame")
    frame = game["frame"]
    brain = frame["neuro"]
    actual = frame.get("player_action", {}).get("held")
    scores = {}
    for held in dict.fromkeys([actual, "air"]):
        revised = {
            **frame,
            "player_action": {**frame.get("player_action", {}), "held": held},
        }
        ranking = preferences(
            revised, brain["regulation"], brain["emotions"], {}, limit=None
        )
        scores[held] = next(
            row["share"] for row in ranking if row["activity"] == "reading"
        )
    report = dict(
        held=actual,
        place=frame.get("place"),
        tick=frame["tick"],
        live_ranks=brain["activity_desires"],
        item_ablation_with_no_habit_history=scores,
        proposals=brain["activity_proposals"],
        last_motor_step=game["plan"].get("choice"),
        offered_steps=game["plan"].get("offered_steps"),
        visual_episode=game["plan"].get("visual_episode_id"),
        recent_errors=[
            e["text"] for e in game["events"] if e.get("kind") == "plan unavailable"
        ][-2:],
    )
    print(json.dumps(report, ensure_ascii=True), flush=True)
    if report["proposals"]:
        dest = ROOT / "artifacts/cardinal-minecraft/open-activity-live.json"
        dest.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--after-tick",
        type=int,
        help="Wait for a new committed plan after this game tick.",
    )
    main(parser.parse_args().after_tick)
