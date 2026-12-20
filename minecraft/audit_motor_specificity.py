"""Replay measured neural interventions against identical Minecraft opportunities."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_regulation import voluntary_action_ready
from embodied_motivation import choose_behavior


def main():
    folder = ROOT / "artifacts/cardinal-world/connectomes"
    measured = json.loads((folder / "neural-impulses.json").read_text())
    sample_time = str(measured["primary_time_seconds"])
    states = {"sham": measured["sham"]["trace"][sample_time]}
    for name, trial in measured["arms"].items():
        states[name] = trial["doses"]["0.85"]["trace"][sample_time]
        states[name + " matched control"] = trial["control"]["trace"][sample_time]
    results = []
    for name, state in states.items():
        for kind, subject in (("entity", "sheep"), ("block", "dirt")):
            opportunity = {"kind": kind, "name": subject, "handle": "observed"}
            winner, scores = choose_behavior(state, state["choice"], [opportunity])
            permitted = voluntary_action_ready(state)
            results.append(
                dict(
                    intervention=name,
                    available=subject,
                    anger=state["anger"],
                    pain=state["nociception"],
                    motor_proposal=state["choice"],
                    hand_available=permitted,
                    selected=scores["options"][scores["chosen"]]["act"]
                    if permitted and winner
                    else state["choice"],
                    scores=scores["options"],
                )
            )
    report = dict(
        source="neural-impulses.json",
        seconds=measured["primary_time_seconds"],
        stimulus=0.85,
        test="offline action selection",
        results=results,
    )
    (folder / "neural-motor-controls.json").write_text(json.dumps(report, indent=2))
    for row in results:
        print(row["intervention"], row["available"], row["selected"])


if __name__ == "__main__":
    main()
