"""Compare measured, relabeled and disconnected networks on unseen synthetic bearings."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from cardinal_connectome import (
    HeadingReference as Connectome,
)  # Historical 152-neuron baseline replay.
from cardinal_minecraft import game_senses
from cardinal_world import Resident


def audit_legs(composite=False):
    """Keep head rotation, frame timing and pose fixed, mask only the leg channel."""
    lab = ROOT / "artifacts/cardinal-minecraft/player-trial"
    torch.set_num_threads(1)
    if composite:
        from cardinal_connectome import Connectome as Circuit
    else:
        Circuit = Connectome
    rows = json.loads((lab / "hill-walk.json").read_text())["trace"]
    conditions = {}
    for mode in ("observed", "masked"):
        circuit = Circuit()
        resident = Resident()
        trace = []
        for row in rows:
            frame = dict(tick=row["tick"], pose=row["pose"], light=0)
            if mode == "observed":
                frame["legs"] = row["raw_legs"]
            output = circuit.frame("hill-replay", frame)
            resident.brain.sense(game_senses(resident, {**frame, "neuro": output}))
            trace.append(
                dict(
                    tick=row["tick"],
                    postcentral=float(
                        circuit.human_rates[circuit.somatosensory].mean()
                    ),
                    precentral=output["precentral"],
                    effort=resident.brain.population("effort"),
                )
            )
        conditions[mode] = {
            f"peak_{k}": round(max(item[k] for item in trace), 5)
            for k in ("postcentral", "precentral", "effort")
        }
    if not all(
        conditions["observed"][k] > conditions["masked"][k]
        for k in conditions["masked"]
    ):
        raise RuntimeError(
            "Leg afferents did not reach every expected controller readout"
        )
    report = dict(
        source="player-trial/hill-walk.json",
        samples=len(rows),
        comparison="Same recorded pose and head rotation, quiet visual and auditory channels",
        conditions=conditions,
    )
    if composite:
        report["spiking_nodes"] = circuit.spiking.report()["nodes"]
    (
        lab / ("leg-ablation-spiking.json" if composite else "leg-ablation.json")
    ).write_text(json.dumps(report, indent=2))
    print(report)


def main():
    torch.set_num_threads(1)
    rows = []
    for control in ("measured", "shuffled", "disconnected"):
        trials = []
        for bearing in range(-165, 180, 30):
            for sign in (-1, 1):
                c = Connectome(control)
                c.step(0.2, bearing=bearing, strength=0.9, sensory=(0.0, 1.0, 0.0))
                movement = 0.0
                for step in range(20):
                    turn = sign * (1.4 + 0.75 * math.sin(step * 0.39))
                    movement += turn
                    state = c.step(0.2, turn, sensory=(0.0, 0.0, 0.0))
                actual = state["bearing_degrees"]
                trials.append(
                    dict(
                        cue=bearing,
                        rotation=round(movement, 3),
                        estimated=actual,
                        confidence=state["directional_confidence"],
                        error=None
                        if actual is None
                        else round(
                            abs(math.remainder(actual - (bearing - movement), 360)), 3
                        ),
                    )
                )
        errors = [t["error"] for t in trials if t["error"] is not None]
        auditory = Connectome(control)
        trace = []
        for i in range(15):
            trace.append(auditory.step(0.2, sensory=(0.0, float(i < 4), 0.0)))
        rows.append(
            dict(
                wiring=control,
                bearings=len(trials),
                reported=len(errors),
                mean_error_degrees=round(statistics.mean(errors), 3)
                if errors
                else None,
                mean_confidence=round(
                    statistics.mean(t["confidence"] for t in trials), 5
                ),
                peak_parietal_auditory=max(t["parietal"] for t in trace),
                peak_precentral_auditory=max(t["precentral"] for t in trace),
                trials=trials,
            )
        )
    out = ROOT / "artifacts/cardinal-world/connectomes/ablation.json"
    out.write_text(
        json.dumps(
            dict(
                seconds_without_directional_cue=4,
                confidence_cutoff=0.018,
                conditions=rows,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    for r in rows:
        print({k: v for k, v in r.items() if k != "trials"})
    if (
        rows[0]["reported"] != 24
        or rows[0]["mean_error_degrees"] > 18
        or rows[0]["mean_confidence"] < 2 * rows[1]["mean_confidence"]
    ):
        raise RuntimeError("Measured heading circuit did not meet the functional check")
    if not (
        rows[0]["peak_parietal_auditory"] > 0 and rows[2]["peak_parietal_auditory"] == 0
    ):
        raise RuntimeError("Human structural edges did not carry the auditory pulse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legs",
        action="store_true",
        help="Replay the Paper hill with and without leg afferents.",
    )
    parser.add_argument(
        "--composite",
        action="store_true",
        help="Use the deployed whole-graph spiking circuit for the gait replay.",
    )
    args = parser.parse_args()
    if args.legs:
        audit_legs(args.composite)
    else:
        main()
