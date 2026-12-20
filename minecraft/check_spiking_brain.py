"""Matched-input ablation of whole-graph spike feedback, including the live native decoder."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import Connectome
from cardinal_regulation import (
    AXES,
    MOTOR_AXES,
    MOTOR,
    motor_policy,
    semantic_appraisal,
)
from check_live_whole_brain import sample, served_checkpoint

OUTPUT = ROOT / "artifacts/cardinal-world/connectomes/spike-feedback-audit.json"
CASES = (
    "quiet",
    "sight and footsteps",
    "social rebuke",
    "friendly greeting",
    "impact",
    "spoken reply",
    "motor intention",
    "action feedback",
    "unexpected movement",
)


def stimulate(brain, case, index, words):
    sensory = (0.0, 0.0, 0.0)
    legs = None
    if case == "sight and footsteps":
        sensory = (0.8, 0.35, 0.22)
        legs = torch.tensor(
            (0.95, 0.05, 0.7, 0.0) if index % 2 else (0.05, 0.95, 0.7, 0.0)
        )
    if case in words and index in (0, 5):
        appraisal, source = words[case]
        brain.language_event(appraisal, source)
    if case == "impact":
        if index == 0:
            brain.injury_event(0.8)
        brain.body_inputs = {
            "injury": {
                "fast": 0.8 * math.exp(-index / 3),
                "soreness": 0.45 * math.exp(-index / 10),
            }
        }
    if case == "action feedback" and index in (0, 4, 8):
        brain.action_result(index != 4)
    if case == "unexpected movement":
        # An independent game observation contradicts the movement forecaster.
        distance = 0.95 * (index % 2)
        brain.predict_motion(
            "paired",
            {
                "tick": 4 * index + 1,
                "position": [distance, 0.0, 0.0],
                "pose": {"speed": 0.0},
                "navigation": {},
            },
            "rest",
        )
    return brain.step(0.2, sensory=sensory, legs=legs)


def main(native, output=OUTPUT):
    torch.set_num_threads(1)
    yes, no = Connectome(), Connectome(spike_feedback=False)
    baseline = yes.save_dynamic()
    words = {
        case: (semantic_appraisal(line, addressed=source == "heard"), source)
        for case, line, source in (
            ("social rebuke", "You're a nasty, selfish jerk.", "heard"),
            (
                "friendly greeting",
                "I missed you, my friend. I'm glad you're here.",
                "heard",
            ),
            ("spoken reply", "It's good to have you here with me.", "speech"),
            ("motor intention", "I'd like to go explore with you.", "intention"),
        )
    }
    report = dict(
        fly_neurons=yes.graph.fly_count,
        human_parcels=len(yes.graph.labels),
        sparse_connections=yes.graph.matrix.values().numel(),
        spike_feedback=yes.spiking.feedback,
        microstep_seconds=yes.spiking.microstep,
        cases={},
    )
    timings = []
    for case in CASES:
        for brain in (yes, no):
            brain.body_inputs = {}
            brain.last_channels = {}
            brain.restore(baseline)
        axis_delta = 0.0
        motor_delta = 0.0
        choices = 0
        native_pair = None
        for i in range(16):
            start = time.perf_counter()
            result = stimulate(yes, case, i, words)
            timings.append((time.perf_counter() - start) * 1000)
            control = stimulate(no, case, i, words)
            a, b = result["regulation"], control["regulation"]
            d = max(abs(a[k] - b[k]) for k in AXES)
            if native_pair is None or d > axis_delta:
                native_pair = [a, b]
            axis_delta = max(axis_delta, d)
            motors = MOTOR @ torch.tensor([a[k] - b[k] for k in MOTOR_AXES])
            motor_delta = max(motor_delta, float(motors.abs().max()))
            choices += motor_policy("observe", "idle", a, True) != motor_policy(
                "observe", "idle", b, True
            )
        diff = (yes.rates - no.rates).abs()
        report["cases"][case] = dict(
            spiking=yes.spiking.report(),
            peak_axis_delta=round(axis_delta, 7),
            peak_motor_score_delta=round(motor_delta, 7),
            changed_motor_choices=choices,
            last_fly_rate_delta=float(diff[: yes.graph.fly_count].max()),
            last_human_rate_delta=float(diff[yes.graph.fly_count :].max()),
            native_pair=native_pair,
        )
        if case != "quiet" and not (diff.max() > 0 and axis_delta > 0):
            raise RuntimeError(
                "Spike transmission failed to reach the readout for " + case
            )
    report["step_median_ms"], report["step_p95_ms"] = np.percentile(
        timings, [50, 95]
    ).tolist()
    if report["step_p95_ms"] >= 200:
        raise RuntimeError("Exceeded the 200 ms simulation step")
    output.write_text(json.dumps(report, indent=2), encoding="utf8")
    if native:
        case = max(CASES, key=lambda k: report["cases"][k]["peak_axis_delta"])
        a, b = report["cases"][case]["native_pair"]
        results = [sample(v, max_tokens=1) for v in (a, b, a)]
        x, y, z = [np.array(r.pop("first_logits")) for r in results]
        gap = float(np.max(np.abs(x - y)))
        repeat = float(np.max(np.abs(x - z)))
        if not np.isfinite(gap) or gap <= max(repeat, 1e-4):
            raise RuntimeError(f"Native logits gap {gap} within repeat noise {repeat}")
        report["native"] = dict(
            case=case,
            prompt_and_seed_held_fixed=True,
            logits=len(x),
            max_delta=gap,
            identical_state_repeat_delta=repeat,
            order=["feedback", "muted", "repeat feedback"],
            samples=results,
        )
        report["native"]["checkpoint"] = served_checkpoint("Cardinal-M")
        output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(output, flush=True)
    for name, row in report["cases"].items():
        print(
            name,
            row["peak_axis_delta"],
            row["peak_motor_score_delta"],
            row["spiking"]["total_fly"],
            row["spiking"]["total_human"],
        )
    print(
        "p95 ms", report["step_p95_ms"], "native", report.get("native", {}), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main(args.native, args.output)
