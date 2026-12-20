"""Replay the same private activity question with two recorded neural states."""

import argparse
import json
import sys

from check_live_whole_brain import ROOT, checkpoint_fingerprint, open_probe

sys.path.insert(0, str(ROOT))
from cardinal_activity import activity_messages
from cardinal_regulation import regulating
from cardinal_world import INFERENCE_WORKLOAD, checkpoint_request


def run(candidate, include_feelings):
    recordings = (
        ROOT
        / "artifacts/cardinal-m-affiliative-somatic-v2/private-affiliative-crossovers.json"
    )
    states = json.loads(recordings.read_text())["states"]
    room = dict(
        place="a quiet woodworking room",
        ahead="a workbench by a small open window",
        day=True,
        food=18,
        health=20,
        objects=[dict(kind="unfinished wooden flute")],
    )
    # Deliberately hold the textual description of emotions constant across conditions.
    controls = dict(temperature=0.72, seed=101, use_checkpoint_memory=True)
    results = []
    workload = INFERENCE_WORKLOAD.set("background")
    try:
        for label, regulation in states.items():
            feelings = {
                key: regulation[key]
                for key in (
                    "joy",
                    "happiness",
                    "sadness",
                    "fear",
                    "disgust",
                    "surprise",
                    "warmth",
                    "curiosity",
                )
            }
            observation = (
                {**room, "neuro": {"emotions": feelings}} if include_feelings else room
            )
            messages = activity_messages(observation, "Cardinal", [])
            with regulating({"neuro": {"regulation": regulation}}):
                request = checkpoint_request(
                    messages, 28, False, social=controls, speculative=True
                )
            body = json.loads(request.data)
            body["metadata"]["cardinal_trial_checkpoint"] = candidate
            body["metadata"]["brain_probe"] = True
            request.data = json.dumps(body).encode()
            with open_probe(request, 300) as response:
                output = json.load(response)
            if output.get("cardinal_trial_checkpoint") != candidate:
                raise RuntimeError("Unexpected model in the private activity probe")
            diagnostics = output["resident_brain"]
            results.append(
                dict(
                    state=label,
                    messages=messages,
                    output=output["choices"][0]["message"]["content"],
                    peak_hidden_shift=diagnostics["peak_hidden_shift"],
                    passes=diagnostics["passes"],
                    timings=output.get("timings", {}),
                )
            )
            print(label, results[-1]["output"], flush=True)
    finally:
        INFERENCE_WORKLOAD.reset(workload)
    report = dict(
        checkpoint=checkpoint_fingerprint(ROOT / "artifacts" / candidate),
        seed=controls["seed"],
        temperature=controls["temperature"],
        recordings=str(recordings.relative_to(ROOT)),
        results=results,
        scope=(
            "Same room and seed with both live state interfaces enabled."
            if include_feelings
            else "Same prompt, hardware, sampling seed and checkpoint. Only the 14-channel simulated state changes. No game action."
        ),
    )
    suffix = (
        "-activity-full-state.json"
        if include_feelings
        else "-activity-intervention.json"
    )
    path = ROOT / "artifacts/cardinal-minecraft" / (candidate + suffix)
    path.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument(
        "--include-feelings",
        action="store_true",
        help="Include the live prompt's emotion readings as well.",
    )
    options = parser.parse_args()
    run(options.candidate, options.include_feelings)
