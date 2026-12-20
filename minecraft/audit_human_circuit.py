"""Matched interventions in the live circuit implementation; no Minecraft world mutations."""

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import Connectome
from cardinal_human_circuit import CHANNELS
from cardinal_regulation import AXES, executive_motion, executive_plan, validate


def upstream_synapse_probe(brain, base):
    """Pulse only superficial cells. Measure whether the empirical recurrent edges carry it to decisions."""
    circuit = brain.h01
    data = circuit.data
    driven = data["incoming"].bool() & (data["sector"] == CHANNELS.index("curiosity"))
    if (data["readout"][:, driven] > 0).any():
        raise AssertionError("Input cells overlap the measured output populations")
    zero_drive = torch.zeros_like(brain.rates)
    runs = {}
    try:
        for wiring, matrix in (
            ("intact", data["matrix"]),
            ("silent", data["matrix"] * 0),
        ):
            circuit.data = {**data, "matrix": matrix}
            for pulse in (False, True):
                brain.restore(base)
                if pulse:
                    circuit.rates[driven] = 0.9
                responses = []
                for _ in range(6):
                    brain.advance(zero_drive, 0.12)
                    brain.update_regulation(0.12)
                    neuro = brain.readout()
                    decision = executive_motion(
                        neuro, "observe", "Cardinal-M", True, None
                    )
                    responses.append(
                        dict(
                            deep=circuit.output.tolist(),
                            scores=decision["scores"],
                            axes=validate(neuro["regulation"]),
                            choice=decision["choice"],
                        )
                    )
                runs[wiring, pulse] = responses
    finally:
        circuit.data = data
        brain.restore(base)
    effect = {}
    for field in ("deep", "axes", "scores"):

        def series(wiring, pulse):
            amplitudes = [step[field] for step in runs[wiring, pulse]]
            if isinstance(amplitudes[0], dict):
                amplitudes = [list(item.values()) for item in amplitudes]
            return torch.tensor(amplitudes)

        active = series("intact", True) - series("intact", False)
        cut = series("silent", True) - series("silent", False)
        effect[field] = dict(
            intact_peak=float(active.abs().max()),
            silenced_peak=float(cut.abs().max()),
            synapse_dependent_peak=float((active - cut).abs().max()),
        )
    if min(effect[k]["synapse_dependent_peak"] for k in effect) <= 0:
        raise AssertionError(
            "Superficial input failed to propagate through H01 to a readout"
        )
    return dict(
        stimulated_superficial_cells=int(driven.sum()),
        integration_seconds=0.72,
        sham_subtracted=True,
        deep_input_overlap=0,
        response=effect,
        final_choices={w: runs[w, True][-1]["choice"] for w in ("intact", "silent")},
    )


def run(probe=False):
    torch.set_num_threads(2)
    brain = Connectome()
    base = brain.save_dynamic()
    cases = {}
    for stimulated in (None, "warmth", "curiosity", "fast_injury", "aversion"):
        brain.restore(base)
        if stimulated:
            # Simulate a localized pulse in the measured cells, before propagation.
            members = brain.h01.data["readout"][CHANNELS.index(stimulated)] > 0
            brain.h01.rates[members] = 0.9
        brain.advance(torch.zeros_like(brain.rates), 0.12)
        brain.update_regulation(0.12)
        view = brain.readout()
        result = executive_motion(view, "observe", "Cardinal-M", True, None)
        plan = executive_plan(
            view,
            "Decide how to spend the afternoon",
            ["observe", "approach", "explore", "retreat"],
            "observe",
        )
        cases[stimulated or "sham"] = dict(
            choice=result["choice"],
            motor_scores=result["scores"],
            planned_step=plan["choice"],
            decoder_axes=dict(zip(AXES, validate(view["regulation"]))),
            cortical_salience=view["regulation"]["cortical_salience"],
            response=brain.h01.output.tolist(),
            fly_rate=float(brain.fly_rates.mean()),
            frontal_rate=float(brain.rates[brain.h01.frontal].mean()),
        )
    saved = brain.save_dynamic()
    copy = Connectome()
    copy.restore(saved)
    roundtrip = all(
        torch.equal(value, copy.h01.state_dict()[name])
        for name, value in brain.h01.state_dict().items()
    )
    counts = brain.h01.report()
    result = dict(
        anatomy={
            k: v
            for k, v in counts.items()
            if k not in ("total_spikes", "firing", "outputs")
        },
        fly_neurons=brain.graph.fly_count,
        atlas_regions=len(brain.graph.labels),
        same_proposal="observe",
        stimulated_rate=0.9,
        cases=cases,
        checkpoint_roundtrip=roundtrip,
    )
    result["motor_choices_changed"] = len({c["choice"] for c in cases.values()}) > 1
    result["upstream_synapse_probe"] = upstream_synapse_probe(brain, base)
    if (
        not roundtrip
        or not result["motor_choices_changed"]
        or cases["sham"]["frontal_rate"] == cases["warmth"]["frontal_rate"]
    ):
        raise AssertionError(result)
    if probe:
        from urllib.request import Request, urlopen

        measurements = {}
        for case in ("sham", "warmth", "fast_injury"):
            body = dict(
                model="Cardinal-M",
                messages=[
                    dict(role="system", content="Cardinal is speaking."),
                    dict(role="user", content="What would you like to do next?"),
                ],
                max_tokens=3,
                temperature=0,
                seed=713,
                metadata=dict(
                    cardinal_mode="checkpoint",
                    resident_brain={
                        **cases[case]["decoder_axes"],
                        "cortical_salience": cases[case]["cortical_salience"],
                    },
                    brain_probe=True,
                ),
            )
            req = Request(
                "http://127.0.0.1:8083/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=30) as response:
                packet = json.load(response)
            diagnostic = packet["resident_brain"]
            measurements[case] = dict(
                first_logits=diagnostic["first_logits"],
                hidden_shift=diagnostic["peak_hidden_shift"],
                generated_prefix=packet["choices"][0]["message"]["content"],
            )
        baseline = torch.tensor(measurements["sham"]["first_logits"])
        for record in measurements.values():
            record["rms_logit_change"] = float(
                (torch.tensor(record["first_logits"]) - baseline).square().mean().sqrt()
            )
        if any(
            measurements[c]["rms_logit_change"] <= 0 for c in ("warmth", "fast_injury")
        ):
            raise AssertionError(
                "Native model did not respond to the cortical intervention"
            )
        result["native_checkpoint_probe"] = measurements
    path = ROOT / "artifacts/cardinal-world/connectomes/h01-decision-audit.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(
        json.dumps(
            dict(
                counts=result["anatomy"],
                choices={k: v["choice"] for k, v in cases.items()},
                checkpoint=roundtrip,
            )
        )
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    run(parser.parse_args().native)
