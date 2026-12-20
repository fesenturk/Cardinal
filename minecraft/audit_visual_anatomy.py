"""Offline comparison of the frozen visual circuit, its atlas recurrence, and a class-average baseline."""

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import Connectome
from cardinal_internal_imagination import InternalImagination
from cardinal_visual_circuit import SYNAPSES, STEPS, cue_activity, pixels
from probe_visual_content import PhotoClassifier
from train_visual_circuit import photos


class RateObservation:
    """Run the production update without saving replay packets for hypothetical connectivity."""

    direct_activity = True

    def __init__(self, circuit):
        self.circuit = circuit
        self.inject = circuit.inject

    def measure_currents(self, *args):
        pass

    def observe(self, rates, spikes, gain):
        if self.circuit.mode != "perception":
            self.circuit.observed()


def copied_state(brain):
    return {key: value.clone() for key, value in brain.state_dict().items()}


def outcomes(model, images, labels):
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    predictions = model(x).argsort(1, descending=True)
    wanted = torch.as_tensor(labels)[:, None]
    rank = (predictions == wanted).long().argmax(1) + 1
    return dict(
        cases=len(images),
        top1=int((rank == 1).sum()),
        top5=int((rank <= 5).sum()),
        mean_rank=round(float(rank.float().mean()), 3),
        ranks=rank.tolist(),
        predictions=predictions[:, 0].tolist(),
    )


def topology_controls(graph):
    normal = graph.matrix
    blank = torch.sparse_csr_tensor(
        torch.zeros_like(graph.crow),
        graph.columns[:0],
        graph.weights[:0],
        size=normal.shape,
    )
    # Relabel the presynaptic sources within fly and human populations. Each row keeps its signed weights.
    rng = torch.Generator().manual_seed(36183)
    perm = torch.cat(
        (
            torch.randperm(graph.fly_count, generator=rng),
            graph.fly_count
            + torch.randperm(graph.size - graph.fly_count, generator=rng),
        )
    )
    new_sources = perm[graph.columns.long()].to(graph.columns.dtype)
    shuffled = torch.sparse_csr_tensor(
        graph.crow,
        new_sources,
        graph.weights,
        size=normal.shape,
        check_invariants=False,
    )
    return dict(intact=normal, disconnected=blank, shuffled_sources=shuffled)


@torch.inference_mode()
def run(destination):
    torch.set_num_threads(1)
    folder = SYNAPSES.parent / "training"
    classifier = PhotoClassifier().eval()
    classifier.load_state_dict(
        torch.load(
            folder / "evaluation-only-classifier-8.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    names, train, groups, _, _ = photos(folder / "cifar-100-binary.tar.gz")
    means = [
        pixels(train[groups == i].mean(0).permute(1, 2, 0).numpy())
        for i in range(len(names))
    ]
    with np.load(folder / "resident-eyes.npz", allow_pickle=False) as eyes:
        retina = eyes["rgb"].copy()
    cut = len(retina) * 4 // 5
    seen = {x.tobytes() for x in retina[:cut]}
    duplicates = sum(im.tobytes() in seen for im in retina[cut:])
    windows = [list(range(cut, cut + 10)), list(range(len(retina) - 10, len(retina)))]
    brain = Connectome()
    brain.graph = copy.copy(brain.graph)
    instrument = InternalImagination(brain.graph, brain.visual.population)
    circuit = instrument.circuit
    observer = RateObservation(circuit)
    brain.open_imagination = observer
    drive = torch.zeros_like(brain.rates)
    initial = copied_state(brain)
    topologies = topology_controls(brain.graph)
    assert names == circuit.data["names"][: len(names)]
    text_inputs = [cue_activity(name, circuit.data)[0] for name in names]
    selected = [int(c.argmax()) for c in text_inputs]
    subject_ids = list(range(len(names)))
    if selected != subject_ids:
        raise ValueError("The word adapter did not recover the catalogue labels")
    all_images = {}
    all_scores = {}
    free = {}

    def step():
        brain.advance(drive, 0.17)

    def prepare(scan_ids):
        brain.load_state_dict(initial)
        circuit.release()
        circuit.eye_stamp = circuit.eye = circuit.previous_code = None
        circuit.transition.zero_()
        circuit.pairs = 0
        for i, ordinal in enumerate(scan_ids):
            circuit.receive("lab", dict(tick=i * 20, rgb=retina[ordinal].tobytes()))
            for _ in range(3):
                step()
        return copied_state(brain)

    def episode(state, cue):
        brain.load_state_dict(state)
        circuit.start("autonomous" if cue is None else "cue", cue)
        for _ in range(STEPS):
            step()
        return pixels(circuit.sample(brain.rates))

    try:
        # Check that omitting the recorder leaves the measured image exactly as in the normal path.
        start = prepare(windows[0])
        normal = episode(start, text_inputs[0])
        brain.open_imagination = instrument
        brain.load_state_dict(start)
        instrument.begin(names[0], "offline audit", "lab", "cue")
        circuit.start("cue", text_inputs[0])
        for i in range(STEPS):
            instrument.tick = i
            step()
        assert np.array_equal(normal, pixels(instrument.signal["frames"][-1]))
        instrument.clear()
        brain.open_imagination = observer
        for name, matrix in topologies.items():
            brain.graph.matrix = matrix
            rows, uncued = [], []
            for w, scan_ids in enumerate(windows):
                state = prepare(scan_ids)
                rows.extend(episode(state, cue) for cue in text_inputs)
                uncued.append(episode(state, None))
                print(
                    f"{name}, retinal window {w + 1}, {len(text_inputs)} named cues and one uncued episode",
                    flush=True,
                )
            all_images[name] = np.stack(rows)
            all_scores[name] = outcomes(classifier, rows, subject_ids * len(windows))
            free[name] = np.stack(uncued)
    finally:
        brain.graph.matrix = topologies["intact"]
        instrument.close()
    all_scores["class_average_only"] = outcomes(classifier, means, subject_ids)
    controls = {}
    ref = all_images["intact"].astype(np.float32)
    for cond in ("disconnected", "shuffled_sources"):
        delta = np.abs(ref - all_images[cond]).mean((1, 2, 3))
        a = np.asarray(all_scores["intact"]["predictions"])
        b = np.asarray(all_scores[cond]["predictions"])
        controls[cond] = dict(
            mean_absolute_colour_change=float(delta.mean()),
            median_absolute_colour_change=float(np.median(delta)),
            identical_top1_predictions=int((a == b).sum()),
            cases=len(delta),
            uncued_mean_absolute_colour_change=float(
                np.abs(free["intact"].astype(float) - free[cond]).mean()
            ),
        )
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        conditions=list(all_scores),
        units="8-bit colour 0-255",
        no_training_or_live_service_access=True,
        exact_production_equivalence_checked=True,
        heldout_eye_windows=windows,
        holdout_eye_frame_count=len(retina) - cut,
        holdout_frames_also_in_training=int(duplicates),
        cue_names=names,
        cue_schedule="All 100 exact catalogue names. Eight cue updates then 28 free updates.",
        test_protocol="All conditions start at the same saved blank state, receive the same ten eye frames, then the same cues. Changes to connectivity are active during warmup and rollout.",
        shuffled_control="One fixed source permutation within each species. Incoming row weights and counts are unchanged.",
        control_differences=controls,
        scores=all_scores,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(
        json.dumps(
            {
                name: {
                    k: v for k, v in score.items() if k not in ("ranks", "predictions")
                }
                for name, score in all_scores.items()
            }
        )
    )
    print(json.dumps(controls))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    run(p.parse_args().destination)
