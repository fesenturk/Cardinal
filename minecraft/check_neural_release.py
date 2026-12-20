"""Run the production recurrent update, independently replay synapses, and time both devices on JET."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import Connectome
from cardinal_denoising import FOLDER, language_signal
from cardinal_internal_imagination import InternalImagination
from cardinal_neural_imagination import NeuralImagination
from cardinal_visual_readout import raster


def timing(fn, n=32):
    for _ in range(5):
        fn()
    values = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        values.append((time.perf_counter() - t) * 1000)
    return dict(
        median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95))
    )


@torch.inference_mode()
def check_cadence():
    from cardinal_regulation import motor_policy

    torch.set_num_threads(1)
    cue = language_signal("Sunlight through a stand of trees")

    def trial(fast, injured):
        torch.manual_seed(816)
        circuit = Connectome()
        circuit.graph.accelerate()
        visual = NeuralImagination(circuit.graph, circuit.visual.population)
        circuit.open_imagination = visual
        visual.generator.manual_seed(816)
        visual.begin("trees", "cadence comparison", "isolated", "cue")
        visual.cue = visual.model.association(cue[None])[0]
        if not fast:
            visual.pending_updates = lambda: 0
        rows = []
        previous = None
        try:
            for i in range(12):
                if injured and i == 2:
                    circuit.injury_event(0.72)
                pain = 0.72 * 0.75 ** (i - 2) if injured and i >= 2 else 0.0
                circuit.body_inputs = {"injury": {"fast": pain, "soreness": pain * 0.3}}
                visual.tick = (i + 1) * 4
                body = circuit.step(0.2, sensory=(0.55, 0.10, 0.16))
                previous = motor_policy(
                    "explore", "autonomous", body["regulation"], True, previous
                )
                rows.append(
                    dict(
                        emotions=body["emotions"],
                        motor=previous,
                        nociception=body["regulation"]["nociception"],
                    )
                )
            if visual.info.get("status") != "Ready":
                raise ValueError("Incomplete circuit exposure")
            return rows, int(circuit.spiking.ticks), visual.info["measured_updates"]
        finally:
            visual.close()

    results = []
    for injured in (False, True):
        slow, clock_a, updates_a = trial(False, injured)
        fast, clock_b, updates_b = trial(True, injured)
        if clock_a != clock_b or updates_a != updates_b or updates_a != 9:
            raise AssertionError("Different simulated time or optic updates")
        results.append(
            dict(
                input="injury" if injured else "ordinary movement",
                simulated_seconds=2.4,
                spike_microsteps=clock_b,
                optic_updates=updates_b,
                motor_agreements=sum(
                    a["motor"] == b["motor"] for a, b in zip(slow, fast)
                ),
                decisions=len(fast),
                largest_emotion_difference=max(
                    abs(a["emotions"][k] - b["emotions"][k])
                    for a, b in zip(slow, fast)
                    for k in a["emotions"]
                ),
                peak_nociception_before=max(a["nociception"] for a in slow),
                peak_nociception_after=max(a["nociception"] for a in fast),
            )
        )
    report = dict(
        conditions=results,
        clock="identical 20 Hz snnTorch clock",
        source="paired simulated exposures",
    )
    (ROOT / "artifacts/cardinal-performance/brain-cadence.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report), flush=True)


def run(checkpoint=None):
    torch.set_num_threads(1)
    torch.manual_seed(3801)
    b = Connectome()
    graph = b.graph
    release = torch.rand_like(b.rates)
    old = graph.matrix
    cpu = lambda: torch.mv(old, release)
    stats = dict(cpu=timing(cpu))
    if torch.cuda.is_available():
        on_gpu = old.to("cuda")
        gpu = lambda: torch.mv(on_gpu, release.cuda()).cpu()
        stats["cuda_including_transfers"] = timing(gpu)
        stats["max_abs_current_error"] = float((gpu() - cpu()).abs().max())
        del on_gpu
    drive = torch.zeros_like(b.rates)
    initial = {k: v.clone() for k, v in b.state_dict().items()}
    checkpoint = checkpoint or FOLDER / "denoising-candidate.pt"
    w = NeuralImagination(graph, b.visual.population, checkpoint=checkpoint)
    b.open_imagination = w
    w.generator.manual_seed(69032)
    rng = w.generator.get_state()
    word = language_signal("a monkey sitting among green jungle leaves")
    alternate = language_signal("a red bus at a city intersection")

    def episode(pulse=False, change_eye=False, cue=word, clamp_association=False):
        b.load_state_dict(initial)
        w.generator.set_state(rng)
        w.begin(
            "a monkey sitting among green jungle leaves",
            "release trial",
            "trial",
            "cue",
        )
        w.cue = w.model.association(cue[None])[0].detach()
        start = time.perf_counter()
        original = w.inject

        def inject(target, rates, spikes, seconds):
            original(target, rates, spikes, seconds)
            if clamp_association and w.step == 0:
                rates[w.cortex] = 0.5

        w.inject = inject
        try:
            for i in range(len(w.sigmas) - 1):
                if i == 3:
                    if change_eye:
                        w.eye = torch.rand(48, 8, 8)
                    if pulse:
                        b.apply_impulse(w.ids[:6].flatten(), 0.40)
                w.tick = i
                b.advance(drive, 0.17)
        finally:
            w.inject = original
        return w.signal, (time.perf_counter() - start) * 1000

    first, elapsed = episode()
    stripped = {
        k: v for k, v in first.items() if k not in ("rates", "frames", "spike_trace")
    }
    direct = raster(first, "rates")
    rebuilt = raster(stripped, "synapses")
    same = bool(np.array_equal(direct, rebuilt))
    if not same:
        raise RuntimeError(
            "Independent synaptic replay differs from the published live rates"
        )
    other, _ = episode(change_eye=True)
    if not np.array_equal(direct, raster(other, "rates")):
        raise RuntimeError("Camera bleed in free evolution")
    altered, _ = episode(pulse=True)
    effect = float(np.abs(raster(altered, "rates").astype(float) - direct).mean())
    if effect <= 0.05:
        raise RuntimeError("A perturbation inside the optic population had no effect")
    alternate_direct, _ = episode(cue=alternate)
    difference = float(
        np.abs(raster(alternate_direct, "rates").astype(float) - direct).mean()
    )
    if difference <= 0.05:
        raise RuntimeError("Two distinct cues failed to change the circuit")
    clamped, _ = episode(clamp_association=True)
    control, _ = episode(cue=alternate, clamp_association=True)
    bypass = int(
        np.abs(raster(clamped, "rates").astype(int) - raster(control, "rates")).max()
    )
    if bypass:
        raise RuntimeError("Cue information bypassed the clamped association neurons")
    latencies = [episode()[1] for i in range(7)]
    graph.accelerate()
    device = graph.recurrence_backend
    accelerated = [episode()[1] for i in range(7)]
    w.close()
    graph._cuda_matrix = graph._cuda_source = None
    graph.recurrence_backend = "cpu"
    v1 = InternalImagination(graph, b.visual.population)
    b.open_imagination = v1

    def legacy():
        b.load_state_dict(initial)
        v1.begin("uncued", "release trial", "trial", "autonomous")
        v1.circuit.start("autonomous")
        t = time.perf_counter()
        for i in range(36):
            b.advance(drive, 0.17)
        return (time.perf_counter() - t) * 1000

    legacy()
    old_times = [legacy() for _ in range(5)]
    v1.close()
    out = ROOT / "output/cardinal-neural-release"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(direct).save(out / "measured.png")
    np.savez_compressed(out / "synaptic-recording.npz", **first)
    report = dict(
        backend=stats,
        recorded_channels=int(direct.size),
        exact_replay=same,
        peak_difference_from_isolated_eye=0,
        mean_rgb_change_after_stimulation=effect,
        normal_cue_mean_rgb_change=difference,
        clamped_cortex_cue_max_difference=bypass,
        selected_recurrence_device=device,
        accelerated_episode_median_ms=float(np.median(accelerated)),
        median_episode_ms=float(np.median(latencies)),
        p95_episode_ms=float(np.percentile(latencies, 95)),
        legacy_median_episode_ms=float(np.median(old_times)),
        legacy_p95_episode_ms=float(np.percentile(old_times, 95)),
        source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    (FOLDER / "neural-release.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cadence", action="store_true")
    args = parser.parse_args()
    if args.cadence:
        check_cadence()
    else:
        run(args.checkpoint)
