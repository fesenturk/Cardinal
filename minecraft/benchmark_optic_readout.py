"""Replay saved visual-neuron recordings through both CPU decoders."""

import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cardinal_retinocortical import decode, inverse_field, native_edges, readout_gain


ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "artifacts/cardinal-world/visual-input-evaluation"


@torch.inference_mode()
def untiled_decode(packet):
    height, width = map(int, packet["shape"])
    gain = readout_gain(
        torch.as_tensor(packet["visual_before"]),
        torch.as_tensor(packet["frontal_before"]),
    )
    measured = torch.as_tensor(packet["firing"].astype(np.int32)).float() / 65535
    observed = (measured - torch.as_tensor(packet["rest"]).float()) / gain
    matrix = native_edges(packet)
    estimate = observed.clone()
    for _ in range(7):
        estimate = (
            observed
            - 0.09 * estimate.roll(1, 1)
            - 0.06 * torch.sparse.mm(matrix, estimate.T).T
        ) / 0.85
    return inverse_field(estimate.flatten(), height, width)


def benchmark(recording, screenshot):
    with np.load(RECORDINGS / recording) as source:
        packet = dict(source)
    with Image.open(RECORDINGS / screenshot) as image:
        archived = np.array(image.convert("RGB"))
    baseline = untiled_decode(packet)
    np.testing.assert_array_equal(baseline, archived)
    np.testing.assert_array_equal(decode(packet), baseline)
    times = {"untiled": [], "tiled": []}
    implementations = (("untiled", untiled_decode), ("tiled", decode))
    for trial in range(9):
        for name, decoder in (
            implementations if trial % 2 == 0 else reversed(implementations)
        ):
            start = time.perf_counter()
            decoded = decoder(packet)
            times[name].append(round((time.perf_counter() - start) * 1000, 3))
            np.testing.assert_array_equal(decoded, archived)
    return {
        "recording": recording,
        "height": archived.shape[0],
        "width": archived.shape[1],
        "identical_channels": archived.size,
        "rgb_sha256": hashlib.sha256(archived).hexdigest(),
        "median_ms": {
            name: statistics.median(samples) for name, samples in times.items()
        },
        "samples_ms": times,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "measurement": "Nine paired, alternating isolated decoder timings after warmup",
        "cases": [
            benchmark("live-eye.npz", "live-eye.png"),
            benchmark("own-thought.npz", "own-thought.png"),
            benchmark("sailboat-neural-recording.npz", "sailboat-reconstructed.png"),
        ],
    }
    destination = ROOT / "artifacts/cardinal-performance/optic-readout.json"
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for case in results["cases"]:
        print(case["recording"], case["median_ms"], "ms")
