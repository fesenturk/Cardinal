"""Archive a real controller episode and independently reconstruct its final pixels from synaptic input."""

import hashlib
import argparse
import io
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_visual_readout import raster

HOST = "http://127.0.0.1:8084"
OUT = ROOT / "output/cardinal-neural-release"


def fetch(path):
    with urlopen(HOST + path, timeout=15) as res:
        return res.read()


def suggest(subject):
    key = (ROOT / "artifacts/cardinal-minecraft/bridge.key").read_text().strip()
    req = Request(
        HOST + "/brain/imagine",
        data=json.dumps({"subject": subject}).encode(),
        headers={"Content-Type": "application/json", "X-Cardinal-Bridge": key},
    )
    with urlopen(req, timeout=15) as res:
        return json.load(res)


def time_live(phase):
    from statistics import median

    cues = (
        "A small monkey among green leaves",
        "A painted house surrounded by snow",
        "A small boat on water",
    )
    rows = []
    ticket = None

    def state():
        return json.loads(fetch("/state"))["minecraft"]["frame"]["neuro"][
            "open_imagination"
        ]

    try:
        for cue in cues:
            start = time.perf_counter()
            ticket = suggest(cue)["request"]
            while time.perf_counter() - start < 30:
                current = state()
                if current.get("id") == ticket and current.get("status") == "Ready":
                    break
                time.sleep(0.04)
            else:
                raise RuntimeError("No finished neural exposure for the requested job")
            wait = time.perf_counter() - start
            rows.append(
                dict(
                    cue=cue,
                    ready_s=round(wait, 3),
                    updates=current["measured_updates"],
                    free_updates=current["free_updates"],
                    engine=current["engine"],
                )
            )
        report = dict(
            phase=phase,
            measurement="localhost submit to observed Ready, includes game sampling, excludes download and replay",
            median_s=median(r["ready_s"] for r in rows),
            trials=rows,
        )
        output = (
            ROOT / "artifacts/cardinal-performance" / ("imagination-" + phase + ".json")
        )
        output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        if ticket and state().get("id") == ticket:
            suggest("")


def capture():
    import torch

    torch.set_num_threads(
        1
    )  # Match the resident's single-threaded CPU optical readout.
    cue = "A small monkey rests among green leaves in dappled sunlight"
    ticket = suggest(cue)["request"]
    try:
        start = time.monotonic()
        while time.monotonic() - start < 80:
            state = json.loads(fetch("/state"))["minecraft"]["frame"]["neuro"][
                "open_imagination"
            ]
            if state.get("id") == ticket and state.get("status") == "Ready":
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("The requested neural exposure did not finish")
        ready_seconds = time.monotonic() - start
        record = fetch(f"/brain/daydream-signal.npz?id={ticket}")
        png = fetch(f"/brain/daydream.png?id={ticket}&source=rates")
        with np.load(io.BytesIO(record), allow_pickle=False) as f:
            stripped = {
                k: f[k] for k in f.files if k not in ("frames", "rates", "spike_trace")
            }
            computed = raster(stripped, "synapses")
        direct = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
        if not np.array_equal(computed, direct):
            error = np.abs(computed.astype(int) - direct.astype(int))
            raise ValueError(
                f"Synaptic replay differs at {np.count_nonzero(error)}/{error.size} channels; maximum {error.max()}/255"
            )
        from cardinal_optic_recognition import describe, load_observer
        from cardinal_denoising import FOLDER

        # Recompute the verbal observation using the synaptic reconstruction before RGB quantization.
        from cardinal_neural_imagination import replay

        interpretation = describe(
            replay(stripped)[-1], load_observer(FOLDER / "optic-observer.pt")
        )
        observed = state.get("visual_readback")
        if observed and observed["description"] != interpretation["description"]:
            raise ValueError(
                "The resident's picture description does not match the recorded synapses"
            )
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "live-imagination.png").write_bytes(png)
        (OUT / "live-synapses.npz").write_bytes(record)
        view = state.get("next_view")
        if view:
            pair = fetch(
                "/brain/next-view.png?source=pair&observed_tick="
                + str(view["observed_tick"])
            )
            if pair:
                (OUT / "live-forecast-and-observation.png").write_bytes(pair)
        report = dict(
            request=ticket,
            cue=cue,
            origin=state["origin"],
            tick=state["signal_tick"],
            source=state["engine"],
            matched_channels=int(computed.size),
            free_updates=state["free_updates"],
            total_updates=state["total_updates"],
            measured_description=observed,
            description_verified_from_recording=bool(observed),
            elapsed_game_seconds=round(ready_seconds, 2),
            elapsed_including_verification_s=round(time.monotonic() - start, 2),
            next_view=view,
            palette_unique=int(len(np.unique(computed.reshape(-1, 3), axis=0))),
            png_sha256=hashlib.sha256(png).hexdigest(),
            recording_sha256=hashlib.sha256(record).hexdigest(),
        )
        (OUT / "live-capture.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        current = json.loads(fetch("/state"))["minecraft"]["frame"]["neuro"].get(
            "open_imagination", {}
        )
        if current.get("id") == ticket:
            suggest("")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", choices=("before", "after"))
    options = parser.parse_args()
    if options.timing:
        time_live(options.timing)
    else:
        capture()
