"""Exercise open prompts through the production viewer and try to reproduce a live image from its signal."""

from datetime import datetime, timezone
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
import torch

from capture_visual_imagination import BASE, brain
from local_server import ROOT, LAB

sys.path.insert(0, str(ROOT))
from cardinal_visual_worker import VisualWorker


def submit(text):
    req = Request(
        BASE + "/brain/imagine",
        json.dumps({"subject": text}).encode(),
        {
            "Content-Type": "application/json",
            "X-Cardinal-Bridge": (LAB / "bridge.key").read_text().strip(),
        },
    )
    with urlopen(req, timeout=15) as r:
        return json.load(r)


def payload(path, job):
    with urlopen(BASE + "/brain/" + path + "?id=" + str(job), timeout=15) as r:
        return r.status, r.read()


def run(subjects, desktop_first=False):
    folder = (
        ROOT
        / "output/cardinal-live-brain"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    folder.mkdir(parents=True)
    results = []
    previous = None

    def write():
        (folder / "open-imagery.json").write_text(
            json.dumps(results, indent=2), encoding="utf8"
        )

    print(folder, flush=True)
    try:
        previous = submit("a little green kettle hanging in an empty doorway")[
            "request"
        ]
        for i, subject in enumerate(subjects):
            started = time.monotonic()
            if i == 0 and desktop_first:
                subprocess.run(
                    [
                        "node",
                        str(ROOT / "tmp/check_brain_view.mjs"),
                        "--desktop",
                        "--submit-text",
                        subject,
                        "--capture-dir",
                        str(folder / "desktop-submit"),
                    ],
                    cwd=ROOT,
                    check=True,
                    timeout=80,
                    stdout=subprocess.DEVNULL,
                )
                latest = brain()["open_imagination"]
                assert latest["subject"] == subject[:200] and latest["id"] > previous
                job = latest["id"]
            else:
                request = submit(subject)
                job = request["request"]
            assert payload("daydream.png", previous) == (204, b""), (
                "A superseded image was served"
            )
            assert payload("daydream-signal.npz", previous) == (204, b""), (
                "A superseded signal was served"
            )
            until = time.monotonic() + 300
            phases = []
            while time.monotonic() < until:
                state = brain()["open_imagination"]
                if state.get("id") != job:
                    raise ValueError(
                        "The live operator changed the active imagination request"
                    )
                phase = state["status"]
                if not phases or phases[-1] != phase:
                    phases.append(phase)
                    print(job, phase, flush=True)
                if phase == "Unavailable":
                    raise ValueError(state.get("error"))
                if phase == "Ready":
                    break
                time.sleep(0.65)
            else:
                raise TimeoutError(str(state))
            status, png = payload("daydream.png", job)
            assert (
                status == 200
                and hashlib.sha256(png).hexdigest() == state["image_sha256"]
            )
            stem = f"{i + 1:02d}"
            (folder / (stem + "-image.png")).write_bytes(png)
            status, packet = payload("daydream-signal.npz", job)
            assert status == 200
            (folder / (stem + "-signal.npz")).write_bytes(packet)
            with np.load(io.BytesIO(packet)) as signal:
                assert (
                    hashlib.sha256(signal["response"].tobytes()).hexdigest()
                    == state["signal_sha256"]
                )
                assert (
                    hashlib.sha256(signal["spatial_field"].tobytes()).hexdigest()
                    == state["field_sha256"]
                )
            status, field = payload("daydream-field.png", job)
            assert status == 200
            (folder / (stem + "-neural-field.png")).write_bytes(field)
            results.append(
                dict(
                    request=subject,
                    elapsed_s=round(time.monotonic() - started, 2),
                    phases=phases,
                    via="desktop text box"
                    if i == 0 and desktop_first
                    else "local controller API",
                    superseded_image_and_signal_empty=True,
                    measured=state,
                )
            )
            write()
            previous = job
        subprocess.run(
            [
                "node",
                str(ROOT / "tmp/check_brain_view.mjs"),
                "--capture-live",
                "--capture-dir",
                str(folder),
            ],
            cwd=ROOT,
            check=True,
            timeout=65,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "node",
                str(ROOT / "tmp/check_brain_view.mjs"),
                "--desktop",
                "--imagery-only",
                "--capture-dir",
                str(folder / "desktop"),
            ],
            cwd=ROOT,
            check=True,
            timeout=70,
            stdout=subprocess.DEVNULL,
        )
    finally:
        submit("")
    # The worker receives only measured numbers and the measured seed for both arms.
    worker = VisualWorker()
    try:
        with np.load(folder / "01-signal.npz") as saved:
            response = torch.from_numpy(saved["response"].copy())
            seed = int(saved["seed"])
            field = torch.from_numpy(saved["spatial_field"].copy())
        replay = worker.render(response, seed, field)
        original = np.array(Image.open(folder / "01-image.png"), dtype=np.float32)
        repeated = np.array(Image.open(io.BytesIO(replay)), dtype=np.float32)
        rng = torch.Generator().manual_seed(814)
        shuffled = worker.render(
            response[:, torch.randperm(response.shape[1], generator=rng)], seed, field
        )
        (folder / "control-shuffled.png").write_bytes(shuffled)
        scrambled = np.array(Image.open(io.BytesIO(shuffled)), dtype=np.float32)
        delta = lambda x: float(np.abs(original - x).mean())
        swapped = worker.render(response, seed, field.flip((-1,)))
        (folder / "control-mirrored-field.png").write_bytes(swapped)
        changed_field = np.asarray(Image.open(io.BytesIO(swapped)), dtype=np.float32)
        try:
            worker.render(torch.zeros_like(response), seed, field)
        except ValueError:
            zero_withheld = True
        else:
            zero_withheld = False
        control = dict(
            replay_mean_pixel_difference=delta(repeated),
            shuffled_mean_pixel_difference=delta(scrambled),
            mirrored_field_difference=delta(changed_field),
            zero_signal_withheld=zero_withheld,
            same_seed=seed,
        )
        results.append({"control": control})
        write()
        assert (
            control["replay_mean_pixel_difference"] < 1.0
            and control["shuffled_mean_pixel_difference"] > 5
            and delta(changed_field) > 1
            and zero_withheld
        ), control
    finally:
        worker.close()
    print(folder, control, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("subjects", nargs="+")
    p.add_argument("--desktop-first", action="store_true")
    args = p.parse_args()
    run(args.subjects, args.desktop_first)
