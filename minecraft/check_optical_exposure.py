"""Verify the desktop eye against Paper's paired vanilla framebuffer and a rates-only replay."""

import hashlib
import argparse
import io
import json
from pathlib import Path
import struct
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from PIL import Image
import torch

from cardinal_retinocortical import decode
from minecraft.eye_client import IO, ROOT


def acquire(count=1):
    torch.set_num_threads(1)
    out = ROOT / "artifacts/cardinal-world/visual-input-evaluation"
    out.mkdir(exist_ok=True, parents=True)
    fields = {}
    checked = {}
    best = None
    deadline = time.monotonic() + 65 + count * 3

    def get(path):
        with urlopen("http://127.0.0.1:8084/" + path, timeout=8) as response:
            return response.read()

    while time.monotonic() < deadline:
        try:
            with (IO / "current.frame").open("rb") as file:
                meta = json.loads(file.read(struct.unpack(">I", file.read(4))[0]))
                w, h = struct.unpack(">II", file.read(8))
                raw = file.read(w * h * 3)
            if len(raw) == w * h * 3:
                fields[(meta["session"], meta["tick"])] = (raw, meta, w, h)
            if len(fields) > 20:
                fields.pop(next(iter(fields)))
            response = get("brain/activity")
            n = struct.unpack("<I", response[:4])[0]
            brain = json.loads(response[4 : 4 + n])
            eye = (brain.get("open_imagination") or {}).get("resident_eye")
            if (
                eye
                and (key := (eye["session"], eye["stamp"])) in fields
                and key not in checked
            ):
                raw, meta, w, h = fields[key]
                suffix = "?" + urlencode(dict(kind="eye", id=key[1], session=key[0]))
                signal = get("brain/visual-exposure.npz" + suffix)
                png = get("brain/visual-exposure.png" + suffix)
                if not signal or not png:
                    continue
                with np.load(io.BytesIO(signal), allow_pickle=False) as record:
                    replay = decode(record)
                    altered = dict(record)
                    altered["firing"] = np.roll(altered["firing"], 1, axis=1)
                    disrupted = decode(altered)
                original = np.frombuffer(raw, dtype=np.uint8).reshape(replay.shape)
                displayed = np.asarray(Image.open(io.BytesIO(png)))
                outcome = dict(
                    tick=key[1],
                    width=w,
                    height=h,
                    source_digest=hashlib.sha256(raw).hexdigest(),
                    recorded_pixel_error=int(
                        np.abs(original.astype(int) - replay).max()
                    ),
                    desktop_pixel_error=int(
                        np.abs(displayed.astype(int) - replay).max()
                    ),
                    shifted_channel_mae=round(
                        float(np.abs(original.astype(float) - disrupted).mean()), 3
                    ),
                    yaw_error=meta["camera_yaw_error"],
                    position_error=meta["camera_position_error"],
                    mirrored_chunks=meta["mirrored_chunks"],
                    tracked_entities=len(meta.get("actors", [])),
                    exposure_ms=eye["acquisition_ms"],
                    optic_cells=eye["measured_cells"],
                    samples=eye["sample_count"],
                    observer=eye.get("interpretation", {}).get("observer"),
                    fixation=eye.get("interpretation", {}).get("fixation"),
                    visual_regional_change=eye["visual_change"],
                    frontal_regional_change=eye["frontal_change"],
                )
                if outcome["recorded_pixel_error"] or outcome["desktop_pixel_error"]:
                    raise RuntimeError(
                        "Independent eye replay comparison failed: " + str(outcome)
                    )
                checked[key] = outcome
                # Keep the sample with the broadest range of visible tones as the illustration.
                # Verification covers every sample, including dark or nearly uniform views.
                contrast = float(original[::8, ::8].std(axis=(0, 1)).mean())
                if best is None or contrast > best[0]:
                    best = (contrast, outcome, png, signal)
                if len(checked) >= count:
                    if max(row["shifted_channel_mae"] for row in checked.values()) < 1:
                        raise RuntimeError(
                            "The frame set did not distinguish shuffled optical channels"
                        )
                    _, selected, png, signal = best
                    report = dict(
                        selected,
                        frames_verified=len(checked),
                        frames=list(checked.values()),
                    )
                    (out / "live-eye.png").write_bytes(png)
                    (out / "live-eye.npz").write_bytes(signal)
                    (out / "live-eye.json").write_text(
                        json.dumps(report, indent=2), encoding="utf8"
                    )
                    print(
                        json.dumps({k: v for k, v in report.items() if k != "frames"})
                    )
                    return
        except (OSError, ValueError, KeyError, struct.error):
            pass
        time.sleep(0.14)
    raise RuntimeError("No matched live camera exposure in the verification window")


def acquire_imagination():
    """Wait for an unprompted choice, replay its rates, and compare the result to the desktop endpoint."""
    torch.set_num_threads(1)
    out = ROOT / "artifacts/cardinal-world/visual-input-evaluation"
    out.mkdir(exist_ok=True, parents=True)

    def fetch(path):
        with urlopen("http://127.0.0.1:8084/brain/" + path, timeout=10) as response:
            return response.read()

    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        response = fetch("activity")
        n = struct.unpack("<I", response[:4])[0]
        brain = json.loads(response[4 : 4 + n])
        dream = brain.get("open_imagination") or {}
        rows = brain.get("activity_proposals") or []
        if (
            not rows
            or dream.get("origin") != "resident's chosen imagery"
            or dream.get("sensory_status") != "Ready"
            or dream["subject"] != rows[-1]["activity"]
            or dream.get("controller_focus")
        ):
            time.sleep(0.7)
            continue
        suffix = "?kind=imagination&id=" + str(dream["id"])
        signal = fetch("visual-exposure.npz" + suffix)
        png = fetch("visual-exposure.png" + suffix)
        if not signal or not png:
            continue
        with np.load(io.BytesIO(signal), allow_pickle=False) as recording:
            observed = decode(recording)
            shuffled = dict(recording)
            shuffled["firing"] = np.roll(shuffled["firing"], 1, axis=1)
            control = decode(shuffled)
        displayed = np.asarray(Image.open(io.BytesIO(png)))
        detail = dream["sensory_readout"]
        result = dict(
            episode=dream["id"],
            origin=dream["origin"],
            thought=dream["subject"],
            motor_choice=rows[-1]["first_step"],
            source=detail["source"],
            width=detail["width"],
            height=detail["height"],
            measured_cells=detail["measured_cells"],
            samples=detail["sample_count"],
            image_channels=int(observed.size),
            formation_seconds=round(dream["sensory_ready_ms"] / 1000, 2),
            matches_input=hashlib.sha256(observed.tobytes()).hexdigest()
            == detail["input_pixel_sha256"],
            desktop_max_channel_error=int(
                np.abs(displayed.astype(int) - observed).max()
            ),
            shifted_channel_mae=round(
                float(np.abs(control.astype(float) - observed).mean()), 3
            ),
        )
        if (
            not result["matches_input"]
            or result["desktop_max_channel_error"]
            or result["shifted_channel_mae"] < 1
        ):
            raise RuntimeError("Independent replay comparison failed: " + str(result))
        (out / "own-thought.png").write_bytes(png)
        (out / "own-thought.npz").write_bytes(signal)
        (out / "own-thought.json").write_text(
            json.dumps(result, indent=2), encoding="utf8"
        )
        print(json.dumps(result))
        return
    raise RuntimeError(
        "No self-chosen activity with a matching completed exposure during the observation period"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagination", action="store_true")
    parser.add_argument(
        "--eye-frames", type=int, default=1, choices=range(1, 25), metavar="1–24"
    )
    args = parser.parse_args()
    if args.imagination:
        acquire_imagination()
    else:
        acquire(args.eye_frames)
