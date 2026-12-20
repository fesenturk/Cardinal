"""Capture the real resident's eye scan, neural reconstructions and free focus on the running controller."""

from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from local_server import ROOT, LAB

sys.path.insert(0, str(ROOT))
from cardinal_visual_imagination import weights

BASE = "http://127.0.0.1:8084"


def picture(subject="", recall=False):
    payload = json.dumps(
        dict(subject=subject, recall_view=recall, mode="calibrated")
    ).encode()
    key = (LAB / "bridge.key").read_text().strip()
    request = Request(
        BASE + "/brain/imagine",
        payload,
        {"Content-Type": "application/json", "X-Cardinal-Bridge": key},
    )
    with urlopen(request, timeout=12) as r:
        return json.load(r)["subject"]


def brain():
    with urlopen(BASE + "/brain/activity?signal=spikes", timeout=12) as r:
        size = struct.unpack("<I", r.read(4))[0]
        return json.loads(r.read(size))


def raster(path):
    with urlopen(BASE + "/brain/" + path, timeout=12) as r:
        data = r.read()
    if not data:
        raise RuntimeError("No live " + path + " available")
    if path == "retina" or path == "imagery?detail=1":
        tick, w, h = struct.unpack("<QBB", data[:10])
        data = data[10:]
    else:
        tick = struct.unpack("<Q", data[:8])[0]
        w = h = 32
        data = data[8:]
    return tick, Image.frombytes("RGB", (w, h), data)


def capture_subject(subject, browser=False):
    now = datetime.now(timezone.utc)
    folder = ROOT / "output/cardinal-live-brain" / now.strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True)
    before = brain()
    label = picture(subject)
    try:
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            meta = brain()
            visual = meta.get("visual_imagination", {})
            if (
                visual.get("concept") == label
                and visual.get("origin") == "controller suggestion"
                and visual["frames"] >= 14
            ):
                break
            time.sleep(0.25)
        else:
            raise TimeoutError("The resident did not settle on " + label)
        tick, pixels = raster("imagery?detail=1")
        pixels.save(folder / "neural-image-native.png")
        pixels.resize((384, 384), Image.Resampling.NEAREST).save(
            folder / "neural-image-enlarged.png"
        )
        if browser:
            subprocess.run(
                [
                    "node",
                    str(ROOT / "tmp/check_brain_view.mjs"),
                    "--capture-live",
                    "--capture-dir",
                    str(folder),
                ],
                cwd=ROOT,
                timeout=60,
                check=True,
                stdout=subprocess.DEVNULL,
            )
    finally:
        picture()
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        after = brain().get("visual_imagination", {})
        if after and after.get("origin") != "controller suggestion":
            break
        time.sleep(0.25)
    else:
        raise TimeoutError("Autonomous focus did not resume")
    receipt = dict(
        utc=now.isoformat(),
        input=subject,
        before=before.get("visual_imagination"),
        measured=visual,
        image_tick=tick,
        size=pixels.size,
        pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
        after=after,
        fly_neurons=meta["fly_cells"],
        human_parcels=meta["human_regions"],
        last_plan_before=before.get("chosen_activity"),
        last_plan_after=meta.get("chosen_activity"),
    )
    (folder / "subject-capture.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf8"
    )
    print(
        folder,
        label,
        visual.get("decoded_subject"),
        pixels.size,
        "resumed",
        after.get("concept"),
        flush=True,
    )


def capture():
    now = datetime.now(timezone.utc)
    folder = ROOT / "output/cardinal-live-brain" / now.strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True)
    data = weights()
    drawn = {}
    names = [
        "sky",
        "walking",
        "jogging",
        "fishing",
        "sleeping",
        "bread",
        "adult attraction",
    ]
    results = []
    try:
        for request in [*names, "remembered view"]:
            label = picture(
                "" if request == "remembered view" else request,
                request == "remembered view",
            )
            deadline = time.monotonic() + 18
            while time.monotonic() < deadline:
                meta = brain()
                v = meta["visual_imagination"]
                if (
                    v.get("concept") == label
                    and v.get("frames", 0) >= 14
                    and v.get("current_scan_tick")
                ):
                    break
                time.sleep(0.23)
            else:
                raise TimeoutError("No settled reconstruction for " + str(label))
            tick, image = raster("imagery")
            eye_tick, eye = raster("retina")
            drawn[label] = image
            filename = label.replace(" ", "-") + ".png"
            image.resize((192, 192), Image.Resampling.NEAREST).save(folder / filename)
            results.append(
                dict(
                    subject=label,
                    filename=filename,
                    model_tick=tick,
                    eye_tick=eye_tick,
                    visual=v,
                    desires=meta["activity_desires"],
                    fly_firing=meta["spiking"]["fly_firing"],
                    human_firing=meta["spiking"]["human_firing"],
                    sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                )
            )
            if request == "remembered view":
                eye.resize((192, 128), Image.Resampling.NEAREST).save(
                    folder / "eye-scan.png"
                )
    finally:
        picture()
    for _ in range(20):
        live = brain()
        if (
            live.get("visual_imagination", {})
            .get("origin", "")
            .startswith(("resident", "predicted", "anticipated", "sky"))
        ):
            break
        time.sleep(0.3)
    prototypes = {
        name: (
            data["cues"][data["index"][name]] @ data["readout"]["paint"]
            + data["readout"]["canvas_mean"]
        )
        .clamp(0, 1)
        .numpy()
        for name in names
    }
    for row in results[:-1]:
        vec = np.array(drawn[row["subject"]]).astype(float).reshape(-1) / 255
        row["nearest_of_seven"] = min(
            names, key=lambda n: float(np.mean((vec - prototypes[n]) ** 2))
        )
    report = dict(
        utc=now.isoformat(),
        controller=BASE,
        results=results,
        after_resume=live["visual_imagination"],
        independent_free_choice=live["activity_desires"],
        nearest_correct=sum(
            r.get("nearest_of_seven") == r["subject"] for r in results[:-1]
        ),
    )
    (folder / "imagery-capture.json").write_text(json.dumps(report, indent=2))
    canvas = Image.new("RGB", (1024, 604), (21, 27, 35))
    pen = ImageDraw.Draw(canvas)
    fontdir = Path("C:/Windows/Fonts")
    font = lambda sz: ImageFont.truetype(str(fontdir / "segoeui.ttf"), sz)
    pen.text(
        (24, 13), "Cardinal’s live visual imagination", font=font(29), fill="#eff2f4"
    )
    pen.text(
        (25, 57),
        "32 × 32 reconstructions from simulated fly and human visual activity",
        font=font(17),
        fill="#b8c4cb",
    )
    for i, row in enumerate(results):
        x = 26 + (i % 4) * 250
        y = 99 + (i // 4) * 244
        canvas.paste(
            drawn[row["subject"]].resize((180, 180), Image.Resampling.NEAREST), (x, y)
        )
        pen.text(
            (x, y + 184), row["subject"].capitalize(), font=font(17), fill="#edf0ee"
        )
        pen.text(
            (x, y + 208),
            "Server tick " + str(row["model_tick"]),
            font=font(13),
            fill="#a8b8c0",
        )
    canvas.save(folder / "live-imagery-gallery.png")
    print(
        folder,
        report["nearest_correct"],
        "of",
        len(names),
        "free focus",
        live["visual_imagination"].get("concept"),
        flush=True,
    )
    print([(r["subject"], r.get("nearest_of_seven")) for r in results], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subject",
        help="Capture one natural-language suggestion and release the intervention.",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Also capture the actual controller for that subject.",
    )
    arguments = parser.parse_args()
    if arguments.subject:
        capture_subject(arguments.subject, arguments.browser)
    else:
        capture()
