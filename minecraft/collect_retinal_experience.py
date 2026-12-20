"""Record successive optical measurements from the running resident, without moving the player."""

import argparse
import io
import json
from pathlib import Path
import struct
import time
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "artifacts/cardinal-world/visual-circuit/training"


def collect(seconds, destination):
    ticks, images, sessions, views = [], [], [], []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        base = "http://127.0.0.1:8084"
        with urlopen(base + "/brain/retina", timeout=8) as stream:
            packet = stream.read()
        if len(packet) == 10 + 24 * 16 * 3:
            tick, w, h = struct.unpack("<QBB", packet[:10])
            if (w, h) == (24, 16) and (not ticks or tick != ticks[-1]):
                with urlopen(base + "/state", timeout=8) as stream:
                    game = json.load(stream)["minecraft"]
                if game["connected"] and abs(game["frame"]["tick"] - tick) <= 40:
                    body = game["frame"]
                    images.append(
                        np.frombuffer(packet[10:], dtype=np.uint8).reshape(h, w, 3)
                    )
                    ticks.append(tick)
                    sessions.append(game["session"])
                    views.append(
                        " ".join(
                            str(body.get(k, ""))
                            for k in ("place", "ahead", "underfoot")
                        )
                    )
        time.sleep(0.42)
    if len(ticks) < 4:
        raise RuntimeError(
            "Fewer than four distinct resident-eye timestamps were available."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = io.BytesIO()
    np.savez_compressed(
        payload, rgb=np.stack(images), ticks=ticks, sessions=sessions, views=views
    )
    destination.write_bytes(payload.getvalue())
    print(
        f"{len(ticks)} timestamps, {len({im.tobytes() for im in images})} distinct eye views · {destination}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--out", type=Path, default=TRAINING / "resident-eyes.npz")
    args = parser.parse_args()
    collect(args.seconds, args.out)
