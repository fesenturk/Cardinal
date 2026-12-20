"""Check the Java status protocol, the live controller and an isolated physics trial."""

import io
import argparse
import json
import math
from pathlib import Path
import re
import socket
import struct
import time
import urllib.request
from datetime import datetime, timezone


LAB = Path(__file__).resolve().parents[1] / "artifacts/cardinal-minecraft"


def varint(value):
    value &= 0xFFFFFFFF
    packed = bytearray()
    while value > 127:
        packed.append(128 | (value & 127))
        value >>= 7
    packed.append(value)
    return bytes(packed)


def read_int(stream):
    result = 0
    for shift in range(0, 35, 7):
        chunk = stream.read(1)
        if not chunk:
            raise EOFError("Truncated Minecraft status packet")
        result |= (chunk[0] & 127) << shift
        if chunk[0] < 128:
            return result
    raise ValueError("Invalid status length")


def status():
    host = b"127.0.0.1"
    with (
        socket.create_connection((host.decode(), 25565), timeout=5) as sock,
        sock.makefile("rb") as stream,
    ):
        handshake = (
            b"\x00"
            + varint(-1)
            + varint(len(host))
            + host
            + struct.pack(">H", 25565)
            + b"\x01"
        )
        sock.sendall(varint(len(handshake)) + handshake + b"\x01\x00")
        length = read_int(stream)
        if length > 1048576:
            raise ValueError("Oversized status packet")
        packet = io.BytesIO(stream.read(length))
        if read_int(packet) != 0:
            raise ValueError("Expected a server list status response")
        return json.loads(packet.read(read_int(packet)))


def read(path):
    with urllib.request.urlopen("http://127.0.0.1:8084/" + path, timeout=8) as resp:
        return json.load(resp)


def public_frame(frame):
    return {
        **frame,
        "avatars": [
            {k: v for k, v in a.items() if k != "id"} for a in frame.get("avatars", [])
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motion-seconds", type=int, default=0, choices=range(0, 61), metavar="0..60"
    )
    duration = parser.parse_args().motion_seconds
    mc = status()
    live = read("state")["minecraft"]
    health = read("health")
    log = (LAB / "server/logs/latest.log").read_text(encoding="utf-8", errors="replace")
    trials = re.findall(
        r'ISOLATED gravity trial "fall" input=([\d.]+) neural=([\d.]+) motor=(\w+) applied=(\w+) event-to-action-ms=(\d+)',
        log,
    )
    if not trials or not live["connected"] or not health.get("minecraft_bridge"):
        raise SystemExit("Pending a verified live bridge and completed physics trial.")
    strength, distress, motor, applied, latency = trials[-1]
    if applied != "true" or motor != "brace":
        raise SystemExit("The gravity trial did not execute its reflex.")
    expected = json.loads((Path(__file__).with_name("release.json")).read_text())[
        "game"
    ]
    if (
        mc["version"]["name"] != "Paper " + expected
        or live["frame"]["version"] != expected
        or live["frame"]["body_type"] != "player"
    ):
        raise SystemExit("Expected the deployed release and a player entity.")
    chimes = re.findall(
        r"Chime trial attention=([\d.]+) orient=true yaw-change=([\d.]+) event-to-turn-ms=(\d+)",
        log,
    )
    if not chimes:
        raise SystemExit("No verified live auditory orientation.")
    account = json.loads((LAB / "server/ops.json").read_text())
    ops = [dict(name=p["name"], level=p["level"]) for p in account]
    sighting = LAB / "recorded-avatar-26.3.json"
    if not sighting.exists():
        previous = LAB / "integration-report.json"
        candidates = [live["frame"]]
        if previous.exists():
            candidates.insert(
                0, json.loads(previous.read_text()).get("current_frame", {})
            )
        for f in candidates:
            if any(a.get("skin") for a in f.get("avatars", [])):
                sighting.write_text(json.dumps(public_frame(f), indent=2))
                break
    report = dict(
        time_utc=datetime.now(timezone.utc).isoformat(),
        version=mc["version"],
        players_online=mc["players"]["online"],
        listener="127.0.0.1:25565",
        controller=health,
        current_frame=public_frame(live["frame"]),
        difficulty="peaceful" if "The difficulty is Peaceful" in log else "unchecked",
        operators=ops,
        plan=live["plan"],
        motor=live["motor"],
        chime=dict(
            attention=float(chimes[-1][0]),
            yaw_degrees=float(chimes[-1][1]),
            ms=int(chimes[-1][2]),
        ),
        gravity_trial=dict(
            input=float(strength),
            distress=float(distress),
            motor=motor,
            event_to_action_ms=int(latency),
        ),
        generated_observations=[e for e in live["events"] if e["kind"] == "ambient"][
            -2:
        ],
        player_chat_observed=bool(
            re.search(r"\[Async Chat Thread.*\]: <", log)
            and any(e["kind"] == "chat" for e in live["events"])
        ),
    )
    if duration:
        end = time.monotonic() + duration
        poses = []
        while time.monotonic() < end:
            snapshot = read("state")
            game = snapshot["minecraft"]
            f = game["frame"]
            if not game["connected"] or game["session"] != live["session"]:
                raise RuntimeError(
                    "The production session changed during motion sampling."
                )
            if f.get("pose") and (not poses or f["tick"] > poses[-1]["tick"]):
                poses.append(
                    dict(
                        tick=f["tick"],
                        position=f["position"],
                        action=game["motor"].get("action"),
                        **f["pose"],
                    )
                )
            time.sleep(0.45)
        if not poses:
            raise RuntimeError("No live player poses were observed.")
        report["motion"] = dict(
            samples=len(poses),
            seconds=duration,
            actions=sorted({p["action"] for p in poses if p["action"]}),
            distance=round(
                sum(
                    math.dist(a["position"][::2], b["position"][::2])
                    for a, b in zip(poses, poses[1:])
                ),
                3,
            ),
            head_torso_degrees=round(
                max(
                    abs(math.remainder(p["head_yaw"] - p["body_yaw"], 360))
                    for p in poses
                ),
                3,
            ),
            pitch_range_degrees=round(
                max(p["pitch"] for p in poses) - min(p["pitch"] for p in poses), 3
            ),
        )
        report["affect"] = snapshot["affect"]
        (LAB / "live-poses-26.3.json").write_text(
            json.dumps(poses, separators=(",", ":")), encoding="utf-8"
        )
    (LAB / "integration-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))
