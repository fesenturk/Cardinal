"""Exercise the actual server-owned player in a separate, private 26.3 world."""

import json
import math
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from local_server import ROOT, LAB, SERVER, STAGE, jdk

sys.path.insert(0, str(ROOT))
from cardinal_world_serve import CourtyardServer
from cardinal_world import Resident
import torch


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        os.link(source, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--circuit",
        action="store_true",
        help="Exercise the measured circuits on a real Paper chime in this separate world.",
    )
    parser.add_argument(
        "--hill",
        action="store_true",
        help="Ask Cardinal to walk down a snow-covered ledge toward a local voice.",
    )
    parser.add_argument(
        "--cliff",
        action="store_true",
        help="Check a local call across an impassable drop in the disposable world.",
    )
    parser.add_argument(
        "--learned",
        action="store_true",
        help="Walk down the ledge in response to a held-out learned movement request.",
    )
    parser.add_argument(
        "--impulse",
        action="store_true",
        help="Check physical recoil after direct neural stimulation with nobody nearby.",
    )
    options = parser.parse_args()
    circuit, hill, cliff = (
        options.circuit,
        options.hill or options.cliff or options.learned,
        options.cliff,
    )
    prompt = "Come on over to my side" if options.learned else "come here"
    torch.set_num_threads(1)
    lab = LAB / "player-trial"
    lab.mkdir(exist_ok=True)
    link(STAGE / "paper.jar", lab / "paper.jar")
    link(STAGE / "mojang_26.3.jar", lab / "cache/mojang_26.3.jar")
    link(SERVER / "versions/26.3/paper-26.3.jar", lab / "versions/26.3/paper-26.3.jar")
    plugin = lab / "plugins/CardinalBridge"
    plugin.mkdir(parents=True, exist_ok=True)
    shutil.copy2(STAGE / "CardinalBridge.jar", plugin.parent / "CardinalBridge.jar")
    shutil.copy2(LAB / "bridge.key", plugin / "bridge.key")
    shutil.copy2(SERVER / "eula.txt", lab / "eula.txt")
    (lab / "server.properties").write_text(
        "server-ip=127.0.0.1\nserver-port=25566\nonline-mode=true\nenable-rcon=false\nlevel-type=minecraft:flat\nlevel-name=trial\ngenerate-structures=false\ndifficulty=peaceful\nview-distance=3\nsimulation-distance=3\npause-when-empty-seconds=-1\n",
        encoding="ascii",
    )
    state = lab / "resident.pt"
    Resident().save(state)
    logpath = lab / (
        "learned-console.log"
        if options.learned
        else "cliff-console.log"
        if cliff
        else "hill-console.log"
        if hill
        else "connectome-console.log"
        if circuit
        else "trial-console.log"
    )
    with (
        CourtyardServer(state, 8184) as controller,
        logpath.open("w", encoding="utf8") as output,
    ):
        threading.Thread(target=controller.serve_forever, daemon=True).start()
        if not options.impulse:
            (plugin / "verify.once").write_text("trial")
        args = [
            str(jdk() / "java.exe"),
            "-Dcardinal.controller.port=8184",
            "-Xms256M",
            "-Xmx1350M",
            "-jar",
            "paper.jar",
            "--nogui",
        ]
        if hill:
            args.insert(1, "-Dcardinal.hillTrial=true")
        if options.learned:
            args.insert(1, "-Dcardinal.trialSpeech=" + prompt)
        if cliff:
            args.insert(1, "-Dcardinal.cliffTrial=true")
        proc = subprocess.Popen(
            args,
            cwd=lab,
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            started = time.monotonic()
            hit = False
            first_tick = None
            initial = None
            positions = []
            poses = []
            injury = None
            neural = []
            route = []
            speech = None
            arrived = None
            rest = None
            while (
                time.monotonic() - started < (100 if hill else 195)
                and proc.poll() is None
            ):
                time.sleep(0.10 if hill else 0.4)
                s = controller.minecraft.snapshot()
                frame = s["frame"]
                if not s["connected"] or frame.get("body_type") != "player":
                    continue
                if initial is None:
                    initial = frame["position"]
                    first_tick = frame["tick"]
                    print("Full player frame", initial, flush=True)
                positions.append(frame["position"])
                if options.impulse:
                    from local_server import sha
                    from neural_impulse_trial import live_body, TRIALS

                    report = live_body(
                        json.loads(TRIALS.read_text()),
                        "http://127.0.0.1:8184",
                        lab / "neural-impulse-player.json",
                    )
                    case = report["trials"]["sensory"]
                    frames = [case["before"], *case["frames"]]
                    recoil = sum(
                        math.dist(a["position"][::2], b["position"][::2])
                        for a, b in zip(frames, frames[1:])
                        if a["motor"] == "retreat"
                        and a["tick"] - frames[0]["tick"] <= 50
                    )
                    if (
                        recoil < 0.3
                        or max(f["peripheral"] for f in frames)
                        or len({f["health"] for f in frames}) != 1
                    ):
                        raise RuntimeError(
                            f"Unverified physical recoil, measured {recoil:.3f} blocks"
                        )
                    summary = dict(
                        distance_during_retreat=round(recoil, 3),
                        plugin_sha256=sha(STAGE / "CardinalBridge.jar"),
                    )
                    (lab / "neural-recoil.json").write_text(
                        json.dumps(summary, indent=2)
                    )
                    print(summary, flush=True)
                    sys.exit(0)
                if hill:
                    nav = frame.get("navigation", {})
                    leg = frame.get("neuro", {}).get("legs", {})
                    if leg and leg["posture"] == "standing":
                        rest = dict(
                            position=frame["position"], legs=leg, pose=frame["pose"]
                        )
                    if (
                        nav.get("request", 0) > 0
                        and leg
                        and (not route or route[-1]["tick"] != frame["tick"])
                    ):
                        row = dict(
                            tick=frame["tick"],
                            position=frame["position"],
                            pose=frame["pose"],
                            legs=leg,
                            navigation=nav,
                            raw_legs=frame["legs"],
                            health=frame["health"],
                            motor=s["motor"].get("source"),
                            readout=s["motor"].get("language_intent"),
                        )
                        route.append(row)
                        if nav["state"] == "arrived":
                            arrived = row
                    speech = next(
                        (
                            event.get("text")
                            for event in s["events"]
                            if event.get("kind") == "chat" and event.get("motor_report")
                        ),
                        None,
                    )
                    if (
                        cliff
                        and speech
                        and route
                        and route[-1]["tick"] - route[0]["tick"] >= 64
                    ):
                        break
                    if (
                        arrived
                        and speech
                        and rest
                        and rest["legs"]["footfalls"] >= arrived["legs"]["footfalls"]
                    ):
                        break
                    continue
                if circuit:
                    signal = frame.get("neuro", {})
                    sound = frame.get("sound", {})
                    if (
                        signal
                        and signal.get("cue_age_seconds") is not None
                        and (not neural or frame["tick"] != neural[-1]["tick"])
                    ):
                        neural.append(
                            dict(
                                tick=frame["tick"],
                                sound=sound.get("kind"),
                                relative_sound=sound.get("direction"),
                                head_yaw=frame["pose"]["head_yaw"],
                                motor_turn=s["motor"].get("connectome_turn"),
                                **signal,
                            )
                        )
                    if neural and frame["tick"] - neural[0]["tick"] >= 120:
                        break
                    continue
                if frame.get("pose") and (
                    not poses or frame["tick"] > poses[-1]["tick"]
                ):
                    poses.append(
                        dict(
                            tick=frame["tick"],
                            position=frame["position"],
                            action=s["motor"].get("action"),
                            **frame["pose"],
                        )
                    )
                if not hit:
                    proc.stdin.write(
                        "minecraft:damage @e[tag=cardinal_player_body,limit=1] 2 minecraft:player_attack\n"
                    )
                    proc.stdin.flush()
                    hit = True
                injury = Resident.load(state).last_injury
                if (
                    injury
                    and s["plan"]
                    and poses
                    and frame["tick"] - first_tick >= 780
                    and (plugin / "vision-trial.json").exists()
                ):
                    break
            text = logpath.read_text(encoding="utf8", errors="replace")
            if hill:
                end = arrived or (route[-1] if route else {})
                drop = (
                    round(route[0]["position"][1] - end["position"][1], 3)
                    if route
                    else 0
                )
                distance = end.get("navigation", {}).get("progress", 0)
                postures = sorted({r["legs"]["posture"] for r in route})
                steps = (
                    end.get("legs", {}).get("footfalls", 0)
                    - route[0]["legs"]["footfalls"]
                    if route
                    else 0
                )
                result = dict(
                    body=frame.get("body_type"),
                    prompt=prompt,
                    reply=speech,
                    arrival=bool(arrived),
                    descent=drop,
                    progress=round(distance, 3),
                    end_range=round(end.get("navigation", {}).get("range", -1), 3),
                    footfalls=steps,
                    observed_postures=postures,
                    standing=rest,
                    trace=route,
                )
                (
                    lab
                    / (
                        "learned-walk.json"
                        if options.learned
                        else "cliff-walk.json"
                        if cliff
                        else "hill-walk.json"
                    )
                ).write_text(json.dumps(result, indent=2))
                if options.learned and not any(
                    (r["readout"] or {}).get("confidence", 0) >= 0.85 for r in route
                ):
                    raise RuntimeError(
                        "No accepted learned movement readout reached the motor."
                    )
                print(
                    {k: v for k, v in result.items() if k not in ("trace", "standing")},
                    flush=True,
                )
                if cliff:
                    if (
                        not route
                        or not speech
                        or "stuck" not in speech
                        or arrived
                        or distance > 0.35
                        or end["navigation"]["state"] != "blocked"
                    ):
                        raise RuntimeError(
                            "The isolated cliff should block the walk and report the obstruction"
                        )
                    sys.exit(0)
                if (
                    not arrived
                    or not speech
                    or drop < 0.8
                    or distance < 4
                    or steps < 4
                    or "walking" not in postures
                ):
                    raise RuntimeError(
                        "Snowy hill did not pass the physical walk and speech checks. See hill-walk.json"
                    )
                sys.exit(0)
            if circuit:
                notes = [r for r in neural if r["sound"] == "note_block_play"]
                if (
                    not notes
                    or max(r["directional_confidence"] for r in notes) < 0.1
                    or "orient=true" not in text
                ):
                    raise RuntimeError(
                        "No verified fly-network response to a real Paper chime"
                    )
                result = dict(
                    body=frame["body_type"],
                    cue="Paper note block",
                    samples=len(neural),
                    peak_confidence=max(r["directional_confidence"] for r in notes),
                    peak_parietal=max(r["parietal"] for r in neural),
                    first=neural[0],
                    last=neural[-1],
                    trace=neural,
                )
                (lab / "connectome-chime.json").write_text(json.dumps(result, indent=2))
                print(
                    {
                        k: v
                        for k, v in result.items()
                        if k not in ("trace", "first", "last")
                    },
                    flush=True,
                )
                sys.exit(0)
            if (
                not initial
                or not injury
                or not s["plan"]
                or "cardinal player body type=player" not in text.lower()
            ):
                raise RuntimeError(
                    f"Player trial incomplete. Body={initial}, injury={bool(injury)}, plan={s.get('plan')}. Inspect {lab / 'trial-console.log'}"
                )
            if not poses:
                raise RuntimeError(
                    "No gait or gaze telemetry received from the actual player"
                )
            path = sum(
                math.dist(a["position"][::2], b["position"][::2])
                for a, b in zip(poses, poses[1:])
                if b["action"] == "explore" and b["tick"] > first_tick + 75
            )
            yaw_range = max(
                abs(math.remainder(p["head_yaw"] - p["body_yaw"], 360)) for p in poses
            )
            pitch_range = max(p["pitch"] for p in poses) - min(
                p["pitch"] for p in poses
            )
            motion = dict(
                samples=len(poses),
                voluntary_exploration_distance=round(path, 2),
                max_head_torso_degrees=round(yaw_range, 2),
                pitch_range_degrees=round(pitch_range, 2),
                max_horizontal_speed=max(p["speed"] for p in poses),
                distinct_walk_speeds=len(
                    {p["speed"] for p in poses if p["action"] == "explore"}
                ),
            )
            if path < 1 or yaw_range < 3 or pitch_range < 2:
                raise RuntimeError(
                    f"Insufficient observed independent motion: {motion}"
                )
            result = dict(
                body=frame["body"],
                type=frame["body_type"],
                first_position=initial,
                last_position=positions[-1],
                motion=motion,
                affect=Resident.load(state).brain.affect.summary(),
                plan=s["plan"],
                motor=s["motor"],
                injury=injury,
                distinct_positions=len({tuple(p) for p in positions}),
            )
            (lab / "poses.json").write_text(json.dumps(poses, separators=(",", ":")))
            (lab / "result.json").write_text(json.dumps(result, indent=2))
            print(result, flush=True)
        finally:
            if proc.poll() is None:
                proc.stdin.write("stop\n")
                proc.stdin.flush()
                proc.wait(timeout=50)
            controller.shutdown()
