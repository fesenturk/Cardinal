"""Capture a live room once, then generate three private plans from the identical observation."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import urlopen
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import cardinal_world
from cardinal_minecraft import MinecraftBridge
from cardinal_neural_imagination import NeuralImagination
from cardinal_world import Resident
from minecraft.check_live_whole_brain import served_checkpoint


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def capture(folder, state):
    if (folder / "room.json").exists() or (folder / "resident.pt").exists():
        raise ValueError(
            "Choose a new capture folder or replay the existing one without --capture."
        )
    with urlopen("http://127.0.0.1:8084/state", timeout=15) as reply:
        game = json.load(reply)["minecraft"]
    if not game["connected"] or game["frame"].get("body_type") != "player":
        raise ValueError("The controller has no current player-body frame.")
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(state, folder / "resident.pt")
    write_json(folder / "room.json", dict(session=game["session"], frame=game["frame"]))


def private_replay(folder, output):
    if os.environ.get("CARDINAL_TRIAL_CHECKPOINT") or os.environ.get(
        "CARDINAL_INFERENCE_WORKLOAD"
    ) not in (None, "background"):
        raise ValueError(
            "The replay requires the registered checkpoint and background scheduling."
        )
    room = json.loads((folder / "room.json").read_text(encoding="utf8"))
    frame = room["frame"]
    session = room["session"]
    fingerprint = served_checkpoint("Cardinal-M")
    with tempfile.TemporaryDirectory() as temp:
        isolated = Path(temp)
        state = isolated / "resident.pt"
        shutil.copyfile(folder / "resident.pt", state)
        saved = Resident.load(state)
        if saved.connectome_state.get("session") != session:
            raise ValueError(
                "The saved resident and captured room have different session IDs."
            )
        bridge = MinecraftBridge(state, threading.Lock(), isolated / "bridge.key")
        stopped = threading.Event()

        def keep_local_clock():
            while not stopped.wait(1):
                with bridge.condition:
                    bridge.seen_at = time.monotonic()

        ticker = threading.Thread(target=keep_local_clock, daemon=True)
        ticker.start()
        try:
            circuit = bridge.connectome
            circuit.open_imagination = NeuralImagination(
                circuit.graph, circuit.visual.population, circuit.saved_visual_learning
            )
            bridge.session = session
            bridge.frame = copy.deepcopy(frame)
            starting = copy.deepcopy(frame["neuro"].get("activity_proposals", []))
            circuit.activity_proposals = copy.deepcopy(starting)
            report = dict(
                place=frame.get("place"),
                room_tick=frame["tick"],
                snapshot_tick=saved.connectome_state.get("tick"),
                checkpoint=fingerprint,
                fixed_frame_sha256=hashlib.sha256(
                    (folder / "room.json").read_bytes()
                ).hexdigest(),
                resident_snapshot_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                saved_memories=saved.memory[-24:],
                starting_proposals=starting,
                turns=[],
                method="One measured frame, tick, and seed throughout. Saved proposals and recall provenance accumulate privately. No game server, frame polling, or actuation during replay.",
            )
            original = cardinal_world.checkpoint_request
            for number in range(1, 4):
                requests = []

                def record(*args, **kwargs):
                    req = original(*args, **kwargs)
                    data = json.loads(req.data)
                    meta = data["metadata"]
                    requests.append(
                        dict(
                            messages=data["messages"],
                            seed=data["seed"],
                            temperature=data["temperature"],
                            choices=meta["observation_choices"],
                            recent=(meta.get("resident_speech") or {}).get("recent"),
                            priority=meta["cardinal_priority"],
                        )
                    )
                    return req

                started = time.monotonic()
                with patch.object(cardinal_world, "checkpoint_request", record):
                    while True:
                        try:
                            bridge.seen_at = time.monotonic()
                            step = bridge.generate_reply(
                                session,
                                "Decide what to do next.",
                                None,
                                "plan",
                                time.monotonic(),
                            )
                            break
                        except HTTPError as error:
                            if error.code != 503 or time.monotonic() - started > 180:
                                raise
                            with error:
                                yielded = (
                                    json.load(error).get("error", {}).get("code")
                                    == "player_waiting"
                                )
                            if not yielded:
                                raise
                            time.sleep(2)
                proposal = copy.deepcopy(circuit.activity_proposals[-1])
                if (
                    not step
                    or step != proposal["first_step"]
                    or proposal["source"] != "Cardinal-M"
                ):
                    raise ValueError(
                        "The bridge did not commit a complete native proposal and first step."
                    )
                if bridge.frame != frame:
                    raise RuntimeError("The replay's fixed observation changed.")
                report["turns"].append(
                    dict(
                        number=number,
                        proposal=proposal,
                        elapsed_seconds=round(time.monotonic() - started, 2),
                        recalled=(bridge.plan.get("imagined_connection") or {}).get(
                            "recalled_fragments", []
                        ),
                        requests=requests,
                        discarded_commands={
                            "hand": bool(bridge.hand_command),
                            "table": bool(bridge.table_command),
                            "outbound": len(bridge.out),
                        },
                    )
                )
                bridge.hand_command.clear()
                bridge.table_command.clear()
                bridge.out.clear()
                write_json(output, report)
                print(
                    json.dumps(dict(turn=number, proposal=proposal), ensure_ascii=True),
                    flush=True,
                )
        finally:
            stopped.set()
            ticker.join(2)
            bridge.close()
            bridge.worker.join(4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Holds the recorded frame and saved resident."
    )
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Read the live controller once into a new capture folder before replaying.",
    )
    parser.add_argument(
        "--state", type=Path, default=ROOT / "artifacts/cardinal-world/resident.pt"
    )
    parser.add_argument(
        "--output", type=Path, help="Defaults to replay.json in the capture folder."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.output or args.folder / "replay.json"
    if output.resolve() in {
        args.state.resolve(),
        (args.folder / "room.json").resolve(),
        (args.folder / "resident.pt").resolve(),
    }:
        parser.error("The report and the source data must use separate files.")
    if args.capture:
        capture(args.folder, args.state)
    private_replay(args.folder, output)


if __name__ == "__main__":
    main()
