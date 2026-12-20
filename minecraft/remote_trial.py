"""Run native 26.3 multiplayer on a private disposable world using the actual speech service."""

import json
import argparse
import hashlib
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import urlopen
from uuid import UUID
from minecraft.local_server import LAB, ROOT, jdk
from minecraft.remote_native import command


def vacant():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--social", action="store_true")
    parser.add_argument(
        "--openers",
        action="store_true",
        help="Verify two independent public openings plus unprompted self-expression",
    )
    parser.add_argument(
        "--player-priority",
        action="store_true",
        help="Send player questions while the resident considers an opener",
    )
    parser.add_argument(
        "--players",
        nargs=3,
        metavar=("RESIDENT_ACCOUNT", "OBSERVER", "VISITOR"),
        help="Test with three other Java profile names",
    )
    args = parser.parse_args()
    social = args.social
    if args.openers and not social:
        parser.error("--openers requires --social")
    if args.player_priority and not social:
        parser.error("--player-priority requires --social")
    names = args.players or (
        ("AmberComet", "SageBrook", "BirchPilot")
        if social
        else ("ExampleResident", "ExampleVisitor")
    )
    if args.players and (
        not social
        or len({n.casefold() for n in names}) != 3
        or not all(re.fullmatch(r"\w{1,16}", n, re.ASCII) for n in names)
    ):
        parser.error(
            "--players requires --social and three distinct Java profile names"
        )
    folder = Path(tempfile.mkdtemp(prefix="remote-java-", dir=ROOT / "tmp"))
    print("Private trial:", folder, flush=True)
    game, brain = vacant(), vacant()
    key = folder / "bridge.key"
    key.write_text(secrets.token_hex(32), encoding="utf8")
    shutil.copy2(LAB / "server" / "eula.txt", folder / "eula.txt")
    whitelist = [
        {
            "name": name,
            "uuid": str(
                UUID(
                    bytes=hashlib.md5(("OfflinePlayer:" + name).encode()).digest(),
                    version=3,
                )
            ),
        }
        for name in names
    ]
    (folder / "whitelist.json").write_text(json.dumps(whitelist), encoding="utf8")
    shutil.copy2(ROOT / "artifacts/cardinal-world/resident.pt", folder / "resident.pt")
    (folder / "server.properties").write_text(
        f"server-ip=127.0.0.1\nserver-port={game}\nonline-mode=false\n"
        "white-list=true\nenforce-secure-profile=false\nlevel-type=minecraft:flat\ndifficulty=peaceful\nview-distance=3\n"
        "simulation-distance=3\ngenerate-structures=false\nspawn-protection=0\nmotd=Private transport trial\n",
        encoding="ascii",
    )
    (folder / "fixture.json").write_text(
        json.dumps(
            dict(
                gamePort=game,
                brainPort=brain,
                social=social,
                openers=args.openers,
                playerPriority=args.player_priority,
                names=names,
                commands=[command(folder / f"player-{name}") for name in names],
            )
        ),
        encoding="utf8",
    )
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with (
        (folder / "server.log").open("w", encoding="utf8") as game_log,
        (folder / "brain.log").open("w", encoding="utf8") as brain_log,
    ):
        server = subprocess.Popen(
            [
                str(jdk() / "java.exe"),
                "-Xms128M",
                "-Xmx650M",
                "-XX:ActiveProcessorCount=3",
                "-jar",
                str(LAB / "server/cache/mojang_26.3.jar"),
                "nogui",
            ],
            cwd=folder,
            stdin=subprocess.PIPE,
            stdout=game_log,
            stderr=subprocess.STDOUT,
            text=True,
            creationflags=hidden,
        )
        control = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "cardinal_world_serve.py"),
                "--state",
                str(folder / "resident.pt"),
                "--bridge-key",
                str(key),
                "--port",
                str(brain),
            ],
            cwd=ROOT,
            stdout=brain_log,
            stderr=subprocess.STDOUT,
            creationflags=hidden,
        )
        try:
            deadline = time.monotonic() + 115
            while time.monotonic() < deadline:
                if server.poll() is not None or control.poll() is not None:
                    raise RuntimeError("Private fixture exited during startup")
                if "Done (" in (folder / "server.log").read_text(
                    encoding="utf8", errors="replace"
                ):
                    try:
                        with urlopen(
                            f"http://127.0.0.1:{brain}/health", timeout=2
                        ) as health:
                            if json.load(health).get("remote_player"):
                                break
                    except OSError:
                        pass
                time.sleep(1)
            else:
                raise TimeoutError("Private server startup timed out")

            def position_players():
                deadline = time.monotonic() + 100
                while time.monotonic() < deadline and server.poll() is None:
                    log = (folder / "server.log").read_text(
                        encoding="utf8", errors="replace"
                    )
                    if all(name + " joined the game" in log for name in names):
                        if social:
                            resident, observer, guest = names
                            # A stable encounter needs a room in which two players can remain within earshot.
                            server.stdin.write(
                                "time set day\nweather clear\n"
                                "fill -3 -61 -2 3 -57 5 minecraft:smooth_sandstone hollow\n"
                                "setblock 0 -57 1 minecraft:sea_lantern\n"
                                f"tp {resident} 0.5 -60 0.5 0 0\n"
                                f"tp {observer} 60.5 -60 0.5\ntp {guest} 64.5 -60 3.5\n"
                                "setblock 0 -60 5 minecraft:oak_log\n"
                            )
                            server.stdin.flush()
                            (folder / "apart-ready").touch()
                            while (
                                server.poll() is None and not (folder / "meet").exists()
                            ):
                                time.sleep(0.2)
                            if server.poll() is None:
                                server.stdin.write(
                                    f"tp {resident} 0.5 -60 0.5 0 0\ntp {guest} 0.5 -60 3.5 180 0\n"
                                )
                                server.stdin.flush()
                            if args.openers:
                                while (
                                    server.poll() is None
                                    and not (folder / "next-guest").exists()
                                ):
                                    time.sleep(0.2)
                                if server.poll() is None:
                                    server.stdin.write(
                                        f"tp {guest} 64.5 -60 3.5\ntp {resident} 0.5 -60 0.5 0 0\ntp {observer} 0.5 -60 3.5 180 0\n"
                                    )
                                    server.stdin.flush()
                            return
                        positions = f"tp {names[0]} 0.5 -60 0.5 0 0\ntp {names[1]} 0.5 -60 7.5 180 0\n"
                        server.stdin.write(positions)
                        server.stdin.flush()
                        # Start the walking case at a known separation even if Cardinal approached during chat.
                        while (
                            server.poll() is None
                            and not (folder / "walk-setup").exists()
                        ):
                            time.sleep(0.2)
                        if server.poll() is None:
                            server.stdin.write(positions)
                            server.stdin.flush()
                        return
                    time.sleep(0.4)

            threading.Thread(target=position_players, daemon=True).start()
            subprocess.run(
                ["node", str(ROOT / "minecraft/remote/game_trial.js"), str(folder)],
                cwd=ROOT,
                timeout=660 if social else 460,
                check=True,
                creationflags=hidden,
            )
            result = json.loads((folder / "result.json").read_text(encoding="utf8"))
            if social:
                import torch

                snapshot = torch.load(
                    folder / "resident.pt", map_location="cpu", weights_only=True
                )
                for case in result["cases"]:
                    if "question" not in case:
                        continue
                    for index, receipt in reversed(snapshot["speech_receipts"].items()):
                        if (
                            receipt.get("chat_scope")
                            and tuple(snapshot["dialogue"][index - 1])
                            == (case["from"], case["question"])
                            and snapshot["dialogue"][index][1] == case["answer"]
                        ):
                            case["source"] = receipt.get("source")
                            if receipt.get("profile_grounding"):
                                case["profile_grounding"] = receipt["profile_grounding"]
                            break
            target = LAB / (
                "multiplayer-extroversion.json"
                if args.openers
                else "multiplayer-social-player-priority.json"
                if args.player_priority
                else "multiplayer-social-alternate.json"
                if args.players
                else "multiplayer-social-trial.json"
                if social
                else "multiplayer-trial.json"
            )
            target.write_text(
                json.dumps(
                    {
                        **result,
                        "mode": "private vanilla 26.3, offline test identities, live Cardinal inference",
                    },
                    indent=2,
                ),
                encoding="utf8",
            )
        finally:
            if server.poll() is None:
                server.stdin.write("stop\n")
                server.stdin.flush()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.terminate()
                    server.wait()
            if control.poll() is None:
                control.terminate()
            control.wait()


if __name__ == "__main__":
    main()
