"""Exercise the staged player body in a loopback Paper corridor using ordinary motor frames."""

import json
import math
import os
import secrets
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from local_server import LAB, RELEASE, SERVER, STAGE, jdk, sha


def run():
    lab = LAB / "wall-gaze-trial"
    plugin = lab / "plugins/CardinalBridge"
    plugin.mkdir(parents=True, exist_ok=True)
    version = RELEASE["game"]
    for source in (SERVER / "libraries").rglob("*.jar"):
        target = lab / source.relative_to(SERVER)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(source, target)
    for rel in (
        f"cache/mojang_{version}.jar",
        f"versions/{version}/paper-{version}.jar",
    ):
        target = lab / rel
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            os.link(SERVER / rel, target)
    shutil.copyfile(STAGE / "CardinalBridge.jar", plugin.parent / "CardinalBridge.jar")
    shutil.copyfile(SERVER / "eula.txt", lab / "eula.txt")
    (plugin / "bridge.key").write_text(secrets.token_hex(32))
    (lab / "server.properties").write_text(
        "server-ip=127.0.0.1\nserver-port=0\nonline-mode=true\n"
        "white-list=true\nlevel-type=minecraft:flat\ndifficulty=peaceful\nview-distance=3\nsimulation-distance=3\n"
        "generate-structures=false\npause-when-empty-seconds=-1\nlevel-seed=492381\n"
    )
    motor = dict(
        action="observe",
        target="",
        pace=0.12,
        space=2,
        look=0.35,
        tension=0.05,
        speaking=False,
        turn=0,
        source="private geometry trial",
    )
    sample = {}

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            frame = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = {}
            if self.path == "/minecraft/frame":
                sample.update(frame)
                reply = dict(commands=[], motor=dict(motor, seq=frame["tick"]))
            wire = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)

        def log_message(self, *_):
            pass

    with (
        HTTPServer(("127.0.0.1", 0), Receiver) as http,
        (lab / "console.log").open("w") as log,
    ):
        threading.Thread(target=http.serve_forever, daemon=True).start()
        proc = subprocess.Popen(
            [
                str(jdk() / "java.exe"),
                f"-Dcardinal.controller.port={http.server_port}",
                "-Dcardinal.bodyTrial=true",
                "-XX:ActiveProcessorCount=3",
                "-Xms192m",
                "-Xmx900m",
                "-jar",
                str(STAGE / "paper.jar"),
                "--nogui",
            ],
            cwd=lab,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def console(line):
            proc.stdin.write(line + "\n")
            proc.stdin.flush()

        def wait_for(label, predicate, timeout=12):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and proc.poll() is None:
                row = sample.copy()
                if row and predicate(row):
                    return row
                time.sleep(0.1)
            raise AssertionError(
                (
                    label,
                    {
                        k: sample.get(k)
                        for k in ("tick", "x", "y", "z", "pose", "ahead")
                    },
                )
            )

        try:
            wait_for("player spawned", lambda r: r.get("body_type") == "player", 90)
            console("forceload add 32 16 47 47")
            console("fill 37 71 22 43 71 42 stone")
            console("fill 37 72 22 43 76 42 air")
            console("fill 39 72 22 39 75 41 stone")
            console("fill 41 72 22 41 75 41 stone")
            console("fill 39 72 41 41 75 41 bookshelf")
            console("tp @e[tag=cardinal_player_body,limit=1] 40.5 72 40.5 0 0")
            motor["look_point"] = [40.5, 73.62, 41.5]
            facing = wait_for(
                "eyes on close bookshelf",
                lambda r: abs(r["z"] - 40.5) < 0.05 and r["ahead"] == "bookshelf",
            )
            wait_for(
                "explicit attention maintained",
                lambda r: (
                    r["tick"] >= facing["tick"] + 36 and r["ahead"] == "bookshelf"
                ),
            )
            del motor["look_point"]
            released = sample["tick"]
            opened = wait_for(
                "idle head looks down open corridor",
                lambda r: (
                    r["tick"] > released
                    and math.cos(math.radians(r["pose"]["head_yaw"])) < -0.86
                    and r["ahead"] != "bookshelf"
                ),
            )
            assert math.hypot(opened["x"] - 40.5, opened["z"] - 40.5) < 0.1, (
                "observe moved the feet"
            )
            motor["action"] = "explore"
            escaped = wait_for(
                "walking into the open corridor",
                lambda r: r["z"] <= 37.5 and 40.25 < r["x"] < 40.75,
            )
            report = dict(
                plugin_sha256=sha(plugin.parent / "CardinalBridge.jar"),
                game=version,
                deliberate_target=facing["ahead"],
                idle_head_yaw=opened["pose"]["head_yaw"],
                release_to_open_view_ticks=opened["tick"] - released,
                walked_blocks=round(40.5 - escaped["z"], 2),
                walk_ticks=escaped["tick"] - opened["tick"],
            )
            (lab / "result.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
        finally:
            if proc.poll() is None:
                console("stop")
                proc.wait(timeout=50)
            http.shutdown()


if __name__ == "__main__":
    run()
