"""Desktop host for Cardinal's local server, brain, imagination, world controls and model chat."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from uuid import uuid4

from minecraft.verify_server import status as minecraft_status
from minecraft.remote_manager import RemoteConnection, ROLEPLAY, practice_state
from cardinal_discord import DiscordResident
from cardinal_discord_model import DiscordResidentModel, _motion
from cardinal_discord_transport import DiscordTransportFactory, ManagerTunnel

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "artifacts/cardinal-minecraft"
BASE = "http://127.0.0.1:8085"
ACTIONS = {
    "StartTogether",
    "StartAll",
    "StartCardinal",
    "StopWorld",
    "StopAll",
    "ReloadController",
    "ReloadInference",
}
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def local_json(port, route, timeout=2):
    try:
        with urlopen(f"http://127.0.0.1:{port}/{route}", timeout=timeout) as response:
            return json.load(response)
    except (OSError, ValueError):
        return {}


def snapshot():
    def game_status():
        try:
            return minecraft_status()
        except (OSError, ValueError, EOFError):
            return {}

    with ThreadPoolExecutor(max_workers=4) as pool:
        provider = pool.submit(local_json, 8083, "health")
        brain = pool.submit(local_json, 8084, "health")
        state = pool.submit(local_json, 8084, "state", 4)
        game = pool.submit(game_status)
        provider, brain, state, game = (
            x.result() for x in (provider, brain, state, game)
        )
    live = state.get("minecraft", {})
    frame = live.get("frame", {})
    circuit = frame.get("neuro", {})
    legs = circuit.get("legs", {})
    displacement = (
        _motion({"movement": frame.get("measured_movement")}).get("movement")
        if live.get("connected")
        else None
    )
    spoken = next(
        (
            e
            for e in reversed(live.get("events", []))
            if e.get("question") and e.get("first_preview_seconds") is not None
        ),
        {},
    )
    return dict(
        world=game.get("version", {}).get("name"),
        players=game.get("players", {}).get("online"),
        model="Cardinal-M" in provider.get("directories", {}),
        controller=bool(brain),
        queue=provider.get("inference_queue", {}),
        jev=live.get("jev", {}),
        brain_device=circuit.get("recurrence_backend"),
        brain_ms=circuit.get("update_ms"),
        last_game_first_words_s=spoken.get("first_preview_seconds"),
        connected=bool(live.get("connected")),
        measured_movement=displacement,
        session=live.get("session"),
        place=frame.get("place"),
        health=frame.get("health"),
        food=frame.get("food"),
        footfalls=legs.get("footfalls"),
        posture=frame.get("life", {}).get("posture", legs.get("posture")),
        life=frame.get("life", {}),
        motor=frame.get("player_action", {}),
        fly=circuit.get("fly_cells"),
        human=circuit.get("human_regions"),
        mood=state.get("affect", {}),
        dialogue=state.get("dialogue", [])[-5:],
    )


class DesktopHost(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 8085), Handler)
        self.key = secrets.token_urlsafe(32)
        self.instance = uuid4().hex
        self.lock = threading.Lock()
        self.action = {"busy": False, "message": ""}
        self.sample = {}
        self.last_sample = 0.0
        self.sampling = False
        self.last_seen = time.monotonic()
        self.private_tunnel = ManagerTunnel(ROOT)
        self.multiplayer = RemoteConnection(
            ROOT, LAB, shared_tunnel=self.private_tunnel
        )
        self.discord_transport = DiscordTransportFactory(self.private_tunnel)
        self.discord = DiscordResident(
            LAB, self.discord_transport, DiscordResidentModel()
        )
        self.discord.restore_session()

    def server_close(self):
        try:
            if hasattr(self, "discord"):
                self.discord.close()
            if hasattr(self, "private_tunnel"):
                self.private_tunnel.close()
        finally:
            super().server_close()

    def status(self):
        discord_presence = self.discord.connection_presence()
        with self.lock:
            if not self.sampling and time.monotonic() - self.last_sample >= 2:
                self.sampling = True
                threading.Thread(target=self.refresh, daemon=True).start()
            return {
                **self.sample,
                "discord_presence": discord_presence,
                "action": dict(self.action),
                "instance": self.instance,
                "brain_view_revision": str(
                    (ROOT / "cardinal_brain_view.html").stat().st_mtime_ns
                ),
            }

    def refresh(self):
        try:
            data = snapshot()
            with self.lock:
                self.sample = data
        finally:
            with self.lock:
                self.sampling = False
                self.last_sample = time.monotonic()

    def command(self, name):
        if name not in ACTIONS:
            raise ValueError("Unknown server control.")
        with self.lock:
            if self.action["busy"]:
                raise ValueError("A server control is already running.")
            self.action = {"busy": True, "name": name, "message": "Working…"}

        def run():
            try:
                if name == "StopAll":
                    self.discord.run("stop")
                    self.multiplayer.run("disconnect", {})
                cmd = [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "RemoteSigned",
                    "-File",
                    str(ROOT / "Manage-Cardinal.ps1"),
                    "-Action",
                    "StartAll" if name == "StartTogether" else name,
                ]
                with tempfile.TemporaryFile(mode="w+b") as log:
                    result = subprocess.run(
                        cmd,
                        cwd=ROOT,
                        creationflags=HIDDEN,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=220,
                    )
                    log.seek(0)
                    lines = [
                        line.strip()
                        for line in log.read().decode(errors="replace").splitlines()
                        if line.strip()
                    ]
                message = (
                    lines[-1]
                    if result.returncode == 0 and lines
                    else next(iter(lines), "Action finished.")
                )
                if name == "StartTogether" and result.returncode == 0:
                    self.discord.run("start")
                    message = (
                        "Minecraft is running. Discord "
                        + self.discord.connection_presence()
                        + "."
                    )
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                message = str(exc)
            with self.lock:
                self.action = {"busy": False, "name": name, "message": message}
                self.last_sample = 0.0

        threading.Thread(target=run, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    def forward_self_model(self, path, body=None):
        try:
            headers = {"X-Cardinal-Bridge": (LAB / "bridge.key").read_text().strip()}
            if body is not None:
                headers["Content-Type"] = "application/json"
            request = Request("http://127.0.0.1:8084/brain/self" + path, body, headers)
            with urlopen(request, timeout=12) as response:
                return self.send(
                    response.status,
                    response.read(),
                    response.headers.get_content_type(),
                )
        except HTTPError as error:
            return self.send(error.code, error.read(), error.headers.get_content_type())
        except OSError:
            return self.send(503, {"error": "The resident controller is offline."})

    def send(self, status, body, content_type="application/json"):
        data = (
            body
            if isinstance(body, bytes)
            else json.dumps(body, ensure_ascii=False).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != "127.0.0.1:8085":
            return self.send(403, {})
        self.server.last_seen = time.monotonic()
        if self.path == "/":
            page = (
                (ROOT / "cardinal_manager.html")
                .read_text(encoding="utf-8-sig")
                .replace("__DESKTOP_TOKEN__", self.server.key)
                .replace("__MANAGER_INSTANCE__", self.server.instance)
            )
            return self.send(200, page.encode(), "text/html; charset=utf-8")
        if self.path == "/health":
            return self.send(200, {"service": "cardinal-desktop"})
        if self.path == "/face/state":
            state = local_json(8084, "brain/face")
            return self.send(200, state or {"available": False})
        if self.path == "/brain/regions":
            sample = local_json(8084, "brain/regions")
            if not isinstance(sample, dict) or not isinstance(
                sample.get("available"), bool
            ):
                return self.send(
                    503, {"error": "The controller’s regional readout is unavailable."}
                )
            return self.send(200, sample)
        if self.path == "/face/identity" or re.fullmatch(
            r"/face/identity/portrait\.png\?revision=[0-9]{1,20}", self.path
        ):
            if not secrets.compare_digest(
                self.headers.get("X-Cardinal-Desktop", ""), self.server.key
            ):
                return self.send(403, {"error": "Use the local Cardinal desktop."})
            return self.forward_self_model(self.path.removeprefix("/face/identity"))
        if self.path in (
            "/brain/anatomy.js",
            "/brain/anatomy.json",
            "/discord/anatomy.js",
            "/discord/anatomy.json",
        ):
            is_script = self.path.endswith(".js")
            asset = ROOT / (
                "cardinal_reply_anatomy.js"
                if is_script
                else "cardinal_reply_anatomy.json"
            )
            mime = "text/javascript; charset=utf-8" if is_script else "application/json"
            return (
                self.send(200, asset.read_bytes(), mime)
                if asset.is_file()
                else self.send(404, {})
            )
        if self.path in ("/face/renderer.js", "/face/mesh.obj"):
            filename, mime = (
                ("cardinal_face.js", "text/javascript; charset=utf-8")
                if self.path.endswith(".js")
                else ("cardinal_face_model.obj", "text/plain; charset=utf-8")
            )
            asset = ROOT / filename
            return (
                self.send(200, asset.read_bytes(), mime)
                if asset.is_file()
                else self.send(404, {})
            )
        if self.path == "/roleplay":
            return self.send(200, dict(profiles=ROLEPLAY, **practice_state(LAB)))
        if self.path.startswith("/roleplay/help/"):
            selected = self.path.rsplit("/", 1)[-1]
            if selected not in ROLEPLAY:
                return self.send(404, {})
            bundle = {}
            for field, suffix in (
                ("live", "guest-help"),
                ("last_visit", "guest-visit"),
                ("published", "published-syntax"),
            ):
                path = LAB / (selected + "-" + suffix + ".json")
                if path.is_file():
                    result = json.loads(path.read_text(encoding="utf8"))
                    restricted = any(
                        "spectators cannot execute any command" in line.lower()
                        for answer in result.get("responses", ())
                        for line in answer.get("lines", ())
                    )
                    if field != "live" or (
                        result.get("phase") == "help_read" and not restricted
                    ):
                        bundle[field] = result
                    elif "last_visit" not in bundle:
                        bundle["last_visit"] = result
            return self.send(200, bundle)
        if self.path == "/status":
            return self.send(200, self.server.status())
        if self.path == "/favicon.ico":
            return self.send(
                200, (LAB / "cardinal-manager.ico").read_bytes(), "image/x-icon"
            )
        self.send(404, {})

    def do_POST(self):
        if (
            self.headers.get("Host") != "127.0.0.1:8085"
            or self.headers.get("Origin") != BASE
            or not secrets.compare_digest(
                self.headers.get("X-Cardinal-Desktop", ""), self.server.key
            )
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send(403, {"error": "Use the local Cardinal desktop."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.path == "/face/identity":
                if not 0 < size <= 8 * 1024 * 1024 + 65536:
                    return self.send(
                        413, {"error": "Choose a PNG or JPEG of 6 MiB or less."}
                    )
                return self.forward_self_model("", self.rfile.read(size))
            if not 0 < size <= (98304 if self.path == "/discord" else 16384):
                raise ValueError("Invalid control request.")
            req = json.loads(self.rfile.read(size))
            if not isinstance(req, dict):
                raise ValueError("Invalid control request.")
            if self.path == "/discord/synapses":
                from cardinal_discord_synapses import render_reply_activity

                discord = self.server.discord
                with discord.lock:
                    capture = next(
                        (
                            row["trace"]
                            for row in discord.speech_traces
                            if row["message_id"] == req.get("message_id")
                            and row["source"] == "resident"
                        ),
                        None,
                    )
                image = render_reply_activity(capture)
                return (
                    self.send(200, image, "image/png")
                    if image
                    else self.send(
                        404, {"error": "No recorded activity image for this reply."}
                    )
                )
            if self.path == "/discord":
                action = req.get("action", "status")
                discord = self.server.discord
                if action == "credential":
                    with discord.control:
                        if discord.status()["running"]:
                            raise ValueError(
                                "Stop automatic chat before changing its bot identity."
                            )
                        discord.persist_session(discord.settings, False)
                        self.server.discord_transport.save_token(req.get("token"))
                        with discord.lock:
                            discord.bot, discord.guilds, discord.channels = None, [], {}
                            state = discord.status()
                else:
                    state = discord.run(action, req)
                return self.send(
                    200, {**state, "setup": self.server.discord_transport.components()}
                )
            if self.path == "/roleplay":
                return self.send(200, practice_state(LAB, req["mode"]))
            if self.path == "/multiplayer/status":
                return self.send(200, self.server.multiplayer.status())
            if self.path == "/jev":
                packet = {"action": req.get("action")}
                if packet["action"] == "connect":
                    packet["key"] = req.get("key")
                call = Request(
                    "http://127.0.0.1:8084/minecraft/jev",
                    json.dumps(packet).encode(),
                    {
                        "Content-Type": "application/json",
                        "X-Cardinal-Bridge": (LAB / "bridge.key").read_text().strip(),
                    },
                )
                with urlopen(call, timeout=5) as result:
                    return self.send(200, json.load(result))
            if self.path == "/multiplayer":
                action = req.get("action")
                return self.send(200, self.server.multiplayer.run(action, req))
            if self.path == "/action":
                self.server.command(req.get("action"))
                return self.send(202, {"accepted": True})
            if self.path == "/posture":
                call = Request(
                    "http://127.0.0.1:8084/minecraft/body-control",
                    json.dumps({"posture": req.get("posture")}).encode(),
                    {
                        "Content-Type": "application/json",
                        "X-Cardinal-Bridge": (LAB / "bridge.key").read_text().strip(),
                    },
                )
                with urlopen(call, timeout=8) as response:
                    return self.send(202, json.load(response))
            if self.path == "/stimulate":
                index, strength = req["index"], req["strength"]
                if (
                    type(index) is not int
                    or type(strength) not in (float, int)
                    or not -1 <= strength <= 1
                ):
                    raise ValueError(
                        "Select a node index and a strength between −1 and 1."
                    )
                atlas = local_json(8084, "brain/atlas")
                if not atlas:
                    raise ValueError("Waiting for the brain atlas.")
                if "session" in req:
                    session = req["session"]
                elif req.get("offline"):
                    raise ValueError(
                        "Refresh the brain connection before applying the pulse."
                    )
                else:
                    session = (
                        local_json(8084, "state", 5).get("minecraft", {}).get("session")
                    )
                packet = dict(
                    id=req["id"] if "id" in req else str(uuid4()),
                    session=session,
                    offline=req.get("offline", False),
                    atlas=atlas["version"],
                    indices=[index],
                    strength=strength,
                )
                call = Request(
                    "http://127.0.0.1:8084/brain/impulse",
                    json.dumps(packet).encode(),
                    {
                        "Content-Type": "application/json",
                        "X-Cardinal-Bridge": (LAB / "bridge.key").read_text().strip(),
                    },
                )
                try:
                    with urlopen(call, timeout=10) as result:
                        return self.send(200, json.load(result))
                except HTTPError as error:
                    return self.send(error.code, json.load(error))
            self.send(404, {})
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.send(400, {"error": str(exc)})

    def log_message(self, *args):
        pass


def launch_window():
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    windows = []
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @callback
    def locate(handle, _):
        title = ctypes.create_unicode_buffer(256)
        name = ctypes.create_unicode_buffer(100)
        user32.GetWindowTextW(handle, title, len(title))
        user32.GetClassNameW(handle, name, len(name))
        if (
            user32.IsWindowVisible(handle)
            and name.value == "Chrome_WidgetWin_1"
            and title.value.startswith("Cardinal Server Manager")
        ):
            windows.append(handle)
        return True

    user32.EnumWindows(locate, 0)
    if windows:
        user32.ShowWindow(wintypes.HWND(windows[0]), 9)
        user32.SetForegroundWindow(wintypes.HWND(windows[0]))
        return
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", ""))
        / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", ""))
        / "Google/Chrome/Application/chrome.exe",
    ]
    browser = next((path for path in candidates if path.is_file()), None)
    if browser is None:
        raise RuntimeError("The desktop requires the installed Edge or Chrome runtime.")
    subprocess.Popen(
        [
            str(browser),
            "--app=" + BASE,
            "--user-data-dir=" + str(LAB / "manager-profile"),
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1430,980",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Run the local desktop host without opening its window.",
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-start", action="store_true")
    args = parser.parse_args()
    if args.verify or args.verify_start:
        if args.verify_start:
            subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-File",
                    str(ROOT / "Manage-Cardinal.ps1"),
                    "-Action",
                    "StartAll",
                ],
                cwd=ROOT,
                check=True,
            )
        data = snapshot()
        print(json.dumps(data, ensure_ascii=True))
        return 0 if data["connected"] and data["model"] and data["fly"] == 139255 else 1
    try:
        host = DesktopHost()
    except OSError:
        if local_json(8085, "health").get("service") != "cardinal-desktop":
            raise
        if not args.serve:
            launch_window()
        return 0
    if not args.serve:
        launch_window()
    with host:
        host.timeout = 4
        while (
            args.serve
            or time.monotonic() - host.last_seen < 300
            or host.action["busy"]
            or host.discord.status()["running"]
            or local_json(8084, "health")
        ):
            host.handle_request()
    return 0


if __name__ == "__main__":
    sys.exit(main())
