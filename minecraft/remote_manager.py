"""Manage the multiplayer client without passing account credentials through the desktop."""

import ipaddress
from collections import deque
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from urllib.parse import urlsplit


DEFAULTS = dict(address="127.0.0.1:25565", account="", companion="", chat_mode="social")
ROLEPLAY = json.loads(
    (Path(__file__).parent / "remote/roleplay_servers.json").read_text(encoding="utf8")
)
TALON_HOST = "talonworld.xyz"
TALON_PORT = 25888
TALON_ADDRESS = f"{TALON_HOST}:{TALON_PORT}"
NETWORK_BLOCK = "No separate network is configured for this destination. Choose Talon World or check a local server."


def loopback_probe_host(host):
    if host in ("localhost", "localhost."):
        return "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(NETWORK_BLOCK) from None
    if not address.is_loopback or (address.version == 6 and str(address) != "::1"):
        raise ValueError(NETWORK_BLOCK)
    return str(address)


def practice_state(lab, selection=None):
    directory = lab / "server/plugins/CardinalBridge"
    if selection is not None:
        if selection not in ("off", *ROLEPLAY):
            raise ValueError("Choose a mansion roleplay profile.")
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
            pending = Path(out.name)
            out.write(selection.encode("ascii"))
        try:
            pending.replace(directory / "roleplay.mode")
        finally:
            pending.unlink(missing_ok=True)

    def read(name, default):
        try:
            value = (directory / name).read_text(encoding="ascii").strip()
            return value if value in ("off", *ROLEPLAY) else default
        except (OSError, UnicodeError):
            return default

    return dict(
        requested=read("roleplay.mode", "off"), active=read("roleplay.active", None)
    )


def server_endpoint(address):
    address = str(address).strip()
    if (
        not address
        or len(address) > 255
        or any(c in address for c in "/?#@\\")
        or any(c.isspace() for c in address)
    ):
        raise ValueError(
            "Enter a Minecraft server address, optionally followed by its port."
        )
    target = urlsplit("//" + address)
    host = target.hostname
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if not host or not all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label, re.I)
            for label in host.split(".")
        ):
            raise ValueError("Invalid Minecraft server hostname.")
    port = target.port if target.port is not None else 25565
    if port < 1 or address.endswith(":"):
        raise ValueError("Enter a port from 1 to 65535.")
    return address, host, port


def settings(data):
    account, companion = (
        str(data.get(k, "")).strip() for k in ("account", "companion")
    )
    if not re.fullmatch(r"[A-Za-z0-9_]{1,16}", account):
        raise ValueError("Enter the resident's Java profile name.")
    if companion and (
        not re.fullmatch(r"[A-Za-z0-9_]{1,16}", companion)
        or account.casefold() == companion.casefold()
    ):
        raise ValueError("The companion must be a different Java profile.")
    address, host, port = server_endpoint(data.get("address", ""))
    chat_mode = data.get("chat_mode", DEFAULTS["chat_mode"])
    if chat_mode not in ("social", "replies", "companion"):
        raise ValueError("Choose a multiplayer conversation mode.")
    if chat_mode == "companion" and not companion:
        raise ValueError("Choose a companion for private companion mode.")
    prefs = dict(
        address=address, account=account, companion=companion, chat_mode=chat_mode
    )
    profile = data.get("roleplay_profile", "")
    if host == ROLEPLAY["lotc"]["host"] and port == 25565:
        if data.get("approved_roleplay_account", "").casefold() == account.casefold():
            prefs["approved_roleplay_account"] = account
        profile = "lotc"
    if profile:
        if profile not in ROLEPLAY:
            raise ValueError("Choose a supported roleplay chat format.")
        if chat_mode == "companion":
            raise ValueError(
                "A private companion conversation uses direct messages. Select standard Java chat for this mode."
            )
        prefs["roleplay_profile"] = profile
    return prefs, host, port


class RemoteConnection:
    def __init__(self, root, lab, shared_tunnel=None):
        self.program = root / "minecraft/remote/client.js"
        self.tunnel_client = (
            root / "artifacts/cardinal-minecraft/talon-tunnel/cardinal-talon-tunnel.exe"
        )
        self.shared_tunnel = shared_tunnel
        self.config = lab / "multiplayer.json"
        self.lock = threading.RLock()
        self.process = None
        self.state = {"phase": "disconnected"}
        self.chat_lines = deque(maxlen=200)
        self.chat_id = 0
        try:
            self.prefs = settings(json.loads(self.config.read_text(encoding="utf8")))[0]
        except (OSError, ValueError, TypeError):
            self.prefs = dict(DEFAULTS)

    def tunnel_components(self):
        local = os.getenv("LOCALAPPDATA")
        return {
            "client": self.tunnel_client.is_file(),
            "profile": bool(
                local and (Path(local) / "Cardinal/Network/proton.conf").is_file()
            ),
        }

    def status(self):
        with self.lock:
            directory = Path(
                os.getenv("LOCALAPPDATA") or Path.home() / ".local" / "share"
            )
            pin = (
                directory
                / "Cardinal"
                / "Microsoft"
                / self.prefs["account"].lower()
                / "bound-profile.json"
            )
            try:
                verified = json.loads(pin.read_text(encoding="utf8")).get("name")
            except (OSError, ValueError, AttributeError):
                verified = None
            parts = self.tunnel_components()
            return {
                "settings": dict(self.prefs),
                "busy": self.process is not None,
                "talon_tunnel": parts,
                "network_policy": "proton_talon"
                if all(parts.values())
                else "local_only",
                "linked_profile": verified,
                "chat_log": list(self.chat_lines),
                **self.state,
            }

    def record_chat(self, line):
        if not isinstance(line, dict) or line.get("channel") not in (
            "public",
            "looc",
            "ooc",
            "whisper",
            "server",
        ):
            return
        if (
            not isinstance(line.get("body"), str)
            or not line["body"].strip()
            or not isinstance(line.get("time"), int)
        ):
            return
        self.chat_id += 1
        self.chat_lines.append(
            dict(
                id=self.chat_id,
                time=line["time"],
                channel=line["channel"],
                author=str(line.get("author", ""))[:80],
                to=str(line.get("to", ""))[:80],
                body=line["body"][:1200],
            )
        )

    def run(self, action, data):
        with self.lock:
            if action in {"return_checkpoint", "visit_city", "tour_cities", "add_city"}:
                trip = self.state.get("journey") or {}
                if (
                    not self.process
                    or self.process.poll() is not None
                    or self.state.get("phase") != "connected"
                    or not trip
                ):
                    raise ValueError("Connect to a Lord of the Craft persona first.")
                command = {"action": action}
                if action == "tour_cities":
                    if type(data.get("enabled")) is not bool:
                        raise ValueError("Choose whether to tour cities.")
                    command["enabled"] = data["enabled"]
                elif action == "add_city":
                    name = str(data.get("name", "")).strip()
                    if (
                        not name
                        or len(name) > 60
                        or any(ord(ch) < 32 for ch in name)
                        or not all(
                            type(data.get(k)) is int and abs(data[k]) <= 30000000
                            for k in ("x", "z")
                        )
                    ):
                        raise ValueError(
                            "Enter a city name and two integer map coordinates."
                        )
                    command.update(name=name, x=data["x"], z=data["z"])
                elif data.get("id") is not None or action == "visit_city":
                    row = next(
                        (
                            r
                            for r in trip.get("destinations", [])
                            if r["id"] == data.get("id")
                        ),
                        None,
                    )
                    if not row or (
                        action == "return_checkpoint" and not row.get("verified")
                    ):
                        raise ValueError(
                            "Choose a listed destination with an available travel method."
                        )
                    command["id"] = row["id"]
                elif not (trip.get("checkpoint") or {}).get("verified"):
                    raise ValueError(
                        "Connect with a verified soulstone checkpoint first."
                    )
                self.process.stdin.write(
                    json.dumps(command, separators=(",", ":")) + "\n"
                )
                self.process.stdin.flush()
                return self.status()
            if action == "disconnect":
                if self.process and self.process.poll() is None:
                    self.state = {"phase": "disconnecting"}
                    try:
                        self.process.stdin.write('{"action":"stop"}\n')
                        self.process.stdin.flush()
                    except (BrokenPipeError, OSError):
                        pass  # The monitor will collect the worker and clear its status.
                return self.status()
            if action in {"read_help", "check_character"}:
                raise ValueError(NETWORK_BLOCK)
            if action not in {"save", "probe", "connect", "authenticate"}:
                raise ValueError("Unknown multiplayer control.")
            if self.process:
                raise ValueError("Disconnect or finish the current operation first.")
            if action == "save":
                self._save(settings(data)[0])
                self.state = {"phase": "saved"}
                return self.status()
            address, host, port = server_endpoint(data.get("address", ""))
            command = dict(action=action)
            prefs = None
            if address.casefold() == TALON_ADDRESS:
                parts = self.tunnel_components()
                if not parts["profile"]:
                    raise ValueError(
                        r"Save your Proton WireGuard export to %LOCALAPPDATA%\Cardinal\Network\proton.conf."
                    )
                if not parts["client"]:
                    raise ValueError("The dedicated Cardinal tunnel client is missing.")
                command.update(
                    transport="proton_talon",
                    address=TALON_ADDRESS,
                    host=TALON_HOST,
                    port=TALON_PORT,
                )
                if action != "probe":
                    prefs, _, _ = settings(
                        dict(data, address=TALON_ADDRESS, roleplay_profile="")
                    )
                    command.update(prefs, python=sys.executable)
            elif action == "probe":
                command.update(host=loopback_probe_host(host), port=port)
            else:
                raise ValueError(NETWORK_BLOCK)
            node = shutil.which("node") or shutil.which("node.exe")
            if (
                not node
                or not (self.program.parent / "node_modules/mineflayer").is_dir()
            ):
                raise ValueError(
                    "Install Node 22 or newer and run npm ci inside minecraft/remote."
                )
            if prefs is not None:
                self._save(prefs)
            env = os.environ.copy()
            env.pop("CARDINAL_DESKTOP_TALON", None)
            env.pop("DISCORD_BOT_TOKEN", None)
            lease = None
            child = None
            try:
                if (
                    command.get("transport") == "proton_talon"
                    and self.shared_tunnel is not None
                ):
                    lease = self.shared_tunnel.acquire("talon")
                    info = {
                        key: lease.ready[key]
                        for key in ("phase", "game_port", "proxy_port", "proxy_token")
                    }
                    env["CARDINAL_DESKTOP_TALON"] = json.dumps(info)
                child = subprocess.Popen(
                    [node, str(self.program)],
                    cwd=self.program.parent,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding="utf8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if lease and lease.lost.is_set():
                    raise ValueError("The private Talon tunnel closed during startup.")
                child.stdin.write(json.dumps(command) + "\n")
                child.stdin.flush()
                self.process = child
                self.state = {"phase": "checking"}
                if lease:
                    threading.Thread(
                        target=self._watch_tunnel, args=(child, lease), daemon=True
                    ).start()
                threading.Thread(
                    target=self._monitor, args=(child, lease), daemon=True
                ).start()
            except BaseException:
                self.process = None
                try:
                    if child is not None:
                        child.kill()
                        child.wait()
                        child.stdout.close()
                        child.stdin.close()
                finally:
                    if lease is not None:
                        lease.close()
                raise
            return self.status()

    def _save(self, prefs):
        self.config.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config.with_suffix(".tmp")
        tmp.write_text(json.dumps(prefs, ensure_ascii=False), encoding="utf8")
        tmp.replace(self.config)
        if any(
            prefs.get(k, "").casefold() != self.prefs.get(k, "").casefold()
            for k in ("address", "account")
        ):
            self.chat_lines.clear()
        self.prefs = prefs

    def _watch_tunnel(self, child, lease):
        while not lease.lost.wait(0.25):
            if child.poll() is not None:
                return
        with self.lock:
            if self.process is not child or child.poll() is not None:
                return
            try:
                child.stdin.write('{"action":"stop"}\n')
                child.stdin.flush()
            except (ValueError, OSError):
                pass
        try:
            child.wait(timeout=9)
        except subprocess.TimeoutExpired:
            child.kill()

    def _monitor(self, child, lease=None):
        try:
            for line in child.stdout:
                if not line.startswith("CARDINAL "):
                    continue
                try:
                    row = json.loads(line[9:])
                except ValueError:
                    continue
                with self.lock:
                    if (
                        self.process is not child
                        or self.state.get("phase") == "disconnecting"
                    ):
                        continue
                    if "chat_line" in row:
                        self.record_chat(row["chat_line"])
                    fields = {
                        k: row[k]
                        for k in (
                            "phase",
                            "code",
                            "expires",
                            "profile",
                            "resident",
                            "version",
                            "persona",
                            "delivered",
                            "channel",
                            "speech_kind",
                            "listener",
                            "message",
                            "steps",
                            "distance",
                            "motor",
                            "received",
                            "last_line",
                            "echo_format",
                            "delivery_issue",
                            "eyesight",
                            "journey",
                        )
                        if k in row
                    }
                    if fields.get("phase") == self.state.get("phase"):
                        self.state.update(fields)
                    else:
                        self.state = fields
        finally:
            try:
                code = child.wait()
                tunnel_lost = lease is not None and lease.lost.is_set()
                child.stdout.close()
                child.stdin.close()
            finally:
                if lease is not None:
                    lease.close()
            with self.lock:
                if self.process is child:
                    self.process = None
                    if tunnel_lost and self.state.get("phase") != "disconnecting":
                        self.state = {
                            "phase": "error",
                            "message": "The private Talon connection closed.",
                        }
                    elif self.state.get("phase") not in {
                        "error",
                        "signed_in",
                        "reachable",
                        "help_read",
                        "character_checked",
                    }:
                        self.state = (
                            {
                                "phase": "error",
                                "message": "The multiplayer client exited unexpectedly.",
                            }
                            if code and self.state.get("phase") != "disconnecting"
                            else {"phase": "disconnected"}
                        )
