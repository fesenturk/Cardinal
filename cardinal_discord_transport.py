"""Manager-owned WireGuard session and scoped HTTPS transport for the Discord bot."""

import base64
import ctypes
from ctypes import wintypes
from http.client import HTTPSConnection, HTTPException
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import ssl
import subprocess
import threading
import tempfile
import time
from urllib.parse import urlsplit
from cardinal_discord_synapses import SYNAPSE_FILENAME


class DiscordUnavailable(ValueError):
    retryable = True


class TunnelLease:
    def __init__(self, owner, session, service):
        self.owner, self.session = owner, session
        self.ready = session["ready"][service].copy()
        self.lost = session["lost"]

    def close(self):
        with self.owner.lock:
            if self.session is not None:
                self.owner.release(self.session)
                self.session = None


def _valid_relays(row):
    ports, tokens = set(), set()
    if not isinstance(row, dict) or row.get("phase") != "ready":
        return False
    for service in ("talon", "discord"):
        event = row.get(service)
        if not isinstance(event, dict) or event.get("phase") != "ready":
            return False
        token = event.get("proxy_token")
        if (
            not isinstance(token, str)
            or not re.fullmatch("[a-f0-9]{64}", token)
            or token in tokens
        ):
            return False
        tokens.add(token)
        if service == "discord" and event.get("game_port") != 0:
            return False
        for key in (
            ("proxy_port", "game_port") if service == "talon" else ("proxy_port",)
        ):
            port = event.get(key)
            if type(port) is not int or not 0 < port < 65536 or port in ports:
                return False
            ports.add(port)
    return True


class ManagerTunnel:
    """Both services share one WireGuard peer and have different local capabilities."""

    def __init__(self, root, local=None):
        self.local = (
            Path(
                local or os.environ.get("LOCALAPPDATA") or Path.home() / ".local/share"
            )
            / "Cardinal"
        )
        self.executable = (
            Path(root)
            / "artifacts/cardinal-minecraft/talon-tunnel/cardinal-talon-tunnel.exe"
        )
        self.profile = self.local / "Network/proton.conf"
        self.lock = threading.RLock()
        self.session = None

    def _start(self):
        if not self.profile.is_file() or not self.executable.is_file():
            raise ValueError(
                "The Cardinal tunnel requires its client and local Proton profile."
            )
        env = {k: v for k, v in os.environ.items() if k.upper() != "DISCORD_BOT_TOKEN"}
        child = subprocess.Popen(
            [str(self.executable)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        result = queue.Queue(maxsize=1)
        lost = threading.Event()

        def supervise():
            try:
                result.put(child.stdout.readline(4096))
                child.wait()
            finally:
                lost.set()
                child.stdout.close()

        threading.Thread(target=supervise, daemon=True, name="Cardinal tunnel").start()
        try:
            child.stdin.write(
                json.dumps(
                    {"purpose": "manager", "profile": str(self.profile)}
                ).encode()
                + b"\n"
            )
            child.stdin.flush()
            row = json.loads(result.get(timeout=12))
            if not _valid_relays(row) or child.poll() is not None:
                raise ValueError("Invalid relay information")
        except (OSError, ValueError, queue.Empty):
            self._terminate(child)
            raise DiscordUnavailable(
                "Cardinal’s private tunnel could not start. Check the local profile and client."
            ) from None
        return {"child": child, "ready": row, "lost": lost, "users": 0}

    @staticmethod
    def _terminate(child):
        try:
            child.stdin.close()
        except OSError:
            pass
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

    def acquire(self, service):
        if service not in ("discord", "talon"):
            raise ValueError("Unknown private service.")
        with self.lock:
            if self.session is None or self.session["child"].poll() is not None:
                if self.session:
                    self._terminate(self.session["child"])
                self.session = self._start()
            self.session["users"] += 1
            return TunnelLease(self, self.session, service)

    def release(self, session):
        session["users"] -= 1
        if session is self.session and session["users"] == 0:
            self.close()

    def close(self):
        with self.lock:
            if self.session is not None:
                old, self.session = self.session, None
                old["lost"].set()
                self._terminate(old["child"])


class DiscordHTTPError(Exception):
    def __init__(self, status, retry_after=0):
        super().__init__(f"Discord returned HTTP {status}.")
        self.status, self.retry_after = status, retry_after


_ID = r"[1-9][0-9]{0,19}"
_GET = re.compile(
    rf"/(?:gateway(?:/bot)?|applications/@me|applications/{_ID}/commands|users/@me|users/@me/guilds\?limit=200(?:&after={_ID})?"
    rf"|guilds/{_ID}/(?:roles|channels|members/{_ID}|messages/search\?channel_id={_ID}&max_id={_ID}&limit=10&content=[A-Za-z0-9_.~%\-]{{1,1152}})"
    rf"|channels/{_ID}(?:/messages(?:\?limit=(?:1|12|100&(?:before|around)={_ID})|/{_ID}))?)"
)
_POST = re.compile(rf"/channels/{_ID}/messages")
_TYPING = re.compile(rf"/channels/{_ID}/typing")
_COMMANDS = re.compile(rf"/applications/{_ID}/commands")
_INTERACTION_TOKEN = r"[A-Za-z0-9_-][A-Za-z0-9._~-]{0,510}={0,2}"
_CALLBACK = re.compile(rf"/interactions/{_ID}/{_INTERACTION_TOKEN}/callback")
_ORIGINAL = re.compile(rf"/webhooks/{_ID}/{_INTERACTION_TOKEN}/messages/@original")


class DiscordTransport:
    def __init__(self, lease, token):
        self.lease, self.token = lease, token
        self.tls = ssl.create_default_context()
        self._lock = threading.Lock()
        self._idle = []
        self._closed = False

    def close(self):
        with self._lock:
            self._closed = True
            for conn, _ in self._idle:
                conn.close()
            self._idle.clear()
        self.lease.close()
        self.token = None

    def _connection(self, *, fresh=False):
        with self._lock:
            if self._closed or self.lease.lost.is_set() or self.lease.session is None:
                raise DiscordUnavailable("The private Discord connection is closed.")
            while self._idle and not fresh:
                conn, used = self._idle.pop()
                if time.monotonic() - used < 15:
                    return conn, True
                conn.close()
            relay = self.lease.ready
            auth = base64.b64encode(
                ("cardinal:" + relay["proxy_token"]).encode()
            ).decode()
            conn = HTTPSConnection(
                "127.0.0.1", relay["proxy_port"], timeout=18, context=self.tls
            )
            conn.set_tunnel(
                "discord.com", 443, headers={"Proxy-Authorization": "Basic " + auth}
            )
            return conn, False

    def _exchange(self, method, path, payload, headers):
        for attempt in range(2):
            conn, reused = self._connection(fresh=bool(attempt))
            try:
                conn.request(method, "/api/v10" + path, payload, headers)
                response = conn.getresponse()
                raw = response.read(4 * 1024 * 1024 + 1)
                if len(raw) > 4 * 1024 * 1024:
                    raise ValueError("Discord returned too much data.")
                with self._lock:
                    if (
                        not self._closed
                        and not self.lease.lost.is_set()
                        and not response.will_close
                        and 200 <= response.status < 300
                        and len(self._idle) < 3
                    ):
                        self._idle.append((conn, time.monotonic()))
                        conn = None
                return response, raw
            except (OSError, HTTPException):
                # A peer may close an idle keep-alive socket. Replay only a read.
                if method != "GET" or not reused or attempt:
                    raise
            finally:
                if conn is not None:
                    conn.close()

    def request(
        self, method, path, body=None, *, synapse_png=None, current_app_flags=None
    ):
        if self.lease.lost.is_set() or self.lease.session is None:
            raise DiscordUnavailable("The private Discord connection is closed.")
        original = method == "PATCH" and _ORIGINAL.fullmatch(path)
        callback = method == "POST" and _CALLBACK.fullmatch(path)
        message_endpoint = original or (method == "POST" and _POST.fullmatch(path))
        config = (
            method == "PATCH"
            and path == "/applications/@me"
            and isinstance(body, dict)
            and set(body) == {"integration_types_config"}
        )
        content_grant = (
            method == "PATCH"
            and path == "/applications/@me"
            and type(current_app_flags) is int
            and current_app_flags >= 0
            and body == {"flags": current_app_flags | (1 << 19)}
        )
        if not (
            (method == "GET" and _GET.fullmatch(path) and body is None)
            or (
                (
                    message_endpoint
                    or callback
                    or config
                    or content_grant
                    or (method == "POST" and _COMMANDS.fullmatch(path))
                )
                and isinstance(body, dict)
            )
            or (method == "POST" and _TYPING.fullmatch(path) and body is None)
        ):
            raise ValueError("Unsupported Discord operation.")
        if path != "/gateway" and not self.token:
            raise ValueError("Connect a bot token in the Discord tab first.")
        if synapse_png is not None and (
            not message_endpoint
            or not isinstance(synapse_png, bytes)
            or len(synapse_png) > 1024 * 1024
            or not synapse_png.startswith(b"\x89PNG\r\n\x1a\n")
        ):
            raise ValueError("Invalid synapse image attachment.")
        headers = {
            "Host": "discord.com",
            "User-Agent": "DiscordBot (https://discord.com/developers, 1.0)",
            "Accept": "application/json",
        }
        if self.token and path != "/gateway" and not (original or callback):
            headers["Authorization"] = "Bot " + self.token
        payload = None
        if body is not None:
            message = (
                {**body, "allowed_mentions": {"parse": [], "replied_user": False}}
                if message_endpoint
                else dict(body)
            )
            if synapse_png is None:
                payload = json.dumps(message).encode()
                headers["Content-Type"] = "application/json"
            else:
                message["attachments"] = [
                    {
                        "id": 0,
                        "filename": SYNAPSE_FILENAME,
                        "description": "Measured recurrent synaptic currents during this reply.",
                    }
                ]
                boundary = "Cardinal" + secrets.token_hex(20)
                payload = b"".join(
                    [
                        f'--{boundary}\r\nContent-Disposition: form-data; name="payload_json"\r\n'.encode(),
                        b"Content-Type: application/json\r\n\r\n",
                        json.dumps(message).encode(),
                        f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="files[0]"; filename="{SYNAPSE_FILENAME}"\r\n'.encode(),
                        b"Content-Type: image/png\r\n\r\n",
                        synapse_png,
                        f"\r\n--{boundary}--\r\n".encode(),
                    ]
                )
                headers["Content-Type"] = "multipart/form-data; boundary=" + boundary
        try:
            response, raw = self._exchange(method, path, payload, headers)
            if not 200 <= response.status < 300:
                delay = 0
                if response.status == 429:
                    try:
                        delay = float(
                            json.loads(raw).get(
                                "retry_after", response.getheader("Retry-After", "1")
                            )
                        )
                    except (ValueError, KeyError, TypeError, AttributeError):
                        delay = 1
                    if not math.isfinite(delay) or delay <= 0:
                        delay = 1
                raise DiscordHTTPError(response.status, delay)
            return json.loads(raw) if raw else None
        except (OSError, HTTPException, UnicodeError, json.JSONDecodeError):
            raise DiscordUnavailable(
                "Discord could not be reached through Cardinal’s private tunnel."
            ) from None


class DiscordTransportFactory:
    def __init__(self, tunnel):
        self.tunnel = tunnel
        self.token_file = tunnel.local / "Discord/bot-token.txt"
        self.protected_file = self.token_file.with_suffix(".dpapi")

    def components(self):
        return {
            "profile": self.tunnel.profile.is_file(),
            "client": self.tunnel.executable.is_file(),
            "token": self.protected_file.is_file()
            or bool(os.environ.get("DISCORD_BOT_TOKEN"))
            or self.token_file.is_file(),
        }

    def __call__(self):
        if self.protected_file.is_file():
            try:
                token = _windows_protect(
                    self.protected_file.read_bytes(), decrypt=True
                ).decode("ascii")
            except (OSError, ValueError):
                raise ValueError(
                    "Windows could not unlock the saved bot token. Save a fresh token in the Manager."
                ) from None
        else:
            token = os.environ.get("DISCORD_BOT_TOKEN")
        if not token:
            try:
                with self.token_file.open(encoding="utf-8-sig") as source:
                    token = source.read(515)
            except (OSError, UnicodeError):
                raise ValueError(
                    "Add the bot token shown in the Discord setup instructions."
                ) from None
        return self._client(token)

    def _client(self, token):
        if not isinstance(token, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]{20,512}", token.strip()
        ):
            raise ValueError("Check the bot token from the Discord Developer Portal.")
        return DiscordTransport(self.tunnel.acquire("discord"), token.strip())

    def save_token(self, token):
        client = self._client(token)
        try:
            user = client.request("GET", "/users/@me")
            if not isinstance(user, dict) or user.get("bot") is not True:
                raise ValueError(
                    "Select the bot token on the Bot page of your Discord application."
                )
        except DiscordHTTPError as error:
            if error.status == 401:
                raise ValueError("Discord rejected that bot token.") from None
            raise ValueError(
                f"Discord could not verify the bot (HTTP {error.status})."
            ) from None
        finally:
            client.close()
        protected = _windows_protect(token.strip().encode("ascii"))
        self.protected_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.protected_file.parent, delete=False
        ) as tmp:
            pending = Path(tmp.name)
        try:
            pending.write_bytes(protected)
            pending.replace(self.protected_file)
        finally:
            pending.unlink(missing_ok=True)

    def probe(self):
        api = DiscordTransport(self.tunnel.acquire("discord"), None)
        try:
            data = api.request("GET", "/gateway")
            if not isinstance(data, dict) or not isinstance(data.get("url"), str):
                return False
            endpoint = urlsplit(data["url"])
            return endpoint.scheme == "wss" and endpoint.netloc.lower() in (
                "gateway.discord.gg",
                "gateway.discord.gg:443",
            )
        finally:
            api.close()


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def _windows_protect(value, *, decrypt=False):
    if os.name != "nt":
        raise ValueError("Saving a bot token in the Manager requires Windows.")
    source = (ctypes.c_ubyte * len(value)).from_buffer_copy(value)
    data, result = _Blob(len(source), source), _Blob()
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    local_free = ctypes.WinDLL("kernel32", use_last_error=True).LocalFree
    local_free.argtypes, local_free.restype = [ctypes.c_void_p], ctypes.c_void_p
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    fn.argtypes = [
        ctypes.POINTER(_Blob),
        ctypes.c_void_p,
        ctypes.POINTER(_Blob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_Blob),
    ]
    fn.restype = wintypes.BOOL
    try:
        if not fn(ctypes.byref(data), None, None, None, None, 1, ctypes.byref(result)):
            raise OSError(
                "Windows could not access its user credential protection service."
            )
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.memset(source, 0, len(value))
        if result.data:
            ctypes.memset(result.data, 0, result.size)
            local_free(result.data)
