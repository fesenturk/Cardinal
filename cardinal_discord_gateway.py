"""Discord bot presence through the manager-owned, Discord-only tunnel."""

import base64
from collections import OrderedDict
import hashlib
from http.client import HTTPConnection
import json
import logging
import math
from pathlib import Path
import platform
import random
import re
import sys
import threading
import time
from urllib.parse import urlsplit

# Discord Gateway intents for guild messages and incoming direct messages.
# Mentions, replies and message IDs are available without the privileged content intent.
MESSAGE_EVENTS = (1 << 9) | (1 << 12)
MESSAGE_CONTENT = 1 << 15


class GatewayError(ValueError):
    """A sanitized, user-visible gateway error."""


class GatewayUnavailable(GatewayError):
    retryable = True


def gateway_host(url):
    if not isinstance(url, str) or not url.isascii():
        raise GatewayError("Discord returned an invalid Gateway address.")
    address = urlsplit(url)
    host = address.hostname or ""
    if (
        address.scheme != "wss"
        or address.netloc.lower() not in (host, host + ":443")
        or address.path not in ("", "/")
        or address.query
        or address.fragment
        or len(host.split(".")[0]) > 63
        or not re.fullmatch(r"gateway(?:-[a-z0-9]+)*\.discord\.gg", host)
    ):
        raise GatewayError("Discord returned an invalid Gateway address.")
    return host


def _ws_connect(*args, **kwargs):
    # Desktop Python and the project ML environment can be separate installations.
    vendor = str(Path(__file__).resolve().parent / ".python-deps")
    if vendor not in sys.path:
        sys.path.append(vendor)
    try:
        from websockets.sync.client import connect
    except ImportError:
        raise GatewayError(
            "Install the Discord WebSocket dependency from requirements.txt."
        ) from None
    return connect(*args, **kwargs)


def _dial(api, address):
    host = gateway_host(address)
    lease = api.lease
    if lease.lost.is_set() or lease.session is None:
        raise GatewayUnavailable("The private Discord tunnel closed.")
    relay = lease.ready
    wire = HTTPConnection("127.0.0.1", relay["proxy_port"], timeout=8)
    auth = base64.b64encode(("cardinal:" + relay["proxy_token"]).encode()).decode()
    wire.set_tunnel(host, 443, headers={"Proxy-Authorization": "Basic " + auth})
    try:
        wire.connect()
        # The WebSocket library performs TLS with the real Gateway hostname
        # and refuses redirects when given an already connected socket.
        logger = logging.Logger("cardinal.discord.gateway", logging.CRITICAL + 1)
        logger.propagate = False
        ws = _ws_connect(
            "wss://" + host + "/?v=10&encoding=json",
            sock=wire.sock,
            proxy=None,
            ssl=api.tls,
            server_hostname=host,
            open_timeout=8,
            close_timeout=1,
            compression=None,
            ping_interval=None,
            max_size=1024 * 1024,
            max_queue=8,
            logger=logger,
            legacy=True,
        )
        wire.sock = None
        return ws
    finally:
        wire.close()


class _Retry(Exception):
    pass


class DiscordGateway:
    _identify_lock = threading.Lock()
    _identify_times = {}

    def __init__(self, api, on_state, *, dial=_dial):
        self.api, self.on_state, self.dial = api, on_state, dial
        self.stop = threading.Event()
        self.started = threading.Event()
        self.lock = threading.Lock()
        self.thread = self.ws = None
        self.online = self.failed = False
        self.message_content = False
        self.retryable = False
        self.user_id = self.error = ""
        self.session_id = self.resume_url = None
        self.sequence = None
        self.activity = threading.Condition()
        self.watched = frozenset()
        self.incoming = OrderedDict()
        self.ambient = OrderedDict()
        self.received_ids = OrderedDict()
        self.own_messages = OrderedDict()
        self.on_command = None

    def set_command_handler(self, handler):
        self.on_command = handler

    def watch_channels(self, ids):
        with self.activity:
            self.watched = frozenset(ids)
            for queue in (self.incoming, self.ambient):
                for key, event in list(queue.items()):
                    if event["guild_id"] and event["channel_id"] not in self.watched:
                        del queue[key]

    @staticmethod
    def _bounded(mapping, key, value, limit):
        mapping[key] = value
        mapping.move_to_end(key)
        if len(mapping) > limit:
            mapping.popitem(last=False)

    def remember_own(self, channel, message):
        with self.activity:
            self._bounded(self.own_messages, (channel, message), True, 1024)

    def _message_event(self, row):
        if not self.user_id or not isinstance(row, dict):
            return
        channel, message, guild = (
            row.get("channel_id"),
            row.get("id"),
            row.get("guild_id", ""),
        )
        author = row.get("author") or {}
        sender = author.get("id")
        if not all(
            isinstance(v, str) and v.isascii() and v.isdigit()
            for v in (channel, message, sender)
        ) or not isinstance(guild, str):
            return
        with self.activity:
            if (guild and channel not in self.watched) or row.get("type", 0) not in (
                0,
                19,
            ):
                return
            if sender == self.user_id:
                self._bounded(self.own_messages, (channel, message), True, 1024)
                return
            if (
                author.get("bot")
                or row.get("webhook_id")
                or message in self.received_ids
            ):
                return
            self._bounded(self.received_ids, message, True, 2048)
            ref = row.get("message_reference") or {}
            ref_id = ref.get("message_id", "")
            ref_sender = (
                (row.get("referenced_message") or {}).get("author") or {}
            ).get("id")
            if not guild:
                kind = "dm"
            elif any(m.get("id") == self.user_id for m in row.get("mentions") or []):
                kind = "mention"
            elif (
                row.get("type") == 19
                and ref.get("channel_id", channel) == channel
                and ref_id
                and (
                    ref_sender == self.user_id or (channel, ref_id) in self.own_messages
                )
            ):
                kind = "reply"
            elif (
                row.get("type") == 19
                and ref.get("channel_id", channel) == channel
                and ref_id
                and not ref_sender
            ):
                kind = "reference"
            else:
                kind = "chat"
            event = dict(
                kind=kind,
                guild_id=guild,
                channel_id=channel,
                message_id=message,
                author_id=sender,
                reference_id=ref_id,
                received_at=time.monotonic(),
            )
            if kind == "chat":
                self._bounded(self.ambient, channel, event, 256)
            else:
                # Burst messages by one participant form a turn. Keep other participants'
                # addressed questions, even in the same room.
                self._bounded(
                    self.incoming, (channel, sender, kind == "reference"), event, 1024
                )
            self.activity.notify_all()

    def next_activity(self, direct_only=False, *, ambient_only=False):
        with self.activity:
            if self.incoming and not ambient_only:
                return self.incoming.popitem(last=False)[1]
            if self.ambient and not direct_only:
                return self.ambient.popitem(last=False)[1]
        return None

    def wait_activity(self, cancel, seconds, direct_only=False, *, ambient_only=False):
        with self.activity:
            self.activity.wait_for(
                lambda: (
                    self.stop.is_set()
                    or cancel.is_set()
                    or (self.incoming and not ambient_only)
                    or (self.ambient and not direct_only)
                ),
                timeout=seconds,
            )

    def start(self):
        with self.lock:
            if self.thread is not None or self.stop.is_set():
                raise GatewayError(
                    "This Discord Gateway session has already started or closed."
                )
            self.thread = threading.Thread(
                target=self._run, name="Cardinal Discord presence", daemon=True
            )
            self.thread.start()
        if not self.started.wait(45):
            self.close()
            raise GatewayUnavailable(
                "Discord did not confirm the bot's online presence in time."
            )
        if not self.online:
            error = GatewayUnavailable if self.retryable else GatewayError
            raise error(
                self.error
                or "The Discord Gateway connection closed before it was ready."
            )

    def close(self):
        with self.lock:
            self.stop.set()
            self.online = False
            ws, thread = self.ws, self.thread
        self.started.set()
        with self.activity:
            self.activity.notify_all()
        if ws is not None:
            ws.close(code=1000)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)

    def _update(self, phase, detail=""):
        self.online = phase == "ready" and not self.stop.is_set()
        self.failed = phase == "error"
        self.error = detail if self.failed else ""
        self.on_state(phase, detail)
        if self.online or self.failed:
            self.started.set()

    def _alive(self):
        if self.stop.is_set():
            return False
        if self.api.lease.lost.is_set() or self.api.lease.session is None:
            raise GatewayUnavailable("The private Discord tunnel closed.")
        return True

    def _reserve_identify(self):
        # Discord permits one Identify per five seconds per concurrency bucket.
        key = hashlib.sha256(self.api.token.encode()).digest()
        while self._alive():
            with self._identify_lock:
                now = time.monotonic()
                expired = [
                    k for k, until in self._identify_times.items() if until <= now
                ]
                for k in expired:
                    del self._identify_times[k]
                delay = self._identify_times.get(key, 0.0) - now
                if delay <= 0:
                    self._identify_times[key] = now + 6
                    return True
            self.stop.wait(min(delay, 1))
        return False

    def _address(self):
        if self.session_id:
            return self.resume_url
        info = self.api.request("GET", "/gateway/bot")
        if info.get("shards", 1) > 1:
            raise GatewayError("Discord requires multiple shards for this bot.")
        limit = info.get("session_start_limit") or {}
        if type(limit.get("remaining")) is not int or limit["remaining"] <= 0:
            raise GatewayError(
                "Discord has no new Gateway sessions available for this bot."
            )
        gateway_host(info.get("url"))
        return info["url"]

    def _run(self):
        failures = 0
        try:
            self._update("connecting")
            while self._alive():
                connected_at = time.monotonic()
                ws = None
                try:
                    address = self._address()
                    if not self._alive():
                        break
                    ws = self.dial(self.api, address)
                    with self.lock:
                        self.ws = ws
                    if self._alive():
                        self._session(ws)
                except GatewayError:
                    raise
                except Exception as exc:
                    if self.stop.is_set():
                        break
                    status = getattr(exc, "status", None)
                    code = getattr(getattr(exc, "rcvd", None), "code", None)
                    if code == 4014 and self.message_content:
                        # The Portal grant may have changed since application discovery.
                        self.message_content = False
                        self.session_id = self.resume_url = self.sequence = None
                    elif status in (401, 403) or code in (
                        4004,
                        4010,
                        4011,
                        4012,
                        4013,
                        4014,
                    ):
                        raise GatewayError(
                            "Discord rejected the Gateway login or requested intents."
                        ) from None
                    if code in (4007, 4009):
                        self.session_id = self.resume_url = self.sequence = None
                    failures = (
                        1
                        if self.online and time.monotonic() - connected_at > 60
                        else failures + 1
                    )
                    if failures >= 5:
                        raise GatewayUnavailable(
                            "Discord Gateway reconnect attempts were exhausted."
                        ) from None
                    self._update("reconnecting", "Waiting to reconnect to Discord.")
                    delay = max(
                        random.uniform(1, 3) + min(30, 2 ** (failures - 1)),
                        float(getattr(exc, "retry_after", 0) or 0),
                    )
                finally:
                    with self.lock:
                        self.ws = None
                    if ws is not None:
                        ws.close(code=1000 if self.stop.is_set() else 4000)
                if not self.stop.is_set():
                    self.stop.wait(delay)
        except GatewayError as exc:
            if not self.stop.is_set():
                self.retryable = isinstance(exc, GatewayUnavailable)
                self._update("error", str(exc))
        except Exception:
            if not self.stop.is_set():
                self.retryable = True
                self._update("error", "The private Discord Gateway connection failed.")
        finally:
            if self.stop.is_set():
                self._update("stopped")
            self.started.set()

    def _session(self, ws):
        hello = json.loads(ws.recv(timeout=8))
        interval = (
            hello.get("d", {}).get("heartbeat_interval")
            if hello.get("op") == 10
            else None
        )
        if (
            type(interval) not in (int, float)
            or not math.isfinite(interval)
            or not 1000 <= interval <= 300000
        ):
            raise GatewayError("Discord sent an invalid Gateway heartbeat interval.")
        interval /= 1000
        next_beat = time.monotonic() + interval * random.random()
        if self.session_id:
            ws.send(
                json.dumps(
                    {
                        "op": 6,
                        "d": {
                            "token": self.api.token,
                            "session_id": self.session_id,
                            "seq": self.sequence,
                        },
                    }
                )
            )
        else:
            if not self._reserve_identify():
                return
            intents = MESSAGE_EVENTS | (MESSAGE_CONTENT if self.message_content else 0)
            ws.send(
                json.dumps(
                    {
                        "op": 2,
                        "d": {
                            "token": self.api.token,
                            "intents": intents,
                            "properties": {
                                "os": platform.system().lower(),
                                "browser": "Cardinal",
                                "device": "Cardinal",
                            },
                            "presence": {
                                "since": None,
                                "activities": [],
                                "status": "online",
                                "afk": False,
                            },
                        },
                    }
                )
            )
        awaiting_ack = False
        ready_by = time.monotonic() + 25
        while self._alive():
            now = time.monotonic()
            if not self.online and now >= ready_by:
                raise _Retry()
            if now >= next_beat:
                if awaiting_ack:
                    raise _Retry()
                ws.send(json.dumps({"op": 1, "d": self.sequence}))
                awaiting_ack = True
                next_beat = now + interval
            try:
                packet = json.loads(
                    ws.recv(timeout=min(1.0, max(0.001, next_beat - now)))
                )
            except TimeoutError:
                continue
            op = packet.get("op")
            if op == 11:
                awaiting_ack = False
            elif op == 1:
                ws.send(json.dumps({"op": 1, "d": self.sequence}))
                awaiting_ack = True
                next_beat = time.monotonic() + interval
            elif op == 7:
                raise _Retry()
            elif op == 9:
                if packet.get("d") is not True:
                    self.session_id = self.resume_url = self.sequence = None
                raise _Retry()
            elif op == 0:
                seq = packet.get("s")
                if type(seq) is int:
                    self.sequence = seq
                if packet.get("t") == "READY":
                    d = packet.get("d") or {}
                    user = d.get("user") or {}
                    if (
                        user.get("bot") is not True
                        or not isinstance(user.get("id"), str)
                        or not user["id"].isdigit()
                        or not d.get("session_id")
                        or type(seq) is not int
                        or (self.user_id and self.user_id != user["id"])
                    ):
                        raise GatewayError("Discord returned an invalid bot session.")
                    gateway_host(d.get("resume_gateway_url"))
                    self.session_id, self.resume_url = (
                        d["session_id"],
                        d["resume_gateway_url"],
                    )
                    self.user_id = user["id"]
                    self._update("ready")
                elif packet.get("t") == "RESUMED" and self.session_id and self.user_id:
                    self._update("ready")
                elif packet.get("t") == "MESSAGE_CREATE":
                    self._message_event(packet.get("d"))
                elif (
                    packet.get("t") == "INTERACTION_CREATE"
                    and self.on_command
                    and self.online
                ):
                    self.on_command(packet.get("d"))
