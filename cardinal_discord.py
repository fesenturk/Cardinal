"""Discord bot sessions and locally reviewed drafts in Cardinal Manager."""

import copy
import hashlib
import json
import logging
import re
from difflib import SequenceMatcher
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID
from cardinal_discord_synapses import SYNAPSE_FILENAME, render_reply_activity
from cardinal_motor_output import speech_only, text_with_axes
from cardinal_speech_text import repeated_answer


TEXT_PERMISSIONS = (1 << 10) | (1 << 11) | (1 << 16)
DEFAULTS = {
    "mode": "fixed",
    "guild_id": "",
    "channel_id": "",
    "allowed": {},
    "opener_channel_id": "",
    "share_signal_graph": False,
}
DISCORD_EPOCH = 1420070400
LIVE_TURN_SECONDS = 180
CONVERSATION_SECONDS = 15 * 60
ACTIVE_ROOM_SECONDS = 30 * 60
OPENER_INTERVAL = 2 * 60
ROTATE_OPENERS = "rotate"
TYPING_INTERVAL = 8
TYPING_LIMIT = 120
IMAGINATION_RENEW_SECONDS = 60
ROOM_SURVEY_SECONDS = 6
SPEECH_ARCHIVE_LIMIT = 12
SPEECH_ARCHIVE_BYTES = 2 * 1024 * 1024


def snowflake(value):
    return (
        isinstance(value, str)
        and 0 < len(value) <= 20
        and value.isascii()
        and value.isdecimal()
        and 0 < int(value) < 2**64
        and value[0] != "0"
    )


def message_time(message_id):
    return (
        DISCORD_EPOCH + (int(message_id) >> 22) / 1000 if snowflake(message_id) else 0
    )


def roaming_room(roster, offered, wall):
    """Give each quiet guild a turn and prefer its least recently offered room."""
    guild_last = {}
    for room in roster.values():
        guild = room["guild_id"]
        guild_last[guild] = max(
            guild_last.get(guild, 0.0), offered.get(room["id"], 0.0)
        )
    eligible = [
        r
        for r in roster.values()
        if wall - message_time(str(r["last_active"])) >= OPENER_INTERVAL
    ]
    if not eligible:
        return ""
    return min(
        eligible,
        key=lambda r: (
            guild_last[r["guild_id"]],
            offered.get(r["id"], 0.0),
            -r["last_active"],
            int(r["id"]),
        ),
    )["id"]


def ambient_fingerprint(text):
    # Retain the order for near-duplicate detection without storing channel transcripts.
    words = re.findall(r"[\w']+", speech_only(text).replace("’", "'").casefold())
    return [hashlib.blake2s(w.encode(), digest_size=8).hexdigest() for w in words[:320]]


def reused_fingerprint(candidate, previous):
    if not candidate or candidate == previous:
        return True
    if min(len(candidate), len(previous)) < 4:
        return False
    matcher = SequenceMatcher(None, candidate, previous, autojunk=False)
    return matcher.quick_ratio() >= 0.78 and matcher.ratio() >= 0.78


def checked_speech_snapshots(rows):
    """Keep public generation measurements and rebuild links from verified guild IDs."""
    from cardinal_discord_model import clean_trace

    result = {}
    if not isinstance(rows, list):
        return []
    for row in rows[-SPEECH_ARCHIVE_LIMIT:]:
        if not isinstance(row, dict) or row.get("source") != "resident":
            continue
        message, channel, guild = (
            row.get(k) for k in ("message_id", "channel_id", "guild_id")
        )
        if not all(map(snowflake, (message, channel, guild))):
            continue
        trigger = row.get("trigger")
        if trigger not in ("automatic", "mention", "reply", "test", "command"):
            continue
        try:
            trace = clean_trace(row.get("trace"))
        except (TypeError, OverflowError, ValueError):
            continue
        if not trace:
            continue
        attachment = row.get("attachment")
        if (
            isinstance(attachment, dict)
            and attachment.get("filename") == SYNAPSE_FILENAME
            and snowflake(attachment.get("id"))
            and type(attachment.get("size")) is int
            and 0 < attachment["size"] <= 2**31
        ):
            attachment = {k: attachment[k] for k in ("id", "filename", "size")}
        else:
            attachment = None
        result[message] = {
            "message_id": message,
            "channel_id": channel,
            "guild_id": guild,
            "source": "resident",
            "trigger": trigger,
            "attachment": attachment,
            "url": f"https://discord.com/channels/{guild}/{channel}/{message}",
            "sent_at": datetime.fromtimestamp(
                message_time(message), timezone.utc
            ).isoformat(timespec="milliseconds"),
            "trace": trace,
        }
    return list(result.values())


def write_speech_archive(path, rows):
    path = Path(path)
    data = json.dumps(
        {"version": 1, "snapshots": checked_speech_snapshots(rows)},
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if len(data) > SPEECH_ARCHIVE_BYTES:
        raise ValueError("Reply snapshots exceed the archive limit.")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", delete=False
        ) as out:
            pending = Path(out.name)
            out.write(data)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def read_speech_archive(path):
    try:
        with path.open("rb") as source:
            data = source.read(SPEECH_ARCHIVE_BYTES + 1)
        if len(data) <= SPEECH_ARCHIVE_BYTES:
            archive = json.loads(data)
            if (
                isinstance(archive, dict)
                and type(archive.get("version")) is int
                and archive["version"] == 1
            ):
                return checked_speech_snapshots(archive.get("snapshots"))
    except FileNotFoundError:
        pass
    except (OSError, ValueError, RecursionError):
        logging.getLogger(__name__).warning(
            "Could not read the local Discord reply snapshots."
        )
    return []


def live_turn(message_id, joined_at, now):
    created = message_time(message_id)
    # Discord timestamps have millisecond precision; a pre-subscription message never starts a direct turn.
    watermark = int(joined_at * 1000) / 1000
    return max(watermark, now - LIVE_TURN_SECONDS) <= created <= now + 5


def checked_settings(raw):
    if not isinstance(raw, dict) or raw.get("mode") not in ("fixed", "server", "roam"):
        raise ValueError("Select a Discord mode.")
    settings = {
        "mode": raw["mode"],
        "guild_id": raw.get("guild_id", ""),
        "channel_id": raw.get("channel_id", ""),
        "allowed": {},
        "opener_channel_id": raw.get("opener_channel_id", ""),
        "share_signal_graph": raw.get("share_signal_graph", False),
    }
    if type(settings["share_signal_graph"]) is not bool:
        raise ValueError("Select whether to share speech graphs.")
    for value in (settings["guild_id"], settings["channel_id"]):
        if value != "" and not snowflake(value):
            raise ValueError("Invalid server or channel.")
    allowed = raw.get("allowed", {})
    if not isinstance(allowed, dict):
        raise ValueError("Invalid channel selection.")
    for guild, channels in allowed.items():
        if (
            not snowflake(guild)
            or not isinstance(channels, list)
            or not all(map(snowflake, channels))
        ):
            raise ValueError("Invalid server or channel selection.")
        if channels:
            settings["allowed"][guild] = list(dict.fromkeys(channels))
    opener = settings["opener_channel_id"]
    rotating = (
        opener == ROTATE_OPENERS
        and settings["mode"] != "fixed"
        and bool(routes(settings))
    )
    if (
        opener != ""
        and not rotating
        and (
            not snowflake(opener)
            or not any(opener in ids for ids in routes(settings).values())
        )
    ):
        raise ValueError(
            "Choose an opening channel from the enabled channels for this mode."
        )
    return settings


def routes(settings):
    guild, channel = settings["guild_id"], settings["channel_id"]
    if settings["mode"] == "fixed":
        return {guild: [channel]} if guild and channel else {}
    if settings["mode"] == "server":
        selected = settings["allowed"].get(guild, [])
        return {guild: selected} if selected else {}
    return settings["allowed"]


def writable_channels(guild, bot, roles, member, channels):
    memberships = set(member["roles"]) | {guild}
    base = 0
    for role in roles:
        if role["id"] in memberships:
            base |= int(role["permissions"])
    result = []
    for channel in channels:
        if channel.get("type") != 0 or channel.get("guild_id", guild) != guild:
            continue
        if not snowflake(channel.get("id")):
            continue
        permissions = base
        if not base & 8:
            denies, allows = [0, 0, 0], [0, 0, 0]
            for overwrite in channel.get("permission_overwrites", []):
                target, kind = overwrite["id"], overwrite["type"]
                group = None
                if kind == 0 and target == guild:
                    group = 0
                elif kind == 0 and target in memberships:
                    group = 1
                elif kind == 1 and target == bot:
                    group = 2
                if group is not None:
                    denies[group] |= int(overwrite["deny"])
                    allows[group] |= int(overwrite["allow"])
            for deny, allow in zip(denies, allows):
                permissions = (permissions & ~deny) | allow
            if permissions & TEXT_PERMISSIONS != TEXT_PERMISSIONS:
                continue
        latest = channel.get("last_message_id")
        result.append(
            {
                "id": channel["id"],
                "name": channel["name"],
                **(
                    {"topic": channel["topic"][:240]}
                    if isinstance(channel.get("topic"), str)
                    and channel["topic"].strip()
                    else {}
                ),
                "can_attach_files": bool(permissions & (8 | (1 << 15))),
                "last_active": int(latest) if snowflake(latest) else 0,
            }
        )
    return sorted(result, key=lambda row: (row["name"].casefold(), int(row["id"])))


def error_text(exc):
    if isinstance(exc, ValueError):
        return str(exc)
    status = getattr(exc, "status", None)
    if status == 401:
        return "Discord rejected the bot token. Update the credential and refresh."
    if status in (403, 404):
        return "Discord denied access. Refresh the servers and channel permissions."
    if status == 429:
        return "Discord requested a cooldown."
    return "The Discord tunnel or the local model is unavailable. Check the connection and model."


class DiscordResident:
    def __init__(self, lab, transport_factory, model, *, gateway_factory=None):
        self.path = Path(lab) / "discord-settings.json"
        self.transport_factory = transport_factory
        self.model = model
        self.gateway_factory = gateway_factory
        self.gateway = None
        self.presence, self.presence_message = "offline", ""
        self.test_requests, self.test_message = {}, None
        self.speech_archive = self.path.with_name("discord-reply-snapshots.json")
        self.speech_traces = read_speech_archive(self.speech_archive)
        self.lock = threading.RLock()
        self.control = threading.Lock()
        self.settings = copy.deepcopy(DEFAULTS)
        self.phase, self.message = "stopped", ""
        self.resume_on_launch = False
        self.reconnect_timer = None
        self.reconnect_attempts = 0
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self.settings = checked_settings(saved)
                self.resume_on_launch = saved.get("resume_on_launch") is True
            except (OSError, ValueError, UnicodeError):
                self.message = (
                    "Saved Discord selections could not be read. Select channels again."
                )
        self.bot, self.guilds, self.channels = None, [], {}
        self.cancel = None
        self.thread = None
        self.active_guild_id = self.active_channel_id = self.last_message = ""
        self.decision, self.last_direct, self.last_opening = "", None, None
        self.direct_jobs = {}
        self.discussion_counts = {}
        self.visited_rooms = set()
        self.direct_seen = {}
        self.command_lock = threading.Lock()
        self.command = {}
        self.ambient_references = {}
        self.typing_after = {}
        self.typing_backoff = 0.0
        self.typing_stops = set()
        self.seen = {}
        self.sent_in_room = {}
        self.sent_by_bot = {}
        self.live_since = time.time()
        self.opener_after = {}
        self.ambient_file = self.path.with_name("discord-ambient-fingerprints.json")
        self.ambient_history = []
        self.offered_at = {}
        if self.ambient_file.is_file():
            try:
                saved = json.loads(self.ambient_file.read_text(encoding="utf-8"))
                if not isinstance(saved, dict):
                    raise ValueError("Invalid automatic message history")
                self.offered_at = {
                    k: t
                    for k, t in saved.get("offers", {}).items()
                    if isinstance(k, str)
                    and len(k.split("/")) == 2
                    and all(map(snowflake, k.split("/")))
                    and type(t) in (float, int)
                    and 0 < t <= time.time() + 5
                }
                self.ambient_history = [
                    r
                    for r in saved.get("messages", [])[-32:]
                    if isinstance(r, dict)
                    and snowflake(r.get("bot"))
                    and snowflake(r.get("id"))
                    and isinstance(r.get("words"), list)
                    and len(r["words"]) <= 320
                    and all(
                        isinstance(w, str) and re.fullmatch(r"[0-9a-f]{16}", w)
                        for w in r["words"]
                    )
                ]
            except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
                logging.getLogger(__name__).warning(
                    "Could not restore automatic Discord message fingerprints."
                )
        self.opener_file = self.path.with_name("discord-openers.json")
        self.opener_marks = {}
        if self.opener_file.is_file():
            try:
                marks = json.loads(self.opener_file.read_text(encoding="utf-8"))
                if not isinstance(marks, dict):
                    raise ValueError("Invalid opener history.")
                self.opener_marks = {
                    k: v
                    for k, v in marks.items()
                    if isinstance(k, str)
                    and len(k.split("/")) == 2
                    and all(map(snowflake, k.split("/")))
                    and isinstance(v, str)
                    and (
                        v.removeprefix("pending:") == "0"
                        or snowflake(v.removeprefix("pending:"))
                    )
                }
            except (OSError, ValueError, UnicodeError):
                self.opener_marks = None

    def status(self):
        with self.lock:
            return copy.deepcopy(
                {
                    "running": self.cancel is not None
                    or self.reconnect_timer is not None,
                    "resume_on_launch": self.resume_on_launch,
                    "phase": self.phase,
                    "message": self.message,
                    "bot": self.bot,
                    "guilds": self.guilds,
                    "command": self.command,
                    "message_content_gateway": (
                        getattr(self.gateway, "message_content", None)
                        if self.presence == "online"
                        else None
                    ),
                    "channels": self.channels,
                    "settings": self.settings,
                    "active_guild_id": self.active_guild_id,
                    "active_channel_id": self.active_channel_id,
                    "visited_channels": len(self.visited_rooms),
                    "rest_verified": bool(self.bot),
                    "presence": self.presence,
                    "presence_message": self.presence_message,
                    "test_message": self.test_message,
                    "speech_traces": self.speech_traces,
                    "last_speech_trace": self.speech_traces[-1]
                    if self.speech_traces
                    else None,
                    "decision": self.decision,
                    "last_direct": self.last_direct,
                    "last_opening": self.last_opening,
                    "last_message": self.last_message,
                }
            )

    def connection_presence(self):
        with self.lock:
            return self.presence

    def _remember_ambient(self, bot, message_id, words):
        self.ambient_history.append({"bot": bot, "id": message_id, "words": words})
        del self.ambient_history[:-32]
        self._save_ambient()

    def _save_ambient(self):
        try:
            self.ambient_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.ambient_file.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {"messages": self.ambient_history, "offers": self.offered_at}
                ),
                encoding="utf-8",
            )
            temporary.replace(self.ambient_file)
        except OSError:
            logging.getLogger(__name__).warning(
                "Could not save automatic Discord message fingerprints."
            )

    @staticmethod
    def _discovery(api):
        user = api.request("GET", "/users/@me")
        if user.get("bot") is not True or not snowflake(user.get("id")):
            raise ValueError("Use a Discord bot token from the Developer Portal.")
        bot = {"id": user["id"], "name": user.get("global_name") or user["username"]}
        guilds, after = {}, ""
        while True:
            path = "/users/@me/guilds?limit=200" + ("&after=" + after if after else "")
            page = api.request("GET", path)
            for row in page:
                if snowflake(row.get("id")) and not row.get("unavailable"):
                    guilds[row["id"]] = {"id": row["id"], "name": row["name"]}
            if len(page) < 200:
                break
            cursor = page[-1].get("id")
            if not snowflake(cursor) or int(cursor) <= int(after or 0):
                raise ValueError("Discord returned an invalid server list cursor.")
            after = cursor
        return bot, list(guilds.values())

    @staticmethod
    def _channels(api, bot, guild):
        path = "/guilds/" + guild
        return writable_channels(
            guild,
            bot["id"],
            api.request("GET", path + "/roles"),
            api.request("GET", path + "/members/" + bot["id"]),
            api.request("GET", path + "/channels"),
        )

    @staticmethod
    def _scope(api, settings):
        selected = routes(settings)
        if not selected:
            raise ValueError("Select an allowed channel and save the settings first.")
        bot, guilds = DiscordResident._discovery(api)
        guild_names = {row["id"]: row["name"] for row in guilds}
        channels, roster = {}, {}
        roaming = settings["mode"] in ("server", "roam")
        for guild, selected_ids in selected.items():
            if guild not in guild_names:
                if roaming:
                    continue
                raise ValueError(
                    "A selected server is unavailable. Refresh and update the selection."
                )
            try:
                channels[guild] = DiscordResident._channels(api, bot, guild)
            except Exception as exc:
                if roaming and getattr(exc, "status", None) in (403, 404):
                    continue
                raise
            available = {row["id"]: row for row in channels[guild]}
            for channel in selected_ids:
                if channel not in available:
                    if roaming:
                        continue
                    raise ValueError(
                        "A selected channel is unavailable. Refresh and update the selection."
                    )
                roster[channel] = {
                    **available[channel],
                    "guild_id": guild,
                    "guild": guild_names[guild],
                }
        if not roster:
            raise ValueError(
                "None of the selected channels is accessible. Refresh and update the selection."
            )
        return bot, guilds, channels, roster

    def _stop(self):
        with self.lock:
            if self.reconnect_timer is not None:
                self.reconnect_timer.cancel()
                self.reconnect_timer = None
            self.reconnect_attempts = 0
            if self.cancel is not None:
                self.cancel.set()
            self.cancel = None
            self.ambient_references.clear()
            for finished in self.typing_stops:
                finished.set()
            self.phase, self.message = "stopped", ""
            self.decision, self.last_opening = "", None
            gateway, self.gateway = self.gateway, None
            self.presence, self.presence_message = "offline", ""
            self.active_channel_id = self.active_guild_id = ""
            self.visited_rooms.clear()
        if gateway is not None:
            gateway.close()

    def close(self):
        with self.control:
            self._stop()

    def restore_session(self):
        with self.control:
            if self.resume_on_launch:
                self._start()

    def _retry_connection(self):
        """Called under lock after closing the failed session and its transport."""
        self.reconnect_attempts += 1
        delay = min(300, 5 * 2 ** min(self.reconnect_attempts - 1, 6))

        def reconnect():
            with self.control:
                with self.lock:
                    if self.reconnect_timer is not timer:
                        return
                    self.reconnect_timer = None
                    if self.resume_on_launch:
                        self._start()

        timer = threading.Timer(delay, reconnect)
        timer.daemon = True
        self.reconnect_timer = timer
        self.phase = "reconnecting"
        self.decision = f"Reconnecting to Discord in {delay} seconds."
        timer.start()

    def _start(self):
        with self.lock:
            if self.cancel is not None or self.reconnect_timer is not None:
                return
            event = threading.Event()
            self.cancel = event
            self.phase, self.message, self.last_message = "connecting", "", ""
            self.decision = "Connecting to Discord."
            self.thread = threading.Thread(
                target=self._worker,
                args=(event, copy.deepcopy(self.settings)),
                daemon=True,
                name="Cardinal Discord",
            )
            self.thread.start()

    def persist_session(self, settings, enabled):
        if settings == self.settings and enabled == self.resume_on_launch:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({**settings, "resume_on_launch": enabled}), encoding="utf-8"
        )
        temporary.replace(self.path)
        with self.lock:
            self.resume_on_launch = enabled

    def _save(self, raw):
        settings = checked_settings(raw)
        if settings == self.settings:
            return
        running = self.resume_on_launch and (
            self.cancel is not None or self.reconnect_timer is not None
        )
        self.persist_session(settings, running)
        self._stop()
        with self.lock:
            self.settings = settings
        if running:
            self._start()

    def run(self, action, data=None):
        data = data or {}
        if action == "status":
            return self.status()
        if action == "check_context":
            return self._check_context()
        if action == "enable_context":
            return self._enable_context()
        if action == "draft":
            return self._draft(data)
        with self.control:
            if action == "stop":
                try:
                    self.persist_session(self.settings, False)
                finally:
                    self._stop()
            elif action == "save":
                self._save(data.get("settings"))
            elif action == "start":
                self.persist_session(self.settings, True)
                self._start()
            elif action == "register_command":
                api = self.transport_factory()
                try:
                    self._command_registration(api, enable_install=True)
                finally:
                    api.close()
            elif action == "send_test":
                return self._send_test(data)
            elif action in ("refresh", "channels"):
                api = None
                try:
                    api = self.transport_factory()
                    bot, guilds = self._discovery(api)
                    guild = data.get("guild_id")
                    rows = None
                    if action == "channels":
                        if guild not in {row["id"] for row in guilds}:
                            raise ValueError("Select one of the bot's servers.")
                        rows = self._channels(api, bot, guild)
                    with self.lock:
                        running = (
                            self.cancel is not None or self.reconnect_timer is not None
                        )
                        if running and self.bot and self.bot["id"] != bot["id"]:
                            raise ValueError(
                                "The saved credential belongs to another bot. Stop this session to switch accounts."
                            )
                        if self.bot != bot or (action == "refresh" and not running):
                            self.channels = {}
                        self.bot, self.guilds = bot, guilds
                        if rows is not None:
                            self.channels[guild] = rows
                        if not running:
                            self.phase, self.message = "stopped", ""
                except Exception as exc:
                    if getattr(exc, "status", None) == 401:
                        with self.lock:
                            self.bot, self.guilds, self.channels = None, [], {}
                    raise ValueError(error_text(exc)) from None
                finally:
                    if api is not None:
                        api.close()
            else:
                raise ValueError("Unknown Discord action.")
        return self.status()

    def _check_context(self):
        """Inspect readable ordinary message counts using the Manager's existing Discord route."""
        from cardinal_discord_commands import MESSAGE_CONTENT_FLAGS

        with self.control:
            with self.lock:
                allowed = [c for group in routes(self.settings).values() for c in group]
                channels = {
                    r["id"]: r.get("last_active", 0)
                    for rows in self.channels.values()
                    for r in rows
                }
            sample = sorted(allowed, key=lambda c: channels.get(c, 0), reverse=True)[:3]
            api = self.transport_factory()
            try:
                app = api.request("GET", "/applications/@me")
                checked = ordinary = readable = 0
                for channel in sample:
                    try:
                        rows = api.request(
                            "GET", f"/channels/{channel}/messages?limit=12"
                        )
                    except Exception as exc:
                        if getattr(exc, "status", 0) in (403, 404):
                            continue
                        if getattr(exc, "status", 0) == 429:
                            break
                        raise
                    checked += 1
                    for row in rows:
                        author = row.get("author") or {}
                        if (
                            row.get("channel_id") != channel
                            or author.get("bot")
                            or row.get("webhook_id")
                            or author.get("id") == app["id"]
                            or row.get("type", 0) != 0
                            or any(
                                m.get("id") == app["id"]
                                for m in row.get("mentions") or []
                            )
                        ):
                            continue
                        ordinary += 1
                        readable += bool((row.get("content") or "").strip())
                    if readable:
                        break
                return {
                    "message_content_allowed": bool(
                        app.get("flags", 0) & MESSAGE_CONTENT_FLAGS
                    ),
                    "channels_checked": checked,
                    "ordinary_messages": ordinary,
                    "readable_text": readable,
                }
            finally:
                api.close()

    def _enable_context(self):
        """Enable the single limited message-content grant for a qualifying application."""
        from cardinal_discord_commands import MESSAGE_CONTENT_FLAGS

        with self.control:
            api = self.transport_factory()
            try:
                app = api.request("GET", "/applications/@me")
                flags = app.get("flags")
                if type(flags) is not int or not snowflake(app.get("id")):
                    raise ValueError(
                        "Discord did not return the bot’s application flags."
                    )
                if not flags & MESSAGE_CONTENT_FLAGS:
                    if (app.get("bot") or {}).get("public_flags", 0) & (
                        1 << 16
                    ) or app.get("approximate_guild_count", 0) >= 100:
                        raise ValueError(
                            "Request Message Content approval for this application in the Discord Developer Portal."
                        )
                    desired = flags | (1 << 19)
                    try:
                        api.request(
                            "PATCH",
                            "/applications/@me",
                            {"flags": desired},
                            current_app_flags=flags,
                        )
                    except Exception as exc:
                        if getattr(exc, "status", None) in (400, 401, 403):
                            raise ValueError(
                                "Discord declined the limited grant. Check Message Content Intent on the bot’s Developer Portal page."
                            ) from None
                        raise
                    checked = api.request("GET", "/applications/@me")
                    if (
                        checked.get("id") != app["id"]
                        or checked.get("flags") != desired
                    ):
                        raise ValueError(
                            "Discord did not confirm the requested application flags. Check the bot’s Developer Portal page."
                        )
                with self.lock:
                    self.command["message_content_allowed"] = True
                    reconnect = self.cancel is not None and not getattr(
                        self.gateway, "message_content", False
                    )
                if reconnect:
                    self._stop()
                    self._start()
                return self.status()
            finally:
                api.close()

    def _command_registration(self, api, *, enable_install):
        from cardinal_discord_commands import register_command

        with self.command_lock:
            try:
                result = register_command(api, enable_install=enable_install)
            except Exception as exc:
                result = {"registered": False, "message": error_text(exc)}
            with self.lock:
                self.command = result
        return result

    def _speak(self, payload):
        traced = getattr(self.model, "speak_with_trace", None)
        if not callable(traced):
            return self.model("speak", payload), None
        text, trace = traced(payload)
        # Take the snapshot at generation, before the transport can block.
        from cardinal_discord_model import clean_trace

        return text, copy.deepcopy(clean_trace(trace)) if isinstance(
            trace, dict
        ) else None

    def _channel_draft(self, payload, previous, event):
        """Try one fresh subject when a quiet opener would repeat public speech."""
        can_retry = payload["recurring_opener"]
        for attempt in range(2 if can_retry else 1):
            if event.is_set():
                break
            text, trace = self._speak(payload)
            if payload["direct"] or not isinstance(text, str) or not text.strip():
                return text, trace, None, bool(attempt)
            words = ambient_fingerprint(text)
            reused = repeated_answer(text, previous) or any(
                reused_fingerprint(words, row["words"])
                for row in self.ambient_history
                if row["bot"] == payload["bot_id"]
            )
            if not reused:
                return text, trace, words, False
            # This is the candidate just generated for this room. No other room's text enters the retry.
            payload = {**payload, "discarded_opening": text[:240]}
        return None, None, None, True

    @staticmethod
    def _post_message(
        api,
        bot_id,
        guild,
        channel,
        content,
        nonce,
        *,
        reply_to=None,
        image=None,
        fallback=None,
    ):
        payload = {
            "content": content,
            "nonce": nonce,
            "enforce_nonce": True,
            "allowed_mentions": {"parse": []},
        }
        if reply_to is not None:
            payload["message_reference"] = {
                "message_id": reply_to,
                "fail_if_not_exists": True,
            }
            payload["allowed_mentions"]["replied_user"] = False
        path = "/channels/" + channel + "/messages"
        if image is not None:
            try:
                post = api.request("POST", path, payload, synapse_png=image)
            except Exception as exc:
                if getattr(exc, "status", None) not in (403, 413):
                    raise
                # Discord rejected the upload. The same turn can still be delivered as speech.
                image = None
                payload["content"] = fallback or content
                post = api.request("POST", path, payload)
        else:
            payload["content"] = fallback or content
            post = api.request("POST", path, payload)
        content = payload["content"]
        message_id = post.get("id") if isinstance(post, dict) else None
        fields = (
            ("author", "channel_id", "content", "attachments")
            if image
            else ("author", "channel_id", "content")
        )
        if snowflake(message_id) and any(field not in post for field in fields):
            try:
                post = api.request("GET", f"/channels/{channel}/messages/{message_id}")
            except Exception:
                raise ValueError(
                    "Discord accepted the post but the delivery details could not be verified."
                ) from None
        if (
            not snowflake(message_id)
            or not isinstance(post, dict)
            or post.get("id") != message_id
            or post.get("channel_id") != channel
            or post.get("content") != content
            or (post.get("guild_id") or guild) != guild
            or (post.get("author") or {}).get("id") != bot_id
        ):
            raise ValueError(
                "Discord delivery is unconfirmed. Check the selected channel."
            )
        receipt = {
            "id": message_id,
            "guild_id": guild,
            "channel_id": channel,
            "author_id": bot_id,
            "content": content,
            "url": f"https://discord.com/channels/{guild or '@me'}/{channel}/{message_id}",
        }
        if image is not None:
            for attachment in post.get("attachments") or []:
                if (
                    attachment.get("filename") == SYNAPSE_FILENAME
                    and snowflake(attachment.get("id"))
                    and attachment.get("size") == len(image)
                ):
                    receipt["attachment"] = {
                        "id": attachment["id"],
                        "filename": SYNAPSE_FILENAME,
                        "size": len(image),
                    }
                    break
            else:
                raise ValueError(
                    "Discord accepted the post, but its synapse attachment could not be verified."
                )
        return receipt

    @staticmethod
    def _synapse_image(trace, share):
        if share and trace:
            return render_reply_activity(trace)
        return None

    def _record_speech(self, trace, receipt, trigger):
        if not trace or any(
            row["message_id"] == receipt["id"] for row in self.speech_traces
        ):
            return
        # Discord snowflakes encode the UTC creation timestamp, in milliseconds since 2015.
        created = ((int(receipt["id"]) >> 22) + 1420070400000) / 1000
        self.speech_traces.append(
            {
                "message_id": receipt["id"],
                "channel_id": receipt["channel_id"],
                "guild_id": receipt["guild_id"],
                "source": "resident",
                "trigger": trigger,
                "attachment": receipt.get("attachment"),
                "url": receipt["url"],
                "sent_at": datetime.fromtimestamp(created, timezone.utc).isoformat(
                    timespec="milliseconds"
                ),
                "trace": trace,
            }
        )
        del self.speech_traces[:-SPEECH_ARCHIVE_LIMIT]
        try:
            write_speech_archive(self.speech_archive, self.speech_traces)
        except (OSError, ValueError):
            # Discord has already confirmed delivery. Keep the receipt in memory
            # so the next archive write can retry it along with the next reply.
            logging.getLogger(__name__).warning(
                "Could not save the local Discord reply snapshots."
            )

    def _send_test(self, data):
        guild, channel = data.get("guild_id"), data.get("channel_id")
        if not snowflake(guild) or not snowflake(channel):
            raise ValueError("Select a server and a channel for the test message.")
        try:
            request_id = UUID(str(data.get("request_id"))).hex
        except ValueError:
            raise ValueError("A test message needs a unique request ID.") from None
        text = data.get("text", "")
        if not isinstance(text, str) or len(text) > 2000:
            raise ValueError("The test message must be at most 2,000 characters.")
        share_graph = data.get(
            "include_signal_graph", self.settings["share_signal_graph"]
        )
        if type(share_graph) is not bool:
            raise ValueError("Select whether to share the speech graph.")
        fingerprint = hashlib.sha256(
            json.dumps([guild, channel, text, share_graph]).encode()
        ).hexdigest()
        if request_id in self.test_requests:
            old_fingerprint, receipt = self.test_requests[request_id]
            if old_fingerprint != fingerprint:
                raise ValueError(
                    "This test request ID was already used for another message."
                )
            if receipt is None:
                raise ValueError(
                    "Discord delivery is unconfirmed. Check the selected channel before another test."
                )
            return {**self.status(), "test_message": dict(receipt)}
        api = None
        try:
            api = self.transport_factory()
            bot, guilds, channels, roster = self._scope(
                api, {"mode": "fixed", "guild_id": guild, "channel_id": channel}
            )
            room = roster[channel]
            with self.lock:
                self.bot, self.guilds = bot, guilds
                self.channels.update(channels)
            body, trace = text.strip(), None
            if not body:
                body, trace = self._speak(
                    {
                        "guild_id": guild,
                        "guild": room["guild"],
                        "channel_id": channel,
                        "channel": room["name"],
                        "direct": True,
                        "messages": [],
                        "purpose": "connection_test",
                        "initiative": "connection_test",
                    }
                )
                if not isinstance(body, str) or not body.strip():
                    raise ValueError(
                        "The local model returned no test message. Enter your own test text."
                    )
            if len(self.test_requests) >= 256:
                self.test_requests.pop(next(iter(self.test_requests)))
            self.test_requests[request_id] = (fingerprint, None)
            image = self._synapse_image(trace, share_graph and room["can_attach_files"])
            receipt = self._post_message(
                api,
                bot["id"],
                guild,
                channel,
                body.strip()[:2000],
                request_id[:24],
                image=image,
                fallback=text_with_axes(body.strip(), trace) if share_graph else None,
            )
            self.test_requests[request_id] = (fingerprint, receipt)
            with self.lock:
                now = time.monotonic()
                self.sent_in_room[(bot["id"], channel)] = self.sent_by_bot[
                    bot["id"]
                ] = now
                self.test_message = receipt
                self._record_speech(trace, receipt, "test")
            return self.status()
        except Exception as exc:
            status = getattr(exc, "status", None)
            if status in (400, 401, 403, 404, 429):
                self.test_requests.pop(request_id, None)
            if status == 401:
                with self.lock:
                    self.bot, self.guilds, self.channels = None, [], {}
            if (
                request_id in self.test_requests
                and self.test_requests[request_id][1] is None
            ):
                raise ValueError(
                    "Discord delivery is unconfirmed. Check the selected channel before another test."
                ) from None
            raise ValueError(error_text(exc)) from None
        finally:
            if api is not None:
                api.close()

    def _draft(self, data):
        incoming = data.get("text", data.get("incoming", ""))
        direction = data.get("context", data.get("direction", ""))
        if not isinstance(incoming, str) or not isinstance(direction, str):
            raise ValueError("Enter the conversation as text.")
        if len(incoming) > 16000 or len(direction) > 4000:
            raise ValueError(
                "Please shorten the conversation or drafting instructions."
            )
        text = incoming.strip()
        if not text:
            guild, channel = data.get("guild_id"), data.get("channel_id")
            with self.control:
                with self.lock:
                    if self.cancel is not None:
                        raise ValueError(
                            "Paste the conversation or stop automatic chat to read this channel."
                        )
                    if channel not in routes(self.settings).get(guild, []):
                        raise ValueError(
                            "Paste a conversation or choose a channel in the saved selection."
                        )
                api = None
                try:
                    api = self.transport_factory()
                    selected = {
                        "mode": "fixed",
                        "guild_id": guild,
                        "channel_id": channel,
                    }
                    bot, _, _, _ = self._scope(api, selected)
                    messages = self._history(api, channel, bot["id"])[0]
                    text = "\n".join(
                        row["author"] + ": " + row["text"] for row in messages
                    )
                    if not text:
                        raise ValueError(
                            "No readable channel messages. Paste the conversation to draft a reply."
                        )
                except Exception as exc:
                    raise ValueError(error_text(exc)) from None
                finally:
                    if api is not None:
                        api.close()
        try:
            draft = self.model("draft", {"conversation": text, "direction": direction})
        except Exception:
            raise ValueError("The local model could not produce a draft.") from None
        if not isinstance(draft, str) or not draft.strip():
            raise ValueError("The local model returned no draft.")
        return {**self.status(), "draft": draft.strip()}

    @staticmethod
    def _history(api, channel, bot_id, rows=None):
        if rows is None:
            rows = api.request("GET", "/channels/" + channel + "/messages?limit=12")
        messages, latest, addressed, latest_is_bot = [], "", "", False
        for row in sorted(rows, key=lambda msg: int(msg["id"])):
            author = row.get("author", {})
            own = author.get("id") == bot_id
            latest = row["id"]
            latest_is_bot = bool(
                own
                or author.get("bot")
                or row.get("webhook_id")
                or row.get("type", 0) not in (0, 19)
            )
            if own:
                addressed = ""
            elif (
                not latest_is_bot
                and row.get("content")
                and any(m.get("id") == bot_id for m in row.get("mentions", []))
            ):
                addressed = latest
            if (own or not latest_is_bot) and row.get("content"):
                content = row["content"]
                if own:
                    content = speech_only(content)
                messages.append(
                    {
                        "id": latest,
                        "author_id": author.get("id", ""),
                        "author": author.get("global_name")
                        or author.get("username", "Member"),
                        "text": content[:2000],
                        "is_self": own,
                    }
                )
        return messages, latest, addressed, latest_is_bot

    @staticmethod
    def _referenced(api, guild, channel, target, by_id):
        reference = target.get("message_reference") or {}
        ref_id = reference.get("message_id")
        if (
            not snowflake(ref_id)
            or reference.get("channel_id", channel) != channel
            or (reference.get("guild_id") or guild) != guild
        ):
            return None
        row = target.get("referenced_message") or by_id.get(ref_id)
        if not row:
            try:
                row = api.request("GET", f"/channels/{channel}/messages/{ref_id}")
            except Exception as exc:
                if getattr(exc, "status", None) in (403, 404):
                    return None
                raise
        if (
            row.get("id") == ref_id
            and row.get("channel_id", channel) == channel
            and (row.get("guild_id") or guild) == guild
            and not row.get("webhook_id")
            and row.get("type", 0) in (0, 19)
        ):
            return row
        return None

    def _direct_turn(self, api, event, gateway, bot, roster, settings, activity):
        kind, guild = activity.get("kind"), activity.get("guild_id") or ""
        channel, msg_id, author = (
            activity.get(key) for key in ("channel_id", "message_id", "author_id")
        )
        if kind not in ("mention", "reply", "reference", "dm") or not all(
            map(snowflake, (channel, msg_id, author))
        ):
            return
        with self.lock:
            joined_at = self.live_since
        if not live_turn(msg_id, joined_at, time.time()):
            return
        if author == bot["id"] or event.is_set() or not gateway.online:
            return
        private = kind == "dm"
        room = roster.get(channel, {})
        if private:
            if guild:
                return
            info = api.request("GET", "/channels/" + channel)
            if (
                info.get("type") != 1
                or info.get("id") != channel
                or not any(
                    user.get("id") == author and not user.get("bot")
                    for user in info.get("recipients", [])
                )
            ):
                return
        elif not guild or room.get("guild_id") != guild:
            return
        key = (bot["id"], channel, author)
        with self.lock:
            if int(msg_id) <= self.direct_seen.get(key, 0):
                return
            self.direct_jobs[channel] = event
        finished = threading.Event()
        try:
            rows = api.request("GET", "/channels/" + channel + "/messages?limit=12")
            by_id = {r["id"]: r for r in rows}
            target = by_id.get(msg_id)
            if target is None:
                target = api.request("GET", f"/channels/{channel}/messages/{msg_id}")
                if target.get("id") != msg_id or target.get("channel_id") != channel:
                    return
                rows = [*rows, target]
            member = target.get("author") or {}
            if (
                target.get("channel_id", channel) != channel
                or (target.get("guild_id") or guild) != guild
                or member.get("id") != author
                or member.get("bot")
                or target.get("webhook_id")
                or target.get("type", 0) not in (0, 19)
                or not target.get("content")
            ):
                return
            if kind == "mention" and not any(
                m.get("id") == bot["id"] for m in target.get("mentions", [])
            ):
                return
            referenced = self._referenced(api, guild, channel, target, by_id)
            ref_id = referenced["id"] if referenced else ""
            if kind in ("reply", "reference"):
                if (
                    not referenced
                    or (referenced.get("author") or {}).get("id") != bot["id"]
                ):
                    if (
                        kind == "reference"
                        and referenced
                        and not (referenced.get("author") or {}).get("bot")
                    ):
                        with self.lock:
                            if self.cancel is event:
                                self.ambient_references[channel] = {
                                    **activity,
                                    "kind": "chat",
                                }
                    return
                kind = "reply"
            if referenced and ref_id not in by_id:
                rows = [*rows, referenced]
            cutoff = time.time() - CONVERSATION_SECONDS
            rows = [
                r
                for r in rows
                if int(r["id"]) <= int(msg_id)
                and (r["id"] in (ref_id, msg_id) or message_time(r["id"]) >= cutoff)
            ]
            messages = self._history(api, channel, bot["id"], rows)[0]
            if event.is_set() or not gateway.online:
                return
            started = time.monotonic()
            self._signal_typing(api, event, gateway, channel, started, finished)
            reply, trace = self._speak(
                {
                    "guild_id": guild,
                    "guild": room.get("guild", "") if not private else "",
                    "channel_id": channel,
                    "channel": room.get("name", "") if not private else "",
                    "venue": "dm" if private else "guild",
                    "is_dm": private,
                    "direct": True,
                    "messages": messages,
                    "addressed_message_id": msg_id,
                    "reference_message_id": ref_id,
                    "bot_id": bot["id"],
                }
            )
            share = settings["share_signal_graph"] and (
                private or room.get("can_attach_files", False)
            )
            image = (
                self._synapse_image(trace, share)
                if isinstance(reply, str) and reply.strip()
                else None
            )
            with self.lock:
                if (
                    self.cancel is not event
                    or event.is_set()
                    or not gateway.online
                    or gateway.user_id != bot["id"]
                    or self.live_since != joined_at
                    or not live_turn(msg_id, joined_at, time.time())
                    or (
                        not private and roster.get(channel, {}).get("guild_id") != guild
                    )
                ):
                    return
                if key not in self.direct_seen and len(self.direct_seen) >= 2048:
                    self.direct_seen.pop(next(iter(self.direct_seen)))
                self.direct_seen[key] = int(msg_id)
                if not isinstance(reply, str) or not reply.strip():
                    self.decision = "The model chose to listen."
                    return
                nonce = hashlib.sha256(
                    (bot["id"] + "/" + channel + "/" + msg_id).encode()
                ).hexdigest()[:24]
                try:
                    receipt = self._post_message(
                        api,
                        bot["id"],
                        guild,
                        channel,
                        reply.strip()[:2000],
                        nonce,
                        reply_to=msg_id,
                        image=image,
                        fallback=text_with_axes(reply.strip(), trace)
                        if settings["share_signal_graph"]
                        else None,
                    )
                except Exception as exc:
                    if getattr(exc, "status", None) == 429:
                        self.direct_seen.pop(key, None)
                    raise
                sent = time.monotonic()
                self.sent_in_room[(bot["id"], channel)] = self.sent_by_bot[
                    bot["id"]
                ] = sent
                received = activity.get("received_at", started)
                self.last_direct = {
                    "kind": kind,
                    "start_ms": round(1000 * max(0, started - received)),
                    "sent_ms": round(1000 * max(0, sent - received)),
                }
                if not private:
                    self.seen[(bot["id"], channel)] = str(
                        max(int(msg_id), int(self.seen.get((bot["id"], channel)) or 0))
                    )
                    self.last_message = "Sent in #" + room["name"]
                    self._record_speech(trace, receipt, kind)
                self.decision = "Answered a direct turn."
                remember = getattr(gateway, "remember_own", None)
                if callable(remember):
                    remember(channel, receipt["id"])
        finally:
            finished.set()
            with self.lock:
                self.typing_stops.discard(finished)
                if self.direct_jobs.get(channel) is event:
                    self.direct_jobs.pop(channel, None)

    def _signal_typing(self, api, event, gateway, channel, started, finished):
        with self.lock:
            if self.cancel is not event:
                return
            self.typing_stops.add(finished)
            if len(self.typing_after) >= 256:
                self.typing_after = {
                    key: stamp
                    for key, stamp in self.typing_after.items()
                    if stamp > started
                }

        def signal():
            deadline = started + TYPING_LIMIT
            while not finished.is_set() and not event.is_set() and gateway.online:
                now = time.monotonic()
                if now >= deadline:
                    return
                with self.lock:
                    if self.cancel is not event or finished.is_set():
                        return
                    delay = (
                        max(self.typing_after.get(channel, 0), self.typing_backoff)
                        - now
                    )
                    if delay <= 0:
                        self.typing_after[channel] = now + TYPING_INTERVAL
                if delay > 0:
                    finished.wait(min(delay, deadline - now))
                    continue
                try:
                    api.request("POST", f"/channels/{channel}/typing")
                except Exception as exc:
                    if getattr(exc, "status", None) != 429:
                        return
                    with self.lock:
                        retry = float(getattr(exc, "retry_after", 0) or TYPING_INTERVAL)
                        self.typing_backoff = max(
                            self.typing_backoff, time.monotonic() + max(1.0, retry)
                        )

        threading.Thread(
            target=signal, daemon=True, name="Cardinal Discord typing"
        ).start()

    def _mark_opener(self, key, cursor):
        # Only Discord IDs are kept. Reserve before sending so an interrupted request cannot replay at startup.
        marks = self.opener_marks.copy()
        name = "/".join(key)
        if cursor is None:
            marks.pop(name, None)
        else:
            marks[name] = cursor
        self.opener_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.opener_file.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(marks), encoding="utf-8")
            temporary.replace(self.opener_file)
        except OSError:
            raise ValueError(
                "Could not save the opening history. Check the manager's data directory."
            ) from None
        self.opener_marks = marks

    def _direct_loop(self, api, event, gateway, bot, roster, settings):
        activity, retries = None, 0
        while not event.is_set() and not gateway.failed:
            with self.lock:
                if self.cancel is not event:
                    return
            try:
                if not gateway.online:
                    event.wait(0.25)
                    continue
                activity = activity or gateway.next_activity(direct_only=True)
                if activity is None:
                    gateway.wait_activity(event, 1, direct_only=True)
                    continue
                self._direct_turn(api, event, gateway, bot, roster, settings, activity)
                activity, retries = None, 0
            except Exception as exc:
                status = getattr(exc, "status", None)
                rate_limited = status == 429
                with self.lock:
                    if self.cancel is event:
                        self.message = (
                            "Discord requested a cooldown."
                            if rate_limited
                            else "A direct turn could not be delivered."
                        )
                    attempted = activity is not None and self.direct_seen.get(
                        (
                            bot["id"],
                            activity.get("channel_id"),
                            activity.get("author_id"),
                        ),
                        0,
                    ) >= int(activity.get("message_id") or 0)
                if rate_limited:
                    event.wait(max(1, float(getattr(exc, "retry_after", 0) or 0)))
                elif (
                    activity
                    and not attempted
                    and retries < 2
                    and status not in (400, 401, 403, 404)
                ):
                    retries += 1
                    event.wait(0.4 * retries)
                else:
                    activity, retries = None, 0
                    event.wait(0.5)

    def _ambient_plan(
        self,
        key,
        messages,
        latest,
        addressed,
        bot_last,
        *,
        streaming,
        observed,
        now,
        wall,
        joined_at,
        designated=False,
    ):
        """Separate a live reply from an independent opener in a recently occupied channel."""
        with self.lock:
            handled = self.seen.get(key)
            since_room = now - self.sent_in_room.get(key, -1e10)
            since_any = now - self.sent_by_bot.get(key[0], -1e10)
            opener_anchor, retry_at = self.opener_after.get(key, ("", 0))
            busy = self.direct_jobs.get(key[1]) is not None
            saved_cursor = (
                None
                if self.opener_marks is None
                else self.opener_marks.get("/".join(key))
            )
            markers_ready = self.opener_marks is not None
        if busy:
            return "", "", [], "An addressed turn is in progress."
        history = [
            m for m in messages if message_time(m["id"]) >= wall - CONVERSATION_SECONDS
        ]
        direct = (
            not streaming
            and live_turn(addressed, joined_at, wall)
            and int(addressed) > int(handled or 0)
        )
        if direct:
            if since_any >= 12 and since_room >= 12:
                return (
                    "direct",
                    addressed,
                    [m for m in history if int(m["id"]) <= int(addressed)],
                    "",
                )
            return "", "", [], "Waiting for the reply cooldown."
        new_turn = (
            live_turn(latest, joined_at, wall)
            and latest != handled
            and (not streaming or observed == latest)
        )
        readable = bool(history and history[-1]["id"] == latest)
        if new_turn and not bot_last:
            if not readable:
                return (
                    "",
                    "",
                    [],
                    "Discord returned no readable text. Check the Message Content intent.",
                )
            if streaming and addressed == latest:
                return "", "", [], "Listening for the directed Gateway event."
            if since_any >= 25 and since_room >= 45:
                return "join", latest, history, ""
            return "", "", [], "Waiting for the conversation cooldown."
        human = next((m for m in reversed(messages) if not m["is_self"]), None)
        recent_human = bool(
            human and 0 <= wall - message_time(human["id"]) <= ACTIVE_ROOM_SECONDS
        )
        if not recent_human and not designated:
            return "", "", [], "Waiting for fresh human activity in this channel."
        if not markers_ready:
            return (
                "",
                "",
                [],
                "Opening history is unavailable. Listening for incoming messages.",
            )
        quiet_for = wall - message_time(latest) if latest else float("inf")
        if designated:
            anchor = latest or "0"
            if saved_cursor is not None:
                saved = int(saved_cursor.removeprefix("pending:"))
                confirmed_own = (
                    not saved_cursor.startswith("pending:")
                    and messages
                    and messages[-1]["id"] == anchor
                    and messages[-1]["is_self"]
                )
                if int(anchor) < saved or (int(anchor) == saved and not confirmed_own):
                    return (
                        "",
                        "",
                        [],
                        "Waiting for Discord to confirm newer channel activity.",
                    )
            if min(quiet_for, since_room) < OPENER_INTERVAL or (
                opener_anchor == anchor and now < retry_at
            ):
                return (
                    "",
                    "",
                    [],
                    "Waiting for two quiet minutes in the opening channel.",
                )
            return "opener", anchor, [], ""
        anchor = human["id"] if human else "0"
        if saved_cursor is not None and int(anchor) <= int(
            saved_cursor.removeprefix("pending:")
        ):
            return "", "", [], "Waiting for a person to speak after the last opening."
        if quiet_for < 90:
            return "", "", [], "Listening for a new message."
        if latest and (not messages or messages[-1]["id"] != latest) and not designated:
            return "", "", [], "Waiting for a person to speak."
        own_after = [m for m in messages if m["is_self"] and int(m["id"]) > int(anchor)]
        last_own = next((m for m in reversed(messages) if m["is_self"]), None)
        if last_own:
            since_room = min(since_room, wall - message_time(last_own["id"]))
        if (
            (recent_human and len(own_after) >= 2)
            or (opener_anchor == anchor and now < retry_at)
            or since_any < 180
            or since_room < 480
        ):
            return "", "", [], "Giving the channel time to respond."
        return "opener", anchor, [], ""

    @staticmethod
    def _survey_room(room, rows, bot_id, wall):
        """Conversation evidence for routing. Text and identities remain in their channel."""
        fresh = [
            row
            for row in rows
            if row.get("channel_id", room["id"]) == room["id"]
            and row.get("guild_id", room["guild_id"]) == room["guild_id"]
            and 0 <= wall - message_time(row.get("id")) <= CONVERSATION_SECONDS
            and not row.get("webhook_id")
            and row.get("type", 0) in (0, 19)
            and row.get("content")
            and row.get("author", {}).get("id") != bot_id
            and not row.get("author", {}).get("bot")
        ]
        return {
            "posts": len(fresh),
            "people": len(
                {
                    row["author"]["id"]
                    for row in fresh
                    if row.get("author", {}).get("id")
                }
            ),
            "questions": sum(
                any(mark in row["content"] for mark in ("?", "？", "؟"))
                for row in fresh
            ),
        }

    def _keep_imagination_online(self, stopped, event, gateway, bot_id, renew):
        # REST cooldowns and long decoding jobs may outlast the controller's lease.
        # Never hold the gateway or reply workers while contacting the local brain.
        while not stopped.is_set() and not event.is_set() and not gateway.failed:
            with self.lock:
                if self.cancel is not event or self.gateway is not gateway:
                    return
                counts = {
                    **self.discussion_counts,
                    "pending_inputs": len(self.direct_jobs)
                    + len(self.ambient_references),
                }
            delay = 5
            if gateway.online and gateway.user_id == bot_id:
                try:
                    renew(counts)
                    delay = IMAGINATION_RENEW_SECONDS
                except (OSError, RuntimeError, ValueError):
                    delay = 15
            stopped.wait(delay)

    def _worker(self, event, settings):
        api, gateway, commands = None, None, None
        retryable = False
        presence_stopped = threading.Event()
        try:
            if event.is_set():
                return
            api = self.transport_factory()
            while not event.is_set():
                try:
                    if routes(settings):
                        bot, guilds, channels, roster = self._scope(api, settings)
                    else:
                        bot, guilds = self._discovery(api)
                        channels, roster = {}, {}
                    break
                except Exception as exc:
                    if getattr(exc, "status", None) != 429:
                        raise
                    with self.lock:
                        if not event.is_set():
                            self.message = error_text(exc)
                    event.wait(max(1, float(getattr(exc, "retry_after", 0) or 5)))
            else:
                return

            def presence_changed(phase, detail):
                with self.lock:
                    if self.cancel is not event or self.gateway is not gateway:
                        return
                    if phase == "ready" and gateway.user_id == bot["id"]:
                        self.live_since = time.time()
                        self.presence = "online"
                    elif phase in ("connecting", "reconnecting", "error"):
                        self.presence = phase
                    else:
                        self.presence = "offline"
                    self.presence_message = detail or ""

            if self.gateway_factory is None:
                from cardinal_discord_gateway import DiscordGateway

                factory = DiscordGateway
            else:
                factory = self.gateway_factory
            gateway = factory(api, presence_changed)
            if hasattr(gateway, "set_command_handler"):
                from cardinal_discord_commands import CommandSession

                def command_status(detail):
                    with self.lock:
                        if self.cancel is event:
                            self.command["last_event"] = detail

                def command_context(summary):
                    with self.lock:
                        if self.cancel is event:
                            self.command["last_context"] = dict(summary)

                def bot_guild_member(guild_id):
                    with self.lock:
                        return (
                            self.cancel is event
                            and self.bot is not None
                            and self.bot["id"] == bot["id"]
                            and any(guild["id"] == guild_id for guild in self.guilds)
                        )

                def record_command(trace, receipt):
                    with self.lock:
                        if self.cancel is event and receipt["channel_id"] in roster:
                            self._record_speech(trace, receipt, "command")

                registration = self._command_registration(api, enable_install=False)
                if hasattr(gateway, "message_content"):
                    if "message_content_allowed" in registration:
                        gateway.message_content = registration[
                            "message_content_allowed"
                        ]
                    else:
                        from cardinal_discord_commands import MESSAGE_CONTENT_FLAGS

                        try:
                            app = api.request("GET", "/applications/@me")
                            gateway.message_content = bool(
                                app.get("flags", 0) & MESSAGE_CONTENT_FLAGS
                            )
                        except Exception:
                            gateway.message_content = False
                commands = CommandSession(
                    api,
                    bot["id"],
                    event,
                    self._speak,
                    self._synapse_image,
                    settings["share_signal_graph"],
                    command_status,
                    record_command,
                    report_context=command_context,
                    bot_guild_member=bot_guild_member,
                )
                commands.start()
                gateway.set_command_handler(commands.submit)
            streaming = callable(getattr(gateway, "next_activity", None))
            if streaming:
                gateway.watch_channels(list(roster))
            with self.lock:
                if event.is_set():
                    return
                self.bot, self.guilds = bot, guilds
                self.channels.update(channels)
                self.gateway = gateway
                self.presence, self.presence_message = "connecting", ""
            gateway.start()
            with self.lock:
                if event.is_set():
                    return
                if gateway.user_id != bot["id"]:
                    raise ValueError("Discord Gateway authenticated a different bot.")
                self.presence = "online" if gateway.online else "reconnecting"
                self.phase, self.message = "running", ""
                self.reconnect_attempts = 0
                self.decision = "Listening in the selected channels."
                self.discussion_counts = {
                    "channels": len(roster),
                    "active_channels": sum(
                        message_time(str(row["last_active"]))
                        >= time.time() - ACTIVE_ROOM_SECONDS
                        for row in roster.values()
                    ),
                }
            renew = getattr(self.model, "renew_presence", None)
            if callable(renew):
                threading.Thread(
                    target=self._keep_imagination_online,
                    args=(presence_stopped, event, gateway, bot["id"], renew),
                    daemon=True,
                    name="Cardinal Discord brain presence",
                ).start()
            if streaming:
                threading.Thread(
                    target=self._direct_loop,
                    args=(api, event, gateway, bot, roster, settings),
                    daemon=True,
                    name="Cardinal Discord direct replies",
                ).start()
            failures = 0
            observed = {}
            inspected = {}
            surveys = {}
            considered = {}
            next_survey = 0.0
            next_quiet_visit = 0.0
            select_after, selected = 0.0, ""
            designated_check = 0.0
            rotating = settings["opener_channel_id"] == ROTATE_OPENERS
            offered = {}
            if rotating:
                for channel in roster:
                    key = bot["id"] + "/" + channel
                    cursor = (
                        (self.opener_marks or {}).get(key, "").removeprefix("pending:")
                    )
                    offered[channel] = max(
                        self.offered_at.get(key, 0.0), message_time(cursor)
                    )
                last = max(
                    [
                        *offered.values(),
                        *(
                            message_time(r["id"])
                            for r in self.ambient_history
                            if r["bot"] == bot["id"]
                        ),
                    ],
                    default=0.0,
                )
                designated_check = time.monotonic() + max(
                    0.0, min(OPENER_INTERVAL, last + OPENER_INTERVAL - time.time())
                )
            refresh_at = time.monotonic() + 60
            while not event.is_set():
                if gateway.failed:
                    retryable = bool(getattr(gateway, "retryable", False))
                    raise ValueError(
                        self.presence_message or "The Discord Gateway session failed."
                    )
                if not gateway.online or gateway.user_id != bot["id"]:
                    event.wait(1)
                    continue
                channel = ""
                rotating_offer = False
                try:
                    now = time.monotonic()
                    with self.lock:
                        current = self.active_channel_id
                    activity = (
                        gateway.next_activity(ambient_only=True) if streaming else None
                    )
                    if not activity:
                        with self.lock:
                            if self.ambient_references and self.cancel is event:
                                activity = self.ambient_references.pop(
                                    next(iter(self.ambient_references))
                                )
                    room_id = (
                        activity.get("channel_id") if isinstance(activity, dict) else ""
                    )
                    selection_note = (
                        "The model chose to wait before visiting a channel."
                    )
                    wall = time.time()
                    with self.lock:
                        joined_at = self.live_since
                    if (
                        room_id in roster
                        and activity.get("guild_id") == roster[room_id]["guild_id"]
                        and activity.get("kind") == "chat"
                        and live_turn(activity.get("message_id"), joined_at, wall)
                    ):
                        observed[room_id] = activity["message_id"]
                        roster[room_id]["last_active"] = max(
                            int(activity["message_id"]), roster[room_id]["last_active"]
                        )
                    if not roster:
                        selection_note = "Listening for /cardinal and direct messages."
                    elif settings["mode"] == "fixed":
                        channel = next(iter(roster))
                    else:
                        if now >= refresh_at:
                            for guild in {room["guild_id"] for room in roster.values()}:
                                if event.is_set():
                                    return
                                try:
                                    listing = api.request(
                                        "GET", "/guilds/" + guild + "/channels"
                                    )
                                except Exception as exc:
                                    if getattr(exc, "status", None) not in (403, 404):
                                        raise
                                    for key in [
                                        key
                                        for key, room in roster.items()
                                        if room["guild_id"] == guild
                                    ]:
                                        del roster[key]
                                    if streaming:
                                        gateway.watch_channels(list(roster))
                                    continue
                                for row in listing:
                                    latest = row.get("last_message_id")
                                    if row.get("id") in roster and snowflake(latest):
                                        roster[row["id"]]["last_active"] = int(latest)
                            refresh_at = now + 60
                        candidates, unknown = [], []
                        for row in roster.values():
                            check = inspected.get(row["id"])
                            if not row["last_active"]:
                                if not check or now - check[2] >= 300:
                                    unknown.append(row["id"])
                                continue
                            if (
                                message_time(str(row["last_active"]))
                                < wall - ACTIVE_ROOM_SECONDS
                            ):
                                continue
                            if (
                                check
                                and check[0] == row["last_active"]
                                and check[1] < wall - ACTIVE_ROOM_SECONDS
                            ):
                                continue
                            candidates.append(
                                {
                                    **{k: v for k, v in row.items() if k != "topic"},
                                    "current": row["id"] == current,
                                }
                            )
                        fetched = {}
                        if len(candidates) > 1 and now >= next_survey:
                            # Inspect one fresh enabled room per interval, oldest inspection first.
                            # A channel with frequent updates cannot starve other conversations.
                            due = [
                                row
                                for row in candidates
                                if row["id"] not in surveys
                                or surveys[row["id"]][0] != row["last_active"]
                                or now - surveys[row["id"]][1] >= CONVERSATION_SECONDS
                            ]
                            if due:
                                survey = min(
                                    due,
                                    key=lambda row: surveys.get(
                                        row["id"], (0, -float("inf"))
                                    )[1],
                                )
                                room_id = survey["id"]
                                channel = room_id  # attribute permission and rate-limit failures to this room
                                rows = api.request(
                                    "GET", "/channels/" + room_id + "/messages?limit=12"
                                )
                                fetched[room_id] = rows
                                surveys[room_id] = (
                                    survey["last_active"],
                                    now,
                                    self._survey_room(survey, rows, bot["id"], wall),
                                )
                                channel = ""
                                next_survey = now + ROOM_SURVEY_SECONDS
                        for candidate in candidates:
                            sample = surveys.get(candidate["id"])
                            if sample and now - sample[1] < CONVERSATION_SECONDS:
                                candidate["discussion"] = sample[2]
                        ids = {row["id"] for row in candidates}
                        if (
                            rotating
                            and activity
                            and observed.get(activity.get("channel_id"))
                            == activity.get("message_id")
                            and activity.get("channel_id") in roster
                        ):
                            channel = activity["channel_id"]
                        elif rotating and now >= designated_check:
                            channel = roaming_room(roster, offered, wall)
                            rotating_offer = bool(channel)
                            if channel:
                                offered[channel] = wall
                                with self.lock:
                                    if event.is_set():
                                        return
                                    self.offered_at[bot["id"] + "/" + channel] = wall
                                    self._save_ambient()
                                designated_check = now + OPENER_INTERVAL
                            else:
                                designated_check = now + ROOM_SURVEY_SECONDS
                        elif (
                            settings["opener_channel_id"] in roster
                            and now >= designated_check
                        ):
                            channel = settings["opener_channel_id"]
                            designated_check = now + OPENER_INTERVAL
                        elif rotating and roster and now >= next_quiet_visit:
                            # Looking in an old room never turns its archived posts into live inputs.
                            channel = min(
                                roster,
                                key=lambda key: (
                                    inspected.get(key, (0, 0, -float("inf")))[2],
                                    int(key),
                                ),
                            )
                            next_quiet_visit = now + 24
                        elif unknown:
                            channel = unknown[0]
                        elif len(candidates) == 1:
                            channel = candidates[0]["id"]
                        elif candidates and (
                            now >= select_after or (selected and selected not in ids)
                        ):
                            ordered = sorted(
                                candidates,
                                key=lambda row: (
                                    considered.get(row["id"], -float("inf")),
                                    -row["last_active"],
                                ),
                            )
                            shortlist = ordered[:8]
                            if current in ids and not any(
                                row["id"] == current for row in shortlist
                            ):
                                shortlist[-1] = next(
                                    row for row in candidates if row["id"] == current
                                )
                            considered.update((row["id"], now) for row in shortlist)
                            choice = self.model(
                                "choose",
                                {"channels": shortlist, "current_channel_id": current},
                            )
                            selected = (
                                choice
                                if any(choice == row["id"] for row in shortlist)
                                else ""
                            )
                            select_after = now + 60
                            channel = selected
                        elif selected in ids:
                            channel = selected
                        if not ids and not unknown:
                            if rotating or settings["opener_channel_id"] in roster:
                                remaining = max(0, int(designated_check - now))
                                selection_note = f"Listening for messages. Next opening check in {remaining}s."
                            else:
                                selection_note = "Waiting for fresh activity in the selected channels."
                    if (
                        isinstance(channel, str)
                        and channel in roster
                        and not event.is_set()
                    ):
                        room = roster[channel]
                        with self.lock:
                            if event.is_set():
                                return
                            self.active_channel_id, self.active_guild_id = (
                                channel,
                                room["guild_id"],
                            )
                        if (
                            settings["mode"] != "fixed"
                            and channel in fetched
                            and time.monotonic() - now < 2
                        ):
                            rows = fetched[channel]
                        else:
                            rows = api.request(
                                "GET", "/channels/" + channel + "/messages?limit=12"
                            )
                        messages, latest, addressed, bot_last = self._history(
                            api, channel, bot["id"], rows
                        )
                        room["last_active"] = int(latest or 0)
                        designated = (
                            rotating_offer or channel == settings["opener_channel_id"]
                        )
                        if designated and not rotating and latest:
                            # Revisit when the channel reaches the silence interval, even with other rooms active.
                            remaining = OPENER_INTERVAL - (wall - message_time(latest))
                            if remaining > 0:
                                designated_check = now + min(remaining, OPENER_INTERVAL)
                        human_at = next(
                            (
                                message_time(m["id"])
                                for m in reversed(messages)
                                if not m["is_self"]
                            ),
                            0,
                        )
                        inspected[channel] = (room["last_active"], human_at, now)
                        key = (bot["id"], channel)
                        with self.lock:
                            if self.cancel is event:
                                self.visited_rooms.add(channel)
                            handled = self.seen.get(key)
                        turn, anchor, history, decision = self._ambient_plan(
                            key,
                            messages,
                            latest,
                            addressed,
                            bot_last,
                            streaming=streaming,
                            observed=observed.get(channel),
                            now=now,
                            wall=wall,
                            joined_at=joined_at,
                            designated=designated,
                        )
                        if rotating and turn in ("opener", "join"):
                            last_public = max(
                                (
                                    message_time(r["id"])
                                    for r in self.ambient_history
                                    if r["bot"] == bot["id"]
                                ),
                                default=0.0,
                            )
                            if (
                                turn == "opener" and not rotating_offer
                            ) or wall - last_public < OPENER_INTERVAL:
                                turn, decision = (
                                    "",
                                    "Listening between automatic posts.",
                                )
                        if turn and not event.is_set():
                            opener = turn == "opener"
                            ref_id = ""
                            if not opener:
                                by_id = {row["id"]: row for row in rows}
                                ref = self._referenced(
                                    api, room["guild_id"], channel, by_id[anchor], by_id
                                )
                                if ref:
                                    selected_ref = self._history(
                                        api, channel, bot["id"], [ref]
                                    )[0]
                                    if selected_ref:
                                        ref_id = ref["id"]
                                        if ref_id not in {m["id"] for m in history}:
                                            history = [*selected_ref, *history]
                            previous = [m["text"] for m in messages if m["is_self"]]
                            reply, trace, fingerprint, duplicate = self._channel_draft(
                                {
                                    "guild_id": room["guild_id"],
                                    "guild": room["guild"],
                                    "channel_id": channel,
                                    "channel": room["name"],
                                    "channel_topic": room.get("topic", ""),
                                    "messages": history,
                                    "direct": turn == "direct",
                                    "bot_id": bot["id"],
                                    "initiative": "channel_opener" if opener else "",
                                    "purpose": "channel_opener" if opener else "",
                                    "recurring_opener": opener and designated,
                                    "recent_openings": previous[-3:]
                                    if opener and designated
                                    else [],
                                    "reference_message_id": ref_id,
                                    "addressed_message_id": anchor
                                    if turn == "direct"
                                    else "",
                                },
                                previous,
                                event,
                            )
                            share = (
                                settings["share_signal_graph"]
                                and room["can_attach_files"]
                            )
                            image = (
                                self._synapse_image(trace, share)
                                if isinstance(reply, str) and reply.strip()
                                else None
                            )
                            if opener and designated and reply and not event.is_set():
                                newest = api.request(
                                    "GET", "/channels/" + channel + "/messages?limit=1"
                                )
                                if max(
                                    (int(row["id"]) for row in newest), default=0
                                ) != int(anchor):
                                    continue
                            with self.lock:
                                if event.is_set():
                                    return
                                if not gateway.online or gateway.user_id != bot["id"]:
                                    continue
                                if (
                                    self.direct_jobs.get(channel) is event
                                    or self.seen.get(key) != handled
                                    or self.sent_in_room.get(key, 0) > now
                                    or self.live_since != joined_at
                                ):
                                    continue
                                if not opener and not live_turn(
                                    anchor, joined_at, time.time()
                                ):
                                    continue
                                self.seen[key] = latest
                                if opener:
                                    self.opener_after[key] = (
                                        anchor,
                                        time.monotonic()
                                        + (OPENER_INTERVAL if designated else 300),
                                    )
                                    if designated:
                                        designated_check = self.opener_after[key][1]
                                if isinstance(reply, str) and reply.strip():
                                    dedupe = ("opener/" if opener else "") + anchor
                                    nonce = hashlib.sha256(
                                        (
                                            bot["id"] + "/" + channel + "/" + dedupe
                                        ).encode()
                                    ).hexdigest()[:24]
                                    if opener:
                                        self.opener_after[key] = (anchor, float("inf"))
                                        old_cursor = self.opener_marks.get(
                                            "/".join(key)
                                        )
                                        self._mark_opener(
                                            key,
                                            ("pending:" if designated else "") + anchor,
                                        )
                                    try:
                                        receipt = self._post_message(
                                            api,
                                            bot["id"],
                                            room["guild_id"],
                                            channel,
                                            reply.strip()[:2000],
                                            nonce,
                                            image=image,
                                            fallback=text_with_axes(
                                                reply.strip(), trace
                                            )
                                            if settings["share_signal_graph"]
                                            else None,
                                        )
                                    except Exception as exc:
                                        if getattr(exc, "status", None) == 429:
                                            if opener:
                                                self.opener_after.pop(key, None)
                                            if handled is None:
                                                self.seen.pop(key, None)
                                            else:
                                                self.seen[key] = handled
                                        if opener and getattr(exc, "status", None) in (
                                            400,
                                            401,
                                            403,
                                            404,
                                            413,
                                            429,
                                        ):
                                            self._mark_opener(key, old_cursor)
                                        raise
                                    self.sent_in_room[key] = self.sent_by_bot[
                                        bot["id"]
                                    ] = time.monotonic()
                                    if fingerprint is not None:
                                        self._remember_ambient(
                                            bot["id"], receipt["id"], fingerprint
                                        )
                                        if rotating:
                                            designated_check = max(
                                                designated_check,
                                                self.sent_in_room[key]
                                                + OPENER_INTERVAL,
                                            )
                                    if opener and designated:
                                        designated_check = (
                                            self.sent_in_room[key] + OPENER_INTERVAL
                                        )
                                    self.last_message = "Sent in #" + room["name"]
                                    self._record_speech(trace, receipt, "automatic")
                                    if opener:
                                        self._mark_opener(
                                            key,
                                            str(max(int(anchor), int(receipt["id"]))),
                                        )
                                    remember = getattr(gateway, "remember_own", None)
                                    if callable(remember):
                                        remember(channel, receipt["id"])
                                    decision = "Spoke in the selected channel."
                                else:
                                    decision = (
                                        "Skipped a repeated automatic message."
                                        if duplicate
                                        else "The model chose to listen."
                                    )
                                if opener:
                                    self.last_opening = {
                                        "guild_id": room["guild_id"],
                                        "channel_id": channel,
                                        "decision": decision,
                                    }
                    else:
                        decision = selection_note
                    with self.lock:
                        if not event.is_set():
                            self.discussion_counts = {
                                "channels": len(roster),
                                "active_channels": sum(
                                    message_time(str(row["last_active"]))
                                    >= wall - ACTIVE_ROOM_SECONDS
                                    for row in roster.values()
                                ),
                            }
                            self.message = ""
                            self.decision = decision
                    failures, delay = 0, 12
                except Exception as exc:
                    status = getattr(exc, "status", None)
                    if status == 401:
                        raise
                    if status in (403, 404) and channel in roster:
                        del roster[channel]
                        surveys.pop(channel, None)
                        if streaming:
                            gateway.watch_channels(list(roster))
                    failures += 1
                    delay = max(
                        1,
                        float(getattr(exc, "retry_after", 0) or 0),
                        min(120, 4 * 2 ** min(failures, 5)),
                    )
                    with self.lock:
                        if not event.is_set():
                            self.message = error_text(exc)
                if streaming and not failures:
                    gateway.wait_activity(event, delay, ambient_only=True)
                else:
                    event.wait(delay)
        except Exception as exc:
            retryable = (
                retryable
                or getattr(exc, "retryable", False)
                or isinstance(exc, OSError)
                or (getattr(exc, "status", 0) or 0) >= 500
            )
            with self.lock:
                if self.cancel is event:
                    self.phase, self.message = "error", error_text(exc)
                    if getattr(exc, "status", None) == 401:
                        self.bot, self.guilds, self.channels = None, [], {}
        finally:
            presence_stopped.set()
            try:
                if commands is not None:
                    commands.stop.set()
                try:
                    if gateway is not None:
                        gateway.close()
                finally:
                    if api is not None:
                        api.close()
            finally:
                with self.lock:
                    if self.cancel is event:
                        self.cancel = None
                        self.gateway = None
                        self.presence = (
                            "error"
                            if self.phase == "error" and gateway is not None
                            else "offline"
                        )
                        if self.presence == "error":
                            self.presence_message = self.message
                        self.active_channel_id = self.active_guild_id = ""
                        if retryable and self.resume_on_launch and not event.is_set():
                            self._retry_connection()
