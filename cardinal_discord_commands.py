"""Discord summons with conversation context scoped to the invocation."""

from collections import Counter, OrderedDict
import queue
import re
import threading
import time
from urllib.parse import quote

from cardinal_discord_transport import DiscordHTTPError, _INTERACTION_TOKEN
from cardinal_discord_synapses import SYNAPSE_FILENAME
from cardinal_motor_output import speech_only, text_with_axes


DESCRIPTION = "Talk to Cardinal and see the brain activity behind his reply."
MESSAGE_COMMAND = "Ask Cardinal"
MESSAGE_CONTENT_FLAGS = (1 << 18) | (1 << 19)
HISTORY_PERMISSIONS = (1 << 10) | (1 << 16)
HISTORY_QUESTION = re.compile(
    r"\b(earlier|older|history|previously|yesterday|last (?:week|month|year)|scroll back|previous messages?|geçmiş|önceki|dün)\b",
    re.I,
)
# Match only complete requests for an actual Discord post. A question about
# what the cards say, or a second task in the same prompt, goes to the model.
ROOM_LOOKUP = re.compile(
    r"(?:(?:read|show(?: me)?|quote|repeat|summari[sz]e)|what (?:was|is)) "
    r"(?:the )?(?:(?:last|latest|most recent|previous) (?:channel |chat )?(?:post|message)"
    r"|(?:channel|chat) history)(?: (?:here|in (?:this|the) (?:channel|chat|thread)))?"
)
SPEAKER_LOOKUP = re.compile(
    r"what did (?P<speaker><@!?\d+>|@?[\w.-]+) (?P<recent>(?:just|last) )?"
    r"(?:say|post|write)(?P<venue> here| in (?:this|the) (?:channel|chat|thread))?"
)
OPTIONS = [
    {
        "name": "message",
        "description": "What would you like to say to Cardinal?",
        "type": 3,
        "required": True,
        "min_length": 1,
        "max_length": 2000,
    },
    {
        "name": "share",
        "description": "Replies are visible in this chat by default. Choose False for a private reply.",
        "type": 5,
        "required": False,
    },
    {
        "name": "search",
        "description": "Look for these words in earlier messages in this channel.",
        "type": 3,
        "required": False,
        "min_length": 1,
        "max_length": 96,
    },
    {
        "name": "context",
        "description": "Paste a post or excerpt you want Cardinal to use with your request.",
        "type": 3,
        "required": False,
        "min_length": 1,
        "max_length": 2000,
    },
]


def _id(value):
    return (
        isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,19}", value) is not None
    )


def _matches(row, spec):
    if not isinstance(row, dict) or not _id(row.get("id")):
        return False
    options = spec.get("options", [])
    return (
        all(row.get(k) == spec[k] for k in ("type", "name"))
        and row.get("description", "") == spec.get("description", "")
        and all(
            set(row.get(k) or []) == set(spec[k])
            for k in ("integration_types", "contexts")
        )
        and len(row.get("options") or []) == len(options)
        and all(
            remote.get(key, False if key == "required" else None) == value
            for remote, local in zip(row.get("options") or [], options)
            for key, value in local.items()
        )
    )


def register_command(api, *, enable_install):
    app = api.request("GET", "/applications/@me")
    app_id = app["id"]
    if not _id(app_id):
        raise ValueError("Discord returned an invalid application identity.")
    config = app.get("integration_types_config") or {"0": {}}
    if not isinstance(config, dict):
        raise ValueError("Discord returned invalid install settings.")
    if "1" not in config and enable_install:
        user_install = {
            "oauth2_install_params": {
                "scopes": ["applications.commands"],
                "permissions": "0",
            }
        }
        try:
            updated = api.request(
                "PATCH",
                "/applications/@me",
                {"integration_types_config": {**config, "1": user_install}},
            )
        except Exception as exc:
            if getattr(exc, "status", 0) in (400, 401, 403):
                raise ValueError(
                    "Enable User Install under Installation in the Developer Portal, then register /cardinal again."
                ) from None
            raise
        config = updated.get("integration_types_config") or {}
        if updated.get("id") != app_id or "1" not in config:
            raise ValueError(
                "Discord has not confirmed User Install. Check Installation in the Developer Portal."
            )
    types = [i for i in (0, 1) if str(i) in config]
    if not types:
        raise ValueError(
            "Enable an installation context for Cardinal in the Developer Portal."
        )
    spec = {
        "type": 1,
        "name": "cardinal",
        "description": DESCRIPTION,
        "options": OPTIONS,
        "integration_types": types,
        "contexts": [0, 1, 2] if 1 in types else [0, 1],
    }
    path = f"/applications/{app_id}/commands"
    existing = api.request("GET", path)
    ids = {}
    for definition in (
        {
            "name": MESSAGE_COMMAND,
            "type": 3,
            "integration_types": types,
            "contexts": spec["contexts"],
        },
        spec,
    ):
        entry = next((cmd for cmd in existing if _matches(cmd, definition)), None)
        if not entry:
            # POST upserts by type and name and preserves the app's other commands.
            entry = api.request("POST", path, definition)
        if not _matches(entry, definition) or entry.get("application_id") != app_id:
            raise ValueError("Discord did not confirm the global command settings.")
        ids[definition["name"]] = entry["id"]
    message = "Discord confirmed /cardinal and the Ask Cardinal message command."
    if 1 not in types:
        message += " Register the command in Manager to enable Add to My Apps."
    if app.get("interactions_endpoint_url"):
        message += " Clear Interactions Endpoint URL in the Developer Portal to deliver invocations to this Gateway."
    return {
        "registered": True,
        "name": "cardinal",
        "id": ids["cardinal"],
        "message_command_id": ids[MESSAGE_COMMAND],
        "application_id": app_id,
        "options": [option["name"] for option in spec["options"]],
        "message_content_allowed": bool(app.get("flags", 0) & MESSAGE_CONTENT_FLAGS),
        "user_install": 1 in types,
        "gateway_delivery": not bool(app.get("interactions_endpoint_url")),
        "install_url": f"https://discord.com/oauth2/authorize?client_id={app_id}&scope=applications.commands&integration_type=1",
        "message": message,
    }


def _slash_options(data):
    opts = data.get("options") or []
    if (
        data.get("name") != "cardinal"
        or not isinstance(opts, list)
        or not 1 <= len(opts) <= len(OPTIONS)
        or not all(isinstance(o, dict) for o in opts)
    ):
        return None
    by_name = {o.get("name"): o for o in opts}
    message, share = by_name.get("message", {}), by_name.get("share")
    search = by_name.get("search", {})
    terms = search.get("value", "")
    context = by_name.get("context", {})
    excerpt = context.get("value", "")
    if (
        len(by_name) != len(opts)
        or set(by_name) - {"message", "share", "search", "context"}
        or message.get("type") != 3
        or (
            "search" in by_name
            and (
                search.get("type") != 3
                or not isinstance(terms, str)
                or not 1 <= len(terms.strip()) <= 96
            )
        )
        or (
            "context" in by_name
            and (
                context.get("type") != 3
                or not isinstance(excerpt, str)
                or not 1 <= len(excerpt.strip()) <= 2000
            )
        )
        or (
            share is not None
            and (share.get("type") != 5 or type(share.get("value")) is not bool)
        )
    ):
        return None
    return message.get("value"), share, terms.strip(), excerpt.strip()


def _context_row(row, app_id):
    author = row.get("author") or {}
    if not _id(author.get("id")):
        return None
    own = author["id"] == app_id
    body = row.get("content") or ""
    parts = [speech_only(body) if own else body]
    for attachment in (row.get("attachments") or [])[:10]:
        name = attachment.get("filename") or ""
        if name and not (own and name == SYNAPSE_FILENAME):
            parts.append(
                "Attachment: "
                + name
                + (
                    " — " + attachment["description"]
                    if attachment.get("description")
                    else ""
                )
            )
    for embed in (row.get("embeds") or [])[:10]:
        parts.extend(
            embed.get(field) for field in ("title", "description") if embed.get(field)
        )
        for field in (embed.get("fields") or [])[:25]:
            parts.extend(field.get(k) for k in ("name", "value") if field.get(k))
    for sticker in (row.get("sticker_items") or [])[:3]:
        if sticker.get("name"):
            parts.append("Sticker: " + sticker["name"])
    poll = row.get("poll") or {}
    if (poll.get("question") or {}).get("text"):
        parts.append("Poll: " + poll["question"]["text"])
        parts.extend(
            a["poll_media"]["text"]
            for a in (poll.get("answers") or [])
            if (a.get("poll_media") or {}).get("text")
        )
    return {
        "id": row["id"],
        "author_id": author["id"],
        "author": (author.get("global_name") or author.get("username") or "Member")[
            :64
        ],
        "username": author.get("username", ""),
        "nickname": (row.get("member") or {}).get("nick") or "",
        "text": "\n".join(p for p in parts if p).strip()[:2000],
        "is_self": own,
    }


def _selected_message(data, channel, guild, app_id):
    target = data.get("target_id")
    if data.get("name") != MESSAGE_COMMAND or not _id(target):
        return None
    row = ((data.get("resolved") or {}).get("messages") or {}).get(target)
    if (
        not isinstance(row, dict)
        or row.get("id") != target
        or row.get("channel_id") != channel
        or (row.get("guild_id") or guild) != guild
    ):
        return None
    return _context_row(row, app_id)


def _message_lookup(text):
    text = " ".join(text.casefold().split()).strip(" .!?")
    text = re.sub(r"^(?:please |(?:can|could|would) you (?:please )?)", "", text)
    if ROOM_LOOKUP.fullmatch(text):
        return "*"
    match = SPEAKER_LOOKUP.fullmatch(text)
    if match and (
        match["recent"]
        or match["venue"]
        or match["speaker"].startswith(("@", "<@"))
        or match["speaker"] in ("i", "you")
    ):
        return match["speaker"]
    return None


def _matches_speaker(speaker, row, invoker):
    if speaker == "i":
        return row["author_id"] == invoker
    if speaker == "you":
        return row["is_self"]
    if speaker in (f"<@{row['author_id']}>", f"<@!{row['author_id']}>"):
        return True
    return any(
        speaker.lstrip("@") == (row.get(field) or "").casefold()
        for field in ("author", "username", "nickname")
    )


def _missing_message_notice(job, dialogue):
    context, target = job["channel_context"], job["lookup"]
    if (
        not target
        or context["readable"]
        or context["source"] in ("selected", "pasted", "previous_selection")
        or (
            target != "*"
            and any(_matches_speaker(target, row, job["user"]) for row in dialogue[:-1])
        )
    ):
        return None
    reason = {
        "empty": "Discord returned no earlier messages in this channel.",
        "redacted": "Discord returned posts in this channel without readable content.",
        "unavailable": "I don’t have access to this channel’s message history.",
    }.get(context["status"], "I couldn’t retrieve this channel’s messages just now.")
    return (
        reason
        + " Select the post under Apps → Ask Cardinal, or paste it in the /cardinal context field."
    )


def invocation(row, app_id):
    if (
        not isinstance(row, dict)
        or row.get("type") != 2
        or row.get("application_id") != app_id
    ):
        return None
    data = row.get("data") or {}
    guild, channel, interaction = (
        row.get("guild_id", ""),
        row.get("channel_id"),
        row.get("id"),
    )
    selected, excerpt = None, ""
    if data.get("type") == 3:
        selected = _selected_message(data, channel, guild, app_id)
        if selected is None:
            return None
        text, share, terms = "What do you think about the message I selected?", None, ""
    elif data.get("type") == 1:
        options = _slash_options(data)
        if not options:
            return None
        text, share, terms, excerpt = options
    else:
        return None
    member = row.get("member") or {}
    actor = member.get("user") or row.get("user") or {}
    token = row.get("token")
    if (
        not isinstance(text, str)
        or not 1 <= len(text.strip()) <= 2000
        or actor.get("bot")
        or not all(_id(s) for s in (interaction, actor.get("id"), channel))
        or (guild and not _id(guild))
        or not isinstance(token, str)
        or not re.fullmatch(_INTERACTION_TOKEN, token)
    ):
        return None
    permissions = str(row.get("app_permissions") or "0")
    if not permissions.isdecimal() or len(permissions) > 24:
        return None
    perms = int(permissions)
    channel_info = row.get("channel") or {}
    thread = channel_info.get("type") in (10, 11, 12)
    owners = row.get("authorizing_integration_owners") or {}
    installed_on_server = bool(guild and owners.get("0") == guild)
    if share is not None and not share["value"]:
        public = False
    elif not guild:
        public = row.get("context") in (1, 2) or (
            row.get("context") is None and channel_info.get("type") in (1, 3)
        )
    elif installed_on_server:
        public = bool(perms & (8 | (1 << (38 if thread else 11))))
    elif owners.get("1") == actor["id"]:
        # Discord enforces Use External Apps at acknowledgement if it omits the member's effective permissions.
        permissions = member.get("permissions")
        public = permissions is None or (
            str(permissions).isdecimal()
            and len(str(permissions)) <= 24
            and bool(int(permissions) & (8 | (1 << 50)))
        )
    else:
        public = False
    can_read = row.get("context") == 1 and not guild
    actor_perms = str(member.get("permissions") or "")
    required = HISTORY_PERMISSIONS | ((1 << 20) if channel_info.get("type") == 2 else 0)
    actor_can_read = (
        actor_perms.isascii()
        and actor_perms.isdecimal()
        and len(actor_perms) <= 24
        and bool(int(actor_perms) & 8 or int(actor_perms) & required == required)
    )
    if installed_on_server:
        can_read = bool(perms & 8 or perms & required == required) and actor_can_read
    # Authorization for this command is distinct from the bot user's guild membership.
    check_membership = bool(
        guild
        and not installed_on_server
        and owners.get("1") == actor["id"]
        and actor_can_read
    )
    if selected and (data["resolved"]["messages"][selected["id"]].get("flags", 0) & 64):
        public = False
    return {
        "interaction": interaction,
        "token": token,
        "guild": guild,
        "channel": channel,
        "channel_name": str(channel_info.get("name") or "Discord")[:100],
        "user": actor["id"],
        "name": str(actor.get("global_name") or actor.get("username") or "Visitor")[
            :64
        ],
        "text": text.strip(),
        "ephemeral": not public,
        "attach": bool(perms & (8 | (1 << 15))),
        "can_read": can_read,
        "check_membership": check_membership,
        "selected": selected,
        "search": terms,
        "excerpt": excerpt,
    }


class CommandSession:
    def __init__(
        self,
        api,
        app_id,
        cancel,
        speak,
        image,
        share,
        notify,
        record_public=None,
        *,
        report_context=None,
        bot_guild_member=None,
    ):
        self.api, self.app_id, self.cancel = api, app_id, cancel
        self.speak, self.image, self.share, self.notify = speak, image, share, notify
        self.record_public = record_public
        self.report_context = report_context
        self.bot_guild_member = bot_guild_member
        self.seen = OrderedDict()
        self.conversations = OrderedDict()
        self.history_retry_at = 0.0
        self.acks = queue.Queue(maxsize=16)
        self.turns = queue.Queue(maxsize=4)
        self.stop = threading.Event()

    def start(self):
        for name, handler, incoming in (
            ("ack", self.ack, self.acks),
            ("ack", self.ack, self.acks),
            ("reply", self.answer, self.turns),
        ):
            threading.Thread(
                target=self._work,
                args=(handler, incoming),
                daemon=True,
                name="Cardinal Discord command " + name,
            ).start()

    def _work(self, handler, incoming):
        while not (self.stop.is_set() or self.cancel.is_set()):
            try:
                job = incoming.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                handler(job)
            except Exception:
                self.notify("Discord could not complete a command.")
            finally:
                job = None

    def submit(self, row):
        # Called by the Gateway reader. Keep both network and model latency off its heartbeat loop.
        job = invocation(row, self.app_id)
        if (
            not job
            or job["interaction"] in self.seen
            or self.stop.is_set()
            or self.cancel.is_set()
        ):
            return
        job["received"] = time.monotonic()
        self.seen[job["interaction"]] = True
        if len(self.seen) > 2048:
            self.seen.popitem(last=False)
        try:
            self.acks.put_nowait(job)
        except queue.Full:
            self.notify("Discord command acknowledgement queue is full.")

    def ack(self, job):
        if time.monotonic() - job["received"] >= 3 or self.cancel.is_set():
            return
        path = "/interactions/{interaction}/{token}/callback".format(**job)
        if self.turns.full():
            self.api.request(
                "POST",
                path,
                {
                    "type": 4,
                    "data": {
                        "flags": 64,
                        "content": "I'm still answering earlier messages. Try again in a moment.",
                    },
                },
            )
            return
        payload = {"type": 5}
        if job["ephemeral"]:
            payload["data"] = {"flags": 64}
        try:
            self.api.request("POST", path, payload)
        except Exception as exc:
            if (
                job["ephemeral"]
                or getattr(exc, "status", 0) != 403
                or time.monotonic() - job["received"] >= 3
            ):
                raise
            job["ephemeral"] = True
            self.api.request("POST", path, {"type": 5, "data": {"flags": 64}})
        try:
            self.turns.put_nowait(job)
        except queue.Full:
            self.edit(
                job, "I'm still answering earlier messages. Try again in a moment."
            )

    def edit(self, job, text, image=None, fallback=None):
        path = f"/webhooks/{self.app_id}/{job['token']}/messages/@original"
        try:
            return self.api.request(
                "PATCH",
                path,
                {"content": text if image else (fallback or text)},
                synapse_png=image,
            )
        except Exception as exc:
            if image is None or getattr(exc, "status", 0) not in (400, 403, 413):
                raise
            return self.api.request("PATCH", path, {"content": fallback or text})

    def _room_context(self, job):
        """Search or page within the invoking room; never carry channel transcripts between commands."""
        if (
            not job["can_read"]
            and job.get("check_membership")
            and self.bot_guild_member is not None
        ):
            # A user-install interaction's app_permissions describe the interaction.
            # Let Discord evaluate the bot's own channel access only in a known bot guild.
            job["can_read"] = self.bot_guild_member(job["guild"]) is True
        if not job["can_read"]:
            job["history_status"] = "unavailable"
            return []
        if time.monotonic() < self.history_retry_at:
            job["history_status"] = "rate_limited"
            return []
        channel, boundary = job["channel"], job["interaction"]
        selected = job["selected"]
        paths = [
            f"/channels/{channel}/messages?limit=100&around={selected['id']}"
            if selected
            else f"/channels/{channel}/messages?limit=100&before={boundary}"
        ]
        older = bool(job["search"] or HISTORY_QUESTION.search(job["text"]))
        terms = job["search"]
        if older and not terms:
            phrase = re.search(r'["“]([^"”]{2,96})["”]', job["text"])
            if phrase:
                terms = phrase[1]
        fetched = {}
        pages = 0
        deadline = time.monotonic() + 6
        job["history_status"] = "empty"
        try:
            while (
                paths
                and time.monotonic() < deadline
                and not (self.stop.is_set() or self.cancel.is_set())
            ):
                path = paths.pop(0)
                search = "/messages/search?" in path
                try:
                    raw = self.api.request("GET", path)
                except DiscordHTTPError as exc:
                    # A denied search index doesn't revoke an authorized channel read.
                    if search and exc.status in (403, 404):
                        continue
                    raise
                rows = (
                    [
                        r
                        for group in raw.get("messages", [])
                        if isinstance(group, list)
                        for r in group
                    ]
                    if search and isinstance(raw, dict)
                    else raw
                )
                if not isinstance(rows, list):
                    job["history_status"] = "error"
                    break
                valid = [
                    r
                    for r in rows[:100]
                    if isinstance(r, dict)
                    and _id(r.get("id"))
                    and int(r["id"]) < int(boundary)
                    and r.get("channel_id") == channel
                    and (r.get("guild_id") or job["guild"]) == job["guild"]
                    and not (r.get("flags", 0) & 64)
                ]
                added = any(r["id"] not in fetched for r in valid)
                fetched.update((r["id"], r) for r in valid)
                if not search:
                    pages += 1
                if (
                    not search
                    and pages < 4
                    and not selected
                    and older
                    and len(rows) == 100
                    and added
                ):
                    oldest = min((r["id"] for r in valid), key=int)
                    if terms and job["guild"] and path.endswith("before=" + boundary):
                        paths.append(
                            f"/guilds/{job['guild']}/messages/search?channel_id={channel}&max_id={oldest}"
                            + "&limit=10&content="
                            + quote(terms, safe="")
                        )
                    paths.append(
                        f"/channels/{channel}/messages?limit=100&before={oldest}"
                    )
                if search and valid:
                    break
        except DiscordHTTPError as exc:
            if exc.status in (401, 403, 404):
                job["can_read"] = False
                job["history_status"] = "unavailable"
                return []
            if exc.status == 429:
                self.history_retry_at = time.monotonic() + max(1, exc.retry_after)
                job["history_status"] = "rate_limited"
            else:
                job["history_status"] = "error"
        except (OSError, RuntimeError, ValueError):
            job["history_status"] = "error"
        readable = [
            m
            for row in sorted(fetched.values(), key=lambda r: int(r["id"]))
            if (m := _context_row(row, self.app_id)) and m["text"]
        ]
        if readable:
            complete = (
                len(fetched) == len(readable) and job["history_status"] == "empty"
            )
            job["history_status"] = "available" if complete else "partial"
        elif fetched and job["history_status"] == "empty":
            job["history_status"] = "redacted"
        return readable

    @staticmethod
    def _conversation_key(job, private):
        return job["guild"], job["channel"], job["user"], private, job["can_read"]

    def _remember(self, job, question, answer, post, fallback=None):
        if (
            not isinstance(post, dict)
            or not _id(post.get("id"))
            or post.get("channel_id") != job["channel"]
            or post.get("content") not in (answer, fallback or answer)
            or (post.get("author") or {}).get("id") != self.app_id
        ):
            return
        key = self._conversation_key(
            job, job["ephemeral"] or bool(post.get("flags", 0) & 64)
        )
        now = time.monotonic()
        previous = self.conversations.pop(key, None)
        active = previous if previous and previous[0] > now else None
        turns = active[1][-6:] if active else []
        reference = job.get("explicit_source")
        if reference:
            pinned = (question["id"], reference)
        else:
            pinned = active[2] if active else None
            if pinned and not any(t["id"] == pinned[0] for t in turns):
                pinned = None
        turns = [
            *turns,
            question,
            {
                "id": post["id"],
                "author": "Cardinal",
                "author_id": self.app_id,
                "is_self": True,
                "text": answer,
            },
        ]
        self.conversations[key] = (now + 30 * 60, turns, pinned)
        while (
            len(self.conversations) > 128
            or next(iter(self.conversations.values()))[0] <= now
        ):
            self.conversations.popitem(last=False)

    def _dialogue(self, job):
        room = self._room_context(job)
        # Fit relevant older posts alongside recent conversation in a finite decoder window.
        query = set(re.findall(r"\w+", (job["search"] or job["text"]).casefold()))
        terms = {
            r["id"]: query.intersection(re.findall(r"\w{3,}", r["text"].casefold()))
            for r in room
        }
        frequencies = Counter(term for hits in terms.values() for term in hits)
        relevant = sorted(
            (r for r in room[:-4] if terms[r["id"]]),
            key=lambda r: (
                sum(1 / frequencies[t] for t in terms[r["id"]]),
                int(r["id"]),
            ),
            reverse=True,
        )[:4]
        job["lookup"] = target = _message_lookup(job["text"])
        retrieved = None
        if target and room:
            retrieved = next(
                (
                    row
                    for row in reversed(room)
                    if target == "*" or _matches_speaker(target, row, job["user"])
                ),
                None,
            )
        elif job["search"] or HISTORY_QUESTION.search(job["text"]):
            # Recent posts may be the best (or only) match in a quiet channel.
            matches = [r for r in room if terms[r["id"]]]
            if matches:
                retrieved = max(
                    matches,
                    key=lambda r: (
                        sum(1 / frequencies[t] for t in terms[r["id"]]),
                        int(r["id"]),
                    ),
                )
        if retrieved:
            relevant = [
                retrieved,
                *[r for r in relevant if r["id"] != retrieved["id"]][:3],
            ]
        history = {r["id"]: r for r in (*relevant, *room[-(10 - len(relevant)) :])}
        # Discord does not include the slash question in its GET message history.
        # Restore the invoker's own exchanges, never a different audience's private turns.
        memo = self.conversations.get(self._conversation_key(job, job["ephemeral"]))
        if memo and memo[0] <= time.monotonic():
            memo = None
        if memo:
            for turn in memo[1]:
                if int(turn["id"]) < int(job["interaction"]):
                    history.setdefault(turn["id"], turn)
        selected = job["selected"]
        if selected:
            source = dict(selected, source="selected")
        elif job.get("excerpt"):
            source = {
                "id": "excerpt:" + job["interaction"],
                "author": job["name"],
                "author_id": job["user"],
                "text": job["excerpt"],
                "is_self": False,
                "source": "pasted",
            }
        else:
            source = None
        job["explicit_source"] = source
        earlier = memo[2] if memo and not source else None
        important = {r["id"] for r in relevant}
        latest = sorted(
            (r for r in history.values() if r["id"] not in important),
            key=lambda r: int(r["id"]),
        )
        context = sorted(
            [*relevant, *latest[-(10 - len(relevant)) :]], key=lambda r: int(r["id"])
        )
        if source:
            context = [r for r in context if r["id"] != source["id"]]
            context.append(source)
        elif earlier and int(earlier[0]) < int(job["interaction"]):
            # Restore the source next to the question about it. A later unrelated
            # question still has the last word, and the reference expires with its turn.
            context = [r for r in context if r["id"] != earlier[1]["id"]]
            ix = next(
                (i for i, r in enumerate(context) if int(r["id"]) >= int(earlier[0])),
                len(context),
            )
            context.insert(ix, earlier[1])
        reference = None
        origin = "history" if room else "none"
        if source:
            reference, origin = source, source["source"]
        elif retrieved:
            reference = retrieved
        elif earlier:
            reference, origin = earlier[1], "previous_selection"
        job["source_id"] = reference["id"] if reference else None
        included = sum(1 for entry in context if entry["id"] in terms)
        job["channel_context"] = {
            "status": job["history_status"],
            "readable": included,
            "source": origin,
        }
        question = {
            "id": job["interaction"],
            "author_id": job["user"],
            "author": job["name"],
            "is_self": False,
            "text": job["text"]
            + ("\nSearch terms: " + job["search"] if job["search"] else ""),
        }
        return [*context, question]

    def answer(self, job):
        if (
            self.cancel.is_set()
            or self.stop.is_set()
            or time.monotonic() - job["received"] > 14 * 60
        ):
            return
        if job["selected"] and not job["selected"]["text"]:
            self.edit(job, "Discord supplied no readable content for that message.")
            return
        dialogue = self._dialogue(job)
        if self.cancel.is_set() or self.stop.is_set():
            return
        payload = {
            "direct": True,
            "venue": "guild" if job["guild"] else "dm",
            "guild_id": job["guild"],
            "channel_id": job["channel"],
            "channel": job["channel_name"],
            "bot_id": self.app_id,
            "addressed_message_id": job["interaction"],
            "messages": dialogue,
            "channel_context": job["channel_context"],
        }
        if self.report_context is not None:
            self.report_context(dict(job["channel_context"]))
        notice = _missing_message_notice(job, dialogue)
        if notice:
            self.edit(job, notice)
            self.notify("Reported the channel history available to /cardinal.")
            return
        if job["source_id"]:
            payload["selected_message_id"] = job["source_id"]
        try:
            reply, trace = self.speak(payload)
        except Exception:
            reply, trace = None, None
        if self.cancel.is_set() or self.stop.is_set():
            return
        if not isinstance(reply, str) or not reply.strip():
            self.edit(job, "I couldn't finish that reply. Please try again.")
            return
        try:
            attachment = self.image(trace, self.share and job["attach"])
        except Exception:
            attachment = None
        text = reply.strip()[:2000]
        fallback = text_with_axes(text, trace) if self.share else text
        post = self.edit(job, text, attachment, fallback)
        self._remember(job, dialogue[-1], text, post, fallback)
        if (
            job["guild"]
            and not job["ephemeral"]
            and self.record_public
            and isinstance(post, dict)
            and post.get("channel_id") == job["channel"]
            and post.get("content") in (text, fallback)
            and _id(post.get("id"))
            and (post.get("author") or {}).get("id") == self.app_id
            and not (post.get("flags", 0) & 64)
        ):
            receipt = {
                "id": post["id"],
                "channel_id": job["channel"],
                "guild_id": job["guild"],
                "url": "https://discord.com/channels/{}/{}/{}".format(
                    job["guild"], job["channel"], post["id"]
                ),
            }
            if attachment:
                for file in post.get("attachments") or []:
                    if (
                        file.get("filename") == SYNAPSE_FILENAME
                        and _id(file.get("id"))
                        and file.get("size") == len(attachment)
                    ):
                        receipt["attachment"] = {
                            k: file[k] for k in ("id", "filename", "size")
                        }
                        break
            self.record_public(trace, receipt)
        self.notify(
            "Answered " + (MESSAGE_COMMAND if job["selected"] else "/cardinal") + "."
        )
