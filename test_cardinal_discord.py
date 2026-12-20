import json
import threading
import time
import unittest
from uuid import uuid4
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from cardinal_discord import (
    DISCORD_EPOCH,
    DiscordResident,
    TEXT_PERMISSIONS,
    checked_settings,
    read_speech_archive,
    routes,
    writable_channels,
    write_speech_archive,
)
from cardinal_discord_synapses import (
    SYNAPSE_FILENAME,
    render_reply_activity,
    render_synapses,
)


def human(content, message_id="991", mentions=()):
    return {
        "id": message_id,
        "author": {"id": "66", "username": "Guest"},
        "content": content,
        "mentions": [{"id": target} for target in mentions],
    }


def discord_id(unix_time, sequence=1):
    return str((int((unix_time - DISCORD_EPOCH) * 1000) << 22) + sequence)


class Api:
    def __init__(self):
        self.calls = []
        self.history = {
            "12": [human("private topic here")],
            "13": [human("another room")],
            "22": [human("hello Cardinal", mentions=["90"])],
        }
        self.messages = []
        self.attachments = []
        self.attach_permission = True
        self.bot = True
        self.closes = 0

    def request(self, method, path, body=None, *, synapse_png=None):
        self.calls.append((method, path))
        if method == "POST":
            if path.endswith("/typing"):
                return None
            self.messages.append((path, body))
            result = {
                "id": str(999 + len(self.messages)),
                "channel_id": path.split("/")[2],
                "author": {"id": "90", "bot": True},
                "content": body["content"],
            }
            if synapse_png:
                self.attachments.append(synapse_png)
                result["attachments"] = [
                    {
                        "id": "309",
                        "filename": SYNAPSE_FILENAME,
                        "size": len(synapse_png),
                    }
                ]
            return result
        if path == "/users/@me":
            return {"id": "90", "username": "Resident", "bot": self.bot}
        if path.startswith("/users/@me/guilds?"):
            return [{"id": "1", "name": "First"}, {"id": "2", "name": "Second"}]
        parts = path.split("/")
        if parts[1] == "channels":
            return self.history[parts[2]]
        if parts[1] == "guilds":
            guild = parts[2]
            if parts[3] == "roles":
                return [
                    {
                        "id": guild,
                        "permissions": str(
                            TEXT_PERMISSIONS
                            | ((1 << 15) if self.attach_permission else 0)
                        ),
                    }
                ]
            if parts[3] == "members":
                return {"roles": []}
            if parts[3] == "channels":
                return [
                    {
                        "id": channel,
                        "guild_id": guild,
                        "name": "channel-" + channel,
                        "type": 0,
                        "last_message_id": str(
                            max((int(m["id"]) for m in rows), default=0)
                        ),
                    }
                    for channel, rows in self.history.items()
                    if channel.startswith(guild)
                ]
        raise AssertionError(path)

    def close(self):
        self.closes += 1


class Steps:
    def __init__(self, ticks):
        self.ticks = ticks
        self.delays = []

    def is_set(self):
        return len(self.delays) >= self.ticks

    def wait(self, delay):
        self.delays.append(delay)


class ChannelHistoryApi(Api):
    def request(self, method, path, body=None, **kwargs):
        result = super().request(method, path, body, **kwargs)
        if method == "POST" and path.endswith("/messages"):
            result["id"] = discord_id(time.time(), len(self.messages))
            self.history[result["channel_id"]].append(result)
        return result


class Gateway:
    def __init__(self, api, on_state):
        self.change = on_state
        self.user_id = "90"
        self.online = self.failed = False

    def start(self):
        self.online = True
        self.change("ready", "")

    def close(self):
        self.online = False
        self.change("stopped", "")


class DiscordWorkerTests(unittest.TestCase):
    def setUp(self):
        # The compact snowflake IDs in the API fixtures were created at Discord's epoch.
        clock = patch("cardinal_discord.time.time", return_value=float(DISCORD_EPOCH))
        self.wall = clock.start()
        self.addCleanup(clock.stop)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.api = Api()
        self.calls = []
        self.choose = "22"
        self.reply = "Generated message @everyone"
        self.manager = DiscordResident(
            self.temp.name, lambda: self.api, self.model, gateway_factory=Gateway
        )
        self.addCleanup(self.manager.close)

    def model(self, kind, payload):
        self.calls.append((kind, payload))
        return self.choose if kind == "choose" else self.reply

    def save(self, mode="roam", allowed=None):
        self.manager.run(
            "save",
            {
                "settings": {
                    "mode": mode,
                    "guild_id": "1",
                    "channel_id": "12",
                    "allowed": allowed
                    if allowed is not None
                    else {"1": ["12"], "2": ["22"]},
                }
            },
        )

    def worker(self, ticks=1):
        event = Steps(ticks)
        self.manager.cancel = event
        self.manager._worker(event, self.manager.settings)
        return event

    def test_typed_draft_never_creates_discord_transport_and_is_not_saved(self):
        self.manager.transport_factory = lambda: self.fail(
            "typed draft attempted Discord access"
        )
        status = self.manager.run(
            "draft", {"text": "a private message", "context": "friendly"}
        )
        self.assertEqual(status["draft"], self.reply)
        self.assertEqual(
            self.calls,
            [("draft", {"conversation": "a private message", "direction": "friendly"})],
        )
        self.assertNotIn("draft", self.manager.status())
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_content_diagnostic_counts_only_ordinary_unmentioned_messages_in_allowed_room(
        self,
    ):
        self.save(allowed={"1": ["12"]})
        api = Mock()
        api.request.side_effect = [
            {"id": "90", "flags": 1 << 19},
            [
                {**human("visible"), "channel_id": "12"},
                {**human(""), "channel_id": "12"},
                {**human("ping", mentions=["90"]), "channel_id": "12"},
                {**human("wrong room"), "channel_id": "13"},
                {**human("hook"), "channel_id": "12", "webhook_id": "9"},
                {
                    **human("reply"),
                    "channel_id": "12",
                    "author": {"id": "90", "bot": True},
                },
            ],
        ]
        self.manager.transport_factory = lambda: api
        self.assertEqual(
            self.manager.run("check_context"),
            {
                "message_content_allowed": True,
                "channels_checked": 1,
                "ordinary_messages": 2,
                "readable_text": 1,
            },
        )
        self.assertEqual(
            [c.args for c in api.request.call_args_list],
            [("GET", "/applications/@me"), ("GET", "/channels/12/messages?limit=12")],
        )
        api.close.assert_called_once()

    def test_enabling_context_verifies_only_single_grant_and_preserves_idle_gateway(
        self,
    ):
        api = Mock()
        self.manager.transport_factory = lambda: api
        old = 1 << 17
        grant = 1 << 19
        api.request.side_effect = [
            {"id": "90", "flags": old},
            {},
            {"id": "90", "flags": old | grant},
        ]
        with patch.object(self.manager, "_start") as start:
            self.assertTrue(
                self.manager.run("enable_context")["command"]["message_content_allowed"]
            )
            start.assert_not_called()
        self.assertEqual(
            api.request.call_args_list[1].args,
            ("PATCH", "/applications/@me", {"flags": old | grant}),
        )
        self.assertEqual(
            api.request.call_args_list[1].kwargs, {"current_app_flags": old}
        )
        for app in (
            {"flags": old, "approximate_guild_count": 105},
            {"flags": old, "bot": {"public_flags": 1 << 16}},
        ):
            api.request.reset_mock()
            api.request.side_effect = [{"id": "90", **app}]
            with self.assertRaisesRegex(ValueError, "approval"):
                self.manager.run("enable_context")
            api.request.assert_called_once_with("GET", "/applications/@me")

    def test_start_and_route_edits_survive_relaunch_until_operator_stops(self):
        def new_manager():
            resident = DiscordResident(
                self.temp.name, lambda: self.api, self.model, gateway_factory=Gateway
            )
            resident._worker = lambda event, settings: event.wait(3)
            self.addCleanup(resident.close)
            return resident

        self.save()
        first = new_manager()
        first.restore_session()
        self.assertFalse(first.status()["running"])
        first.run("start")
        self.assertTrue(first.status()["resume_on_launch"])
        first.close()
        restored = new_manager()
        restored.restore_session()
        self.assertTrue(restored.status()["running"])
        restored.run("save", {"settings": restored.settings})
        self.assertTrue(restored.status()["running"])
        restored.run("save", {"settings": dict(restored.settings, mode="fixed")})
        self.assertTrue(restored.status()["running"])
        self.assertEqual(
            restored.run("channels", {"guild_id": "2"})["phase"], "connecting"
        )
        restored.close()
        again = new_manager()
        again.restore_session()
        self.assertTrue(again.status()["running"])
        again.run("start")
        again.run("stop")
        self.assertFalse(new_manager().status()["resume_on_launch"])

    def test_transient_startup_outage_retries_and_operator_stop_cancels_pending_reconnect(
        self,
    ):
        self.manager.persist_session(self.manager.settings, True)

        class Timer:
            def __init__(self, seconds, callback):
                self.seconds, self.callback, self.cancelled = seconds, callback, False

            def cancel(self):
                self.cancelled = True

            def start(self):
                pass

        def unavailable():
            raise ConnectionError()

        self.manager.transport_factory = unavailable
        with patch("cardinal_discord.threading.Timer", Timer):
            self.manager.restore_session()
            self.manager.thread.join(2)
            first = self.manager.reconnect_timer
            self.assertEqual(first.seconds, 5)
            self.assertTrue(self.manager.status()["running"])
            first.callback()
            self.manager.thread.join(2)
            retry = self.manager.reconnect_timer
            self.assertEqual(retry.seconds, 10)
            self.manager.run("stop")
            self.assertTrue(retry.cancelled)
            retry.callback()
            self.assertFalse(self.manager.status()["running"])

    def test_quiet_gateway_renews_brain_only_while_authenticated_and_recovers_from_outage(
        self,
    ):
        event = threading.Event()
        stopped = Steps(6)
        gateway = Gateway(self.api, lambda *_: None)
        self.manager.gateway, self.manager.cancel = gateway, event
        self.addCleanup(event.set)
        attempts = []

        def renew(counts):
            self.assertEqual(counts["pending_inputs"], 0)
            attempts.append(len(stopped.delays))
            if len(attempts) == 1:
                raise OSError("brain restarting")

        def advance(delay):
            stopped.delays.append(delay)
            i = len(stopped.delays)
            gateway.online = i != 4
            gateway.user_id = "99" if i == 1 else "90"

        stopped.wait = advance
        self.manager._keep_imagination_online(stopped, event, gateway, "90", renew)
        self.assertEqual(stopped.delays, [5, 5, 15, 60, 5, 60])
        self.assertEqual(attempts, [2, 3, 5])
        self.assertEqual(self.api.messages, [])
        self.manager.cancel = None
        self.manager._keep_imagination_online(Steps(1), event, gateway, "90", renew)
        self.assertEqual(attempts, [2, 3, 5])

    def test_permissions_include_overwrites_and_ignore_other_channel_types(self):
        roles = [
            {"id": "1", "permissions": str(TEXT_PERMISSIONS)},
            {"id": "4", "permissions": "0"},
        ]
        overwrites = [
            {"id": "1", "type": 0, "deny": "2048", "allow": "0"},
            {"id": "4", "type": 0, "deny": "0", "allow": "2048"},
        ]
        channel = {
            "id": "12",
            "name": "text",
            "type": 0,
            "permission_overwrites": overwrites,
        }
        member = {"roles": ["4"]}
        self.assertEqual(
            writable_channels("1", "90", roles, member, [channel])[0]["id"], "12"
        )
        overwrites.append({"id": "90", "type": 1, "deny": "1024", "allow": "0"})
        self.assertEqual(writable_channels("1", "90", roles, member, [channel]), [])
        roles[1]["permissions"] = "8"
        self.assertEqual(
            writable_channels(
                "1",
                "90",
                roles,
                member,
                [dict(channel, type=2), dict(channel, guild_id="2"), channel],
            )[0]["id"],
            "12",
        )

    def test_selection_saved_without_contents_and_does_not_start_on_load(self):
        self.save()
        other = DiscordResident(
            self.temp.name, lambda: self.fail("unexpected connection"), self.model
        )
        self.assertEqual(other.status()["settings"], self.manager.settings)
        self.assertFalse(other.status()["running"])
        self.assertEqual(
            json.loads(other.path.read_text()),
            {**self.manager.settings, "resume_on_launch": False},
        )
        r = self.manager.settings
        self.assertEqual(routes(dict(r, mode="fixed")), {"1": ["12"]})
        self.assertEqual(routes(dict(r, mode="server")), {"1": ["12"]})
        with self.assertRaises(ValueError):
            checked_settings(dict(r, channel_id="../other"))

    def test_refresh_requires_bot_credential(self):
        self.api.bot = False
        with self.assertRaisesRegex(ValueError, "bot token"):
            self.manager.run("refresh")
        self.assertEqual(self.api.calls, [("GET", "/users/@me")])
        self.assertEqual(self.api.closes, 1)

    def test_channel_draft_only_reads_explicit_destination_and_never_posts(self):
        self.save()
        with self.assertRaises(ValueError):
            self.manager.run("draft", {"guild_id": "1", "channel_id": "13"})
        self.assertEqual(self.api.calls, [])
        self.manager.run("draft", {"guild_id": "1", "channel_id": "12"})
        self.assertIn("private topic here", self.calls[-1][1]["conversation"])
        self.assertNotIn("another room", self.calls[-1][1]["conversation"])
        self.assertEqual(self.api.messages, [])

    def test_roaming_uses_selected_channel_only_and_suppresses_pings_and_repeats(self):
        self.save()
        self.worker(2)
        choices = self.calls[0][1]["channels"]
        self.assertEqual({r["id"] for r in choices}, {"12", "22"})
        self.assertNotIn("private topic", repr(choices))
        speak = [payload for kind, payload in self.calls if kind == "speak"]
        self.assertEqual(len(speak), 1)
        self.assertTrue(speak[0]["direct"])
        self.assertEqual([m["text"] for m in speak[0]["messages"]], ["hello Cardinal"])
        self.assertEqual(len(self.api.messages), 1)
        self.assertEqual(self.api.messages[0][0], "/channels/22/messages")
        self.assertEqual(self.api.messages[0][1]["allowed_mentions"], {"parse": []})
        self.assertTrue(self.api.messages[0][1]["enforce_nonce"])

    def test_routing_reads_each_fresh_enabled_room_and_shares_only_aggregates(self):
        self.save(allowed={"1": ["12", "13"], "2": ["22"]})
        self.choose = None
        moment = [1000.0]
        manager = self.manager

        class SurveySteps(Steps):
            def wait(self, delay):
                super().wait(delay)
                moment[0] += 61

        event = SurveySteps(4)
        manager.cancel = event
        self.api.history["12"] = [
            human("a private question?", "991"),
            human("just a thought", "990"),
        ]
        with patch("cardinal_discord.time.monotonic", side_effect=lambda: moment[0]):
            manager._worker(event, manager.settings)
        visits = [path for method, path in self.api.calls if "/messages?limit=" in path]
        self.assertEqual(len(visits), 3)
        self.assertEqual({path.split("/")[2] for path in visits}, {"12", "13", "22"})
        options = self.calls[-1][1]["channels"]
        self.assertEqual(
            next(room for room in options if room["id"] == "12")["discussion"],
            {"posts": 2, "people": 1, "questions": 1},
        )
        self.assertNotIn("a private question", repr(self.calls))
        self.assertFalse(self.api.messages)

    def test_model_cannot_select_unapproved_channel_or_dm(self):
        self.save(mode="server", allowed={"1": ["12", "13"]})
        self.worker()
        self.assertEqual(self.api.messages, [])
        self.assertTrue(
            all(
                path.split("/")[2] in ("12", "13")
                for _, path in self.api.calls
                if path.startswith("/channels/")
            )
        )
        self.assertEqual([r["id"] for r in self.calls[0][1]["channels"]], ["12", "13"])

    def test_revoked_channel_is_rejected_before_reading_any_discussions(self):
        self.save(allowed={"1": ["14"]})
        self.worker()
        self.assertEqual(self.manager.status()["phase"], "error")
        self.assertFalse(
            any(path.startswith("/channels/") for _, path in self.api.calls)
        )

    def test_bot_or_webhook_or_unreadable_latest_message_never_starts_a_loop(self):
        self.save(mode="fixed")
        for latest in [
            dict(human(""), author={"id": "90", "bot": True}),
            dict(human("other"), author={"id": "79", "bot": True}),
            dict(human("webhook"), webhook_id="111"),
            human(""),
        ]:
            self.api.history["12"] = [latest, human("older message", "990")]
            self.worker()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.api.messages, [])

    def test_stop_cancels_inflight_generation_without_posting(self):
        self.save(mode="fixed")
        entered, release = threading.Event(), threading.Event()

        def delayed(kind, payload):
            entered.set()
            release.wait(3)
            return "obsolete draft"

        self.manager.model = delayed
        try:
            self.manager.run("start")
            self.assertTrue(entered.wait(2))
            self.assertFalse(self.manager.run("stop")["running"])
        finally:
            release.set()
            self.manager.thread.join(3)
        self.assertFalse(self.manager.thread.is_alive())
        self.assertEqual(self.api.messages, [])
        self.assertEqual(self.api.closes, 1)

    def test_addressed_message_survives_intervening_bot_and_human_activity(self):
        self.save(mode="fixed")
        self.api.history["12"] = [
            human("question for the resident", "60", ["90"]),
            dict(human("automatic", "61"), author={"id": "79", "bot": True}),
            human("unrelated comment", "62"),
        ]
        self.worker()
        self.assertTrue(self.calls[-1][1]["direct"])
        self.assertEqual(
            self.calls[-1][1]["messages"][-1]["text"], "question for the resident"
        )
        self.api.history["12"].append(human("someone else", "63"))
        self.worker()
        self.assertEqual(len(self.api.messages), 1)

    def test_new_mention_uses_short_reply_interval_after_an_unsolicited_post(self):
        self.save(mode="fixed")
        with patch("cardinal_discord.time.monotonic", return_value=100):
            self.worker()
        self.api.history["12"].append(human("new direct question", "992", ["90"]))
        with patch("cardinal_discord.time.monotonic", return_value=105):
            self.worker()
        self.assertEqual(len(self.api.messages), 1)
        with patch("cardinal_discord.time.monotonic", return_value=113):
            self.worker()
        self.assertEqual(len(self.api.messages), 2)
        self.assertTrue(self.calls[-1][1]["direct"])

    def test_rate_limited_post_waits_then_retries_with_same_nonce(self):
        self.save(mode="fixed")
        original = self.api.request
        attempts = []

        def request(method, path, body=None):
            if method == "POST":
                attempts.append(body["nonce"])
                if len(attempts) == 1:
                    error = RuntimeError("private server response")
                    error.status, error.retry_after = 429, 45
                    raise error
            return original(method, path, body)

        self.api.request = request
        steps = self.worker(2)
        self.assertEqual(steps.delays[0], 45)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])
        self.assertEqual(len(self.api.messages), 1)

    def test_lost_response_cannot_duplicate_a_post(self):
        self.save(mode="fixed")
        original = self.api.request
        attempts = []

        def request(method, path, body=None):
            if method == "POST":
                attempts.append(body["nonce"])
                raise OSError("network dropped after accepting the message")
            return original(method, path, body)

        self.api.request = request
        self.worker(2)
        self.worker()
        self.assertEqual(len(attempts), 1)

    def test_test_message_verifies_single_post_and_never_uses_model_for_written_text(
        self,
    ):
        self.manager.model = lambda *args: self.fail("explicit text called the model")
        data = {
            "request_id": str(uuid4()),
            "guild_id": "2",
            "channel_id": "22",
            "text": "Hello.",
        }
        result = self.manager.run("send_test", data)
        self.assertTrue(result["rest_verified"])
        self.assertEqual(result["presence"], "offline")
        self.assertFalse(result["running"])
        self.assertEqual(
            result["test_message"],
            {
                "id": "1000",
                "guild_id": "2",
                "channel_id": "22",
                "author_id": "90",
                "url": "https://discord.com/channels/2/22/1000",
                "content": "Hello.",
            },
        )
        self.assertEqual(
            self.manager.run("send_test", data)["test_message"], result["test_message"]
        )
        with self.assertRaises(ValueError):
            self.manager.run("send_test", {**data, "text": "a different post"})
        self.assertEqual(len(self.api.messages), 1)
        self.assertEqual(self.api.messages[0][1]["allowed_mentions"], {"parse": []})

    def test_test_message_rejects_wrong_guild_or_an_unverified_receipt(self):
        data = {"request_id": str(uuid4()), "guild_id": "2", "channel_id": "12"}
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.manager.run("send_test", data)
        self.assertFalse(self.api.messages)
        self.assertFalse(self.calls)
        original = self.api.request

        def wrong_account(method, path, body=None):
            receipt = original(method, path, body)
            if method == "POST":
                receipt["author"]["id"] = "99"
            return receipt

        self.api.request = wrong_account
        data["channel_id"] = "22"
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "unconfirmed"):
                self.manager.run("send_test", data)
        self.assertEqual(len(self.api.messages), 1)
        self.assertIsNone(self.manager.status()["test_message"])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][1]["channel_id"], "22")

    def test_rest_identity_and_gateway_identity_must_match_before_auto_chat(self):
        self.save()

        def wrong(api, callback):
            gateway = Gateway(api, callback)
            gateway.user_id = "99"
            return gateway

        self.manager.gateway_factory = wrong
        self.worker()
        result = self.manager.status()
        self.assertTrue(result["rest_verified"])
        self.assertEqual(result["presence"], "error")
        self.assertFalse(result["running"])
        self.assertEqual(self.api.messages, [])

    def test_test_message_reads_back_only_the_id_returned_by_discord(self):
        original = self.api.request
        link = "/channels/12/messages/1000"
        fetched = []

        def sparse(method, path, body=None):
            if method == "GET" and path == link:
                fetched.append(path)
                return {
                    "id": "1000",
                    "channel_id": "12",
                    "author": {"id": "90"},
                    "content": "confirmed",
                }
            receipt = original(method, path, body)
            return {"id": receipt["id"]} if method == "POST" else receipt

        self.api.request = sparse
        data = {
            "request_id": str(uuid4()),
            "guild_id": "1",
            "channel_id": "12",
            "text": "confirmed",
        }
        self.assertEqual(
            self.manager.run("send_test", data)["test_message"]["id"], "1000"
        )
        self.assertEqual(fetched, [link])

    def test_stop_closes_gateway_during_handshake(self):
        self.save()
        entered, released = threading.Event(), threading.Event()

        class BlockedGateway(Gateway):
            def start(self):
                entered.set()
                released.wait(3)

            def close(self):
                released.set()
                super().close()

        self.manager.gateway_factory = BlockedGateway
        self.manager.run("start")
        try:
            self.assertTrue(entered.wait(2))
            initial = self.manager.status()
            self.assertEqual(initial["presence"], "connecting")
            self.assertTrue(initial["rest_verified"])
            stopped = self.manager.run("stop")
            self.assertTrue(released.is_set())
            self.assertEqual(stopped["presence"], "offline")
        finally:
            released.set()
            self.manager.thread.join(3)
        self.assertEqual(self.api.messages, [])

    def traced_model(self):
        snapshot = {
            "resident": "Demo",
            "model": "Decoder",
            "conditioning": "numeric",
            "body_connected": True,
            "motor": {"posture": "standing"},
            "motor_used": True,
            "private": "Never include this history",
            "neuro_step": 7,
            "fired_synapses": {
                "available": True,
                "stale": False,
                "step": 7,
                "window_ms": 50.0,
                "captured_at": time.time(),
                "node_count": 140000,
                "fly_nodes": 139255,
                "sample_limit": 32,
                "sampled_count": 2,
                "candidate_count": 50,
                "eligible_in_sample": 2,
                "scope": "sampled recurrent graph",
                "sampling": "stratified CSR",
                "source": "snntorch.Leaky",
                "edges": [
                    {
                        "source": 3,
                        "target": 9,
                        "source_spikes": 2,
                        "weight": 0.5,
                        "release": 0.8,
                        "current": 0.4,
                    },
                    {
                        "source": 9,
                        "target": 139501,
                        "source_spikes": 1,
                        "weight": -0.5,
                        "release": 0.5,
                        "current": -0.25,
                    },
                ],
            },
            "regulation": {
                "valence": 0.4,
                "arousal": 0.3,
                "affiliation": 0.25,
                "exploration": 0.6,
                "joy": 0.84,
                "fear": 0.07,
                "curiosity": 0.42,
            },
        }

        class Traced:
            def __call__(inner, kind, payload):
                return self.model(kind, payload)

            def speak_with_trace(inner, payload):
                return self.model("speak", payload), snapshot

        self.manager.model = Traced()
        return snapshot

    def test_graph_bound_to_actual_confirmed_model_output_and_not_a_later_snapshot(
        self,
    ):
        snapshot = self.traced_model()
        self.save(mode="fixed")
        self.worker()
        status = self.manager.status()
        first = status["last_speech_trace"]
        self.assertEqual(first["trigger"], "automatic")
        self.assertEqual(first["message_id"], "1000")
        self.assertEqual(first["channel_id"], "12")
        self.assertNotIn("Signal graph", self.api.messages[0][1]["content"])
        self.assertNotIn("private topic", repr(first))
        self.assertNotIn("Never include", repr(first))
        snapshot["regulation"]["valence"] = 0.8
        first["trace"]["regulation"]["valence"] = -1
        self.assertEqual(
            self.manager.status()["last_speech_trace"]["trace"]["regulation"][
                "valence"
            ],
            0.4,
        )
        data = {
            "request_id": str(uuid4()),
            "guild_id": "2",
            "channel_id": "22",
            "include_signal_graph": True,
        }
        result = self.manager.run("send_test", data)
        self.assertEqual(self.calls[-1][1]["messages"], [])
        self.assertEqual(self.calls[-1][1]["purpose"], "connection_test")
        self.assertEqual(self.api.messages[-1][1]["content"], self.reply)
        self.assertEqual(result["test_message"]["attachment"]["id"], "309")
        self.assertEqual(
            result["last_speech_trace"]["attachment"],
            result["test_message"]["attachment"],
        )
        self.assertEqual(
            self.api.attachments, [render_synapses(snapshot["fired_synapses"])]
        )
        self.assertTrue(self.api.attachments[0].startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(
            result["last_speech_trace"]["message_id"], result["test_message"]["id"]
        )
        self.assertEqual(
            result["last_speech_trace"]["trace"]["regulation"]["valence"], 0.8
        )
        self.assertEqual(len(self.manager.run("send_test", data)["speech_traces"]), 2)
        result = self.manager.run(
            "send_test",
            {**data, "request_id": str(uuid4()), "text": "operator composed"},
        )
        self.assertEqual(len(result["speech_traces"]), 2)
        self.assertEqual(self.api.messages[-1][1]["content"], "operator composed")
        self.assertEqual(len(self.api.attachments), 1)
        self.manager.run("draft", {"text": "private draft"})
        self.assertEqual(len(self.manager.status()["speech_traces"]), 2)

    def test_reply_attachment_and_receipt_keep_regions_when_live_brain_advances(self):
        model_trace = self.traced_model()
        model_trace.pop("fired_synapses")
        activity = {"step": 7, "window_ms": 50.0}
        for side, region in (
            ("fly", "Superior lateral protocerebrum (left)"),
            ("human", "precentral"),
            ("h01", "Layer 3"),
        ):
            row = {"units": 24, "firing": 3, "mean_rate": 0.125}
            activity[side] = {**row, "regions": [{**row, "name": region}]}
        model_trace["region_activity"] = activity
        expected_png = render_reply_activity(model_trace)
        self.assertIsInstance(expected_png, bytes)
        request = self.api.request

        def advance_during_send(method, path, body=None, **kwargs):
            if method == "POST" and path.endswith("/messages"):
                model_trace["neuro_step"] = activity["step"] = 8
                activity["fly"]["regions"][0]["mean_rate"] = 0.8
            return request(method, path, body, **kwargs)

        self.api.request = advance_during_send
        data = {
            "request_id": str(uuid4()),
            "guild_id": "2",
            "channel_id": "22",
            "include_signal_graph": True,
        }
        self.manager.run("send_test", data)
        self.assertEqual(model_trace["neuro_step"], 8)
        self.assertEqual(self.api.attachments, [expected_png])
        recorded = self.manager.status()["last_speech_trace"]["trace"][
            "region_activity"
        ]
        self.assertEqual(recorded["step"], 7)
        self.assertEqual(recorded["fly"]["regions"][0]["mean_rate"], 0.125)
        self.assertTrue(all(side in recorded for side in ("fly", "human", "h01")))

    def test_unconfirmed_post_never_records_a_trace(self):
        self.traced_model()
        self.save(mode="fixed")
        original = self.api.request

        def mismatch(method, path, body=None):
            result = original(method, path, body)
            if method == "POST":
                result["channel_id"] = "999"
            return result

        self.api.request = mismatch
        self.worker()
        self.assertEqual(len(self.api.messages), 1)
        self.assertEqual(self.manager.status()["speech_traces"], [])

    def test_reply_snapshots_restore_only_confirmed_guild_data_and_keep_twelve(self):
        self.traced_model()
        data = {"request_id": str(uuid4()), "guild_id": "2", "channel_id": "22"}
        receipt = self.manager.run("send_test", data)["last_speech_trace"]
        restarted = DiscordResident(self.temp.name, lambda: self.api, self.model)
        self.addCleanup(restarted.close)
        self.assertEqual(restarted.status()["speech_traces"], [receipt])
        path = self.manager.speech_archive
        external = "https://elsewhere.invalid/token"
        tainted = {
            **receipt,
            "url": external,
            "content": "secret chat",
            "trace": {**receipt["trace"], "context": "secret chat"},
            "attachment": {
                "id": "123",
                "size": 345,
                "filename": SYNAPSE_FILENAME,
                "url": external,
            },
        }
        rows = [{**tainted, "message_id": str(i)} for i in range(10, 25)]
        write_speech_archive(path, rows)
        restored = read_speech_archive(path)
        self.assertEqual(
            [row["message_id"] for row in restored], [str(i) for i in range(13, 25)]
        )
        self.assertNotIn("secret chat", path.read_text())
        self.assertNotIn(external, path.read_text())
        self.assertEqual(restored[-1]["url"], "https://discord.com/channels/2/22/24")
        invalid = [
            {**tainted, "guild_id": ""},
            {**tainted, "trace": {"content": "secret chat"}},
            {**tainted, "channel_id": external},
            {**tainted, "source": "operator"},
        ]
        write_speech_archive(path, [receipt, *invalid, receipt])
        self.assertEqual(read_speech_archive(path), [receipt])

    def test_snapshot_storage_failure_does_not_retry_a_confirmed_post(self):
        self.traced_model()
        first = self.manager.run(
            "send_test",
            {"request_id": str(uuid4()), "guild_id": "2", "channel_id": "22"},
        )
        self.assertEqual(len(first["speech_traces"]), 1)
        data = {"request_id": str(uuid4()), "guild_id": "2", "channel_id": "22"}
        with (
            patch.object(Path, "replace", side_effect=OSError("read-only archive")),
            self.assertLogs("cardinal_discord", "WARNING"),
        ):
            receipt = self.manager.run("send_test", data)["test_message"]
            self.assertEqual(
                self.manager.run("send_test", data)["test_message"], receipt
            )
        self.assertEqual(len(self.api.messages), 2)
        self.assertEqual(len(self.manager.status()["speech_traces"]), 2)
        self.assertEqual(
            read_speech_archive(self.manager.speech_archive), first["speech_traces"]
        )
        self.assertEqual(
            list(
                self.manager.speech_archive.parent.glob(
                    self.manager.speech_archive.name + ".*"
                )
            ),
            [],
        )
        self.manager.run("send_test", {**data, "request_id": str(uuid4())})
        self.assertEqual(len(read_speech_archive(self.manager.speech_archive)), 3)
        self.manager.speech_archive.write_text("{truncated", encoding="utf-8")
        with self.assertLogs("cardinal_discord", "WARNING"):
            restarted = DiscordResident(self.temp.name, lambda: self.api, self.model)
        self.addCleanup(restarted.close)
        self.assertEqual(restarted.status()["speech_traces"], [])

    def test_synapse_attachment_requires_fresh_spiking_data_and_attachment_permission(
        self,
    ):
        snapshot = self.traced_model()
        sample = snapshot["fired_synapses"]
        first = render_synapses(sample)
        self.assertTrue(first)
        self.assertIsNone(render_synapses(dict(sample, stale=True)))
        self.assertIsNone(render_synapses(dict(sample, available=False)))
        self.assertIsNone(render_synapses(dict(sample, sampled_count=0, edges=[])))
        self.assertIsNone(render_synapses({}))
        positive = dict(sample["edges"][0], source_spikes=4)
        self.assertNotEqual(
            first, render_synapses(dict(sample, edges=[positive, sample["edges"][1]]))
        )
        located = dict(
            sample,
            coordinate_bounds={
                "fly": {"min": [0, 0, 0], "max": [50, 100, 80]},
                "human": {"min": [-100, -90, -60], "max": [90, 80, 100]},
            },
            edges=[
                dict(
                    sample["edges"][0],
                    source_xyz=[10.0, 10.0, 10.0],
                    target_xyz=[20.0, 45.0, 11.0],
                ),
                dict(
                    sample["edges"][1],
                    source_xyz=[20.0, 45.0, 11.0],
                    target_xyz=[25.0, 32.0, 22.0],
                ),
            ],
        )
        projection = render_synapses(located)
        self.assertNotEqual(projection, first)
        located["edges"][0]["source_xyz"][0] = 45.0
        self.assertNotEqual(render_synapses(located), projection)
        self.api.attach_permission = False
        state = self.manager.run(
            "send_test",
            {
                "guild_id": "1",
                "channel_id": "12",
                "request_id": str(uuid4()),
                "include_signal_graph": True,
            },
        )
        self.assertEqual(state["test_message"]["content"], self.reply)
        self.assertNotIn("attachment", state["test_message"])
        self.assertEqual(self.api.attachments, [])

    def test_missing_upload_permission_after_discovery_retries_only_confirmed_rejection(
        self,
    ):
        from cardinal_motor_output import motor_output

        trace = self.traced_model()
        trace["motor_output"] = motor_output(7, -0.4, 0.16, 0.2)
        original = self.api.request
        attempts = []

        def changed(method, path, body=None, **kwargs):
            if method == "POST":
                attempts.append((body["nonce"], bool(kwargs.get("synapse_png"))))
            if kwargs.get("synapse_png"):
                exc = RuntimeError()
                exc.status = 403
                raise exc
            return original(method, path, body, **kwargs)

        self.api.request = changed
        self.manager.run(
            "send_test",
            {
                "guild_id": "1",
                "channel_id": "12",
                "request_id": str(uuid4()),
                "include_signal_graph": True,
            },
        )
        self.assertEqual(len(self.api.messages), 1)
        self.assertEqual(attempts, [(attempts[0][0], True), (attempts[0][0], False)])
        self.assertIn("X -0.400", self.api.messages[0][1]["content"])
        self.assertEqual(
            self.manager.test_message["content"], self.api.messages[0][1]["content"]
        )

    def test_history_drops_old_bot_graph_footer_and_retains_human_text(self):
        footer = "\n\nSignal graph\nBrain regulation → Resident decoder"
        rows = [
            human("mine" + footer, "90"),
            dict(
                human("yours" + footer, "91"),
                author={"id": "200", "username": "Cardinal", "bot": True},
            ),
        ]
        messages = self.manager._history(self.api, "12", "200", rows)[0]
        self.assertEqual([row["text"] for row in messages], ["mine" + footer, "yours"])

    def test_2023_history_cannot_trigger_a_reply_or_seed_a_new_discussion_in_2026(self):
        self.save(mode="fixed")
        self.wall.return_value = 1795370400.0
        ancient = discord_id(1680000000)
        self.api.history["12"] = [
            human("an archived question for the resident", ancient, ["90"])
        ]
        self.worker(2)
        self.worker()
        self.assertFalse(self.api.messages)
        self.assertFalse(self.calls)
        self.assertIn("fresh human activity", self.manager.status()["decision"])
        # A replayed event still carries its original Discord creation time even if delivered now.
        self.direct(
            {
                "kind": "mention",
                "guild_id": "1",
                "channel_id": "12",
                "message_id": ancient,
                "author_id": "66",
                "received_at": time.monotonic(),
            }
        )
        self.assertFalse(self.api.messages)

    def test_quiet_recent_channel_opener_has_no_archived_history_or_fake_person(self):
        self.save(mode="fixed")
        self.wall.return_value = 1795370400.0
        n = self.wall.return_value
        self.api.history["12"] = [
            human("somebody's unrelated old question", discord_id(n - 9 * 60)),
            human("unread chapter text", discord_id(n - 12 * 3600)),
        ]
        self.worker(2)
        self.worker()
        speak = [p for mode, p in self.calls if mode == "speak"]
        self.assertEqual(len(speak), 1)
        self.assertEqual(speak[0]["initiative"], "channel_opener")
        self.assertFalse(speak[0]["direct"])
        self.assertEqual(speak[0]["messages"], [])
        self.assertFalse(speak[0]["addressed_message_id"])
        self.assertEqual(len(self.api.messages), 1)

    def test_one_new_topic_can_follow_cardinals_own_reply_then_waits_for_humans(self):
        self.save(mode="fixed")
        n = 1795370400.0
        self.wall.return_value = n
        previous = dict(
            human("old answer", discord_id(n - 10 * 60)),
            author={"id": "90", "bot": True},
        )
        self.api.history["12"] = [
            previous,
            human("old question", discord_id(n - 11 * 60)),
        ]
        self.worker(2)
        self.assertEqual(len(self.api.messages), 1)
        self.assertEqual(self.calls[0][1]["messages"], [])
        self.assertEqual(self.calls[0][1]["initiative"], "channel_opener")
        self.api.history["12"].append(
            dict(human("an opener", discord_id(n)), author={"id": "90", "bot": True})
        )
        self.manager.opener_after.clear()
        self.manager.sent_in_room.clear()
        self.manager.sent_by_bot.clear()
        self.wall.return_value = n + 9 * 60
        self.worker(2)
        self.assertEqual(len(self.api.messages), 1)

    def test_reconnect_ignores_pre_subscription_turn_but_answers_fresh_ping_with_recent_context(
        self,
    ):
        self.save(mode="fixed")
        n = 1795370400.0
        self.wall.return_value = n
        self.manager.live_since = n
        old = human("archive", discord_id(n - 4 * 3600))
        missed = human("during downtime", discord_id(n - 1), ["90"])
        live = human("new mention", discord_id(n + 1), ["90"])
        self.api.history["12"] = [old, missed, live]
        event = {
            "kind": "mention",
            "guild_id": "1",
            "channel_id": "12",
            "author_id": "66",
            "received_at": time.monotonic(),
        }
        self.direct({**event, "message_id": missed["id"]})
        self.assertEqual(self.calls, [])
        self.wall.return_value = n + 1
        self.direct({**event, "message_id": live["id"]})
        speak = self.calls[-1][1]
        self.assertEqual(speak["addressed_message_id"], live["id"])
        self.assertEqual(speak["messages"][-1]["text"], "new mention")
        self.assertNotIn("archive", repr(speak["messages"]))
        self.assertEqual(len(self.api.messages), 1)

    def test_14_archived_channels_consume_no_routing_or_speech_inference(self):
        now = 1795370400.0
        self.wall.return_value = now
        self.api.history = {
            str(100 + n): [human("old conversation", discord_id(now - 31536000, n + 1))]
            for n in range(14)
        }
        self.save(allowed={"1": list(self.api.history)})
        self.worker(20)
        self.assertFalse(self.calls)
        self.assertFalse(
            any(path.startswith("/channels/") for _, path in self.api.calls)
        )

    def test_14_empty_channels_are_probed_once_without_llm_calls(self):
        self.wall.return_value = 1795370400.0
        self.api.history = {str(100 + n): [] for n in range(14)}
        self.save(allowed={"1": list(self.api.history)})
        self.worker(30)
        reads = [path for _, path in self.api.calls if path.startswith("/channels/")]
        self.assertEqual(len(set(reads)), 14)
        self.assertEqual(len(reads), 14)
        self.assertFalse(self.calls)

    def test_designated_channel_reopens_every_two_quiet_minutes_across_restart(self):
        now = 1795370400.0
        self.wall.return_value = now
        self.api = ChannelHistoryApi()
        self.api.history["12"] = [
            human("archived human message", discord_id(now - 365 * 86400))
        ]
        self.api.history["22"] = [
            human("another archived channel", discord_id(now - 86400))
        ]
        self.save()
        settings = {**self.manager.settings, "opener_channel_id": "12"}
        self.manager.run("save", {"settings": settings})
        self.reply = "Why do we remember a place by its smell?"
        self.worker()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][1]["messages"], [])
        self.assertEqual(self.calls[0][1]["initiative"], "channel_opener")
        self.assertEqual(self.api.messages[0][0], "/channels/12/messages")
        self.assertNotIn("archived human message", self.manager.opener_file.read_text())
        self.manager = DiscordResident(
            self.temp.name, lambda: self.api, self.model, gateway_factory=Gateway
        )
        self.addCleanup(self.manager.close)
        self.wall.return_value = now + 119
        self.worker()
        self.assertEqual(len(self.api.messages), 1)
        with patch(
            "cardinal_discord.time.monotonic",
            side_effect=lambda: self.wall.return_value - now + 10000,
        ):
            self.wall.return_value = now + 120
            self.reply = "How would you sketch a sound?"
            self.worker()
            self.assertEqual(len(self.api.messages), 2)
            second = self.calls[-1][1]
            self.assertTrue(second["recurring_opener"])
            self.assertEqual(second["messages"], [])
            self.assertEqual(
                second["recent_openings"], ["Why do we remember a place by its smell?"]
            )
            self.wall.return_value = now + 239
            self.worker()
            self.assertEqual(len(self.api.messages), 2)
            self.wall.return_value = now + 240
            self.reply = "Which small observation changed your mind this week?"
            self.worker()
            self.assertEqual(len(self.api.messages), 3)
        self.assertTrue(
            all(path == "/channels/12/messages" for path, _ in self.api.messages)
        )
        self.assertEqual(len({post["nonce"] for _, post in self.api.messages}), 3)
        with self.assertRaisesRegex(ValueError, "opening channel"):
            self.manager.run(
                "save", {"settings": {**settings, "opener_channel_id": "13"}}
            )

    def test_rotating_openers_cross_guilds_skip_reworded_duplicates_and_survive_restart(
        self,
    ):
        epoch = 1795370400.0
        self.wall.return_value = epoch
        self.api = ChannelHistoryApi()
        for key in ("12", "13", "14", "22"):
            self.api.history[key] = [
                human("Old private conversation", discord_id(epoch - 86400))
            ]
        self.save(allowed={"1": ["12", "13"], "2": ["22"]})
        self.manager.run(
            "save",
            {"settings": {**self.manager.settings, "opener_channel_id": "rotate"}},
        )
        # Every step starts a fresh process. Even an unsuccessful offer must yield to another room.
        samples = [
            (0, "What would you sketch from memory today?"),
            (119, "An early post would be a bug."),
            (120, "What would YOU sketch from memory tonight?"),
            (121, "A second early post would be a bug."),
            (240, "Does the sound of rain change how a melody feels?"),
            (360, "A map can tell two different stories depending on its boundaries."),
        ]
        for offset, reply in samples:
            self.wall.return_value = epoch + offset
            self.manager = DiscordResident(
                self.temp.name, lambda: self.api, self.model, gateway_factory=Gateway
            )
            self.addCleanup(self.manager.close)
            self.reply = reply
            self.worker()
        self.assertEqual(
            [p["channel_id"] for kind, p in self.calls if kind == "speak"],
            ["12", "22", "22", "13", "22"],
        )
        self.assertEqual(
            [path for path, _ in self.api.messages],
            ["/channels/12/messages", "/channels/13/messages", "/channels/22/messages"],
        )
        self.assertFalse(any("Old private" in str(p) for _, p in self.calls))
        self.assertNotIn("What would", self.manager.ambient_file.read_text())
        self.assertFalse(
            any(path.startswith("/channels/14/") for _, path in self.api.calls)
        )

    def test_repeated_opener_can_choose_a_new_subject_before_sending(self):
        from cardinal_discord import ambient_fingerprint

        previous = "Where would you plant a tiny garden?"
        self.manager._remember_ambient("90", "999", ambient_fingerprint(previous))
        fresh = "I counted five shades of blue on one old map."
        writer = Mock(
            side_effect=[
                ("Where would YOU plant a little garden?", {"draft": 1}),
                (fresh, {"draft": 2}),
            ]
        )
        request = {
            "direct": False,
            "bot_id": "90",
            "recurring_opener": True,
            "channel_id": "22",
        }
        with patch.object(self.manager, "_speak", writer):
            text, trace, _, duplicate = self.manager._channel_draft(
                request, [], threading.Event()
            )
        self.assertEqual((text, trace, duplicate), (fresh, {"draft": 2}, False))
        retry = writer.call_args.args[0]
        self.assertEqual(retry["channel_id"], "22")
        self.assertNotIn(previous, repr(retry))

    def test_designated_legacy_receipt_recovers_but_uncertain_send_is_never_immediately_replayed(
        self,
    ):
        self.wall.return_value = 1795370400.0
        self.save(mode="fixed")
        settings = {**self.manager.settings, "opener_channel_id": "12"}
        self.manager.run("save", {"settings": settings})
        previous = discord_id(self.wall.return_value - 120)
        self.api.history["12"] = [
            dict(
                human("last successful topic", previous),
                author={"id": "90", "bot": True},
            )
        ]
        self.manager.opener_file.write_text(
            json.dumps({"90/12": previous}), encoding="utf-8"
        )
        original = self.api.request
        attempts = []

        def lose_confirmation(method, path, body=None, **kwargs):
            if method == "POST" and path.endswith("/messages"):
                attempts.append(body["nonce"])
                raise TimeoutError("confirmation was lost")
            return original(method, path, body, **kwargs)

        self.api.request = lose_confirmation
        for elapsed in (0, 1):
            self.wall.return_value += elapsed
            self.manager = DiscordResident(
                self.temp.name, lambda: self.api, self.model, gateway_factory=Gateway
            )
            self.addCleanup(self.manager.close)
            self.worker()
            self.assertEqual(len(attempts), 1)

    def test_designated_channel_gets_its_turn_with_another_recent_room_in_scope(self):
        now = 1795370400.0
        self.wall.return_value = now
        self.api.history["12"] = [human("archive", discord_id(now - 86400))]
        self.api.history["22"] = [human("recent chat", discord_id(now - 60))]
        self.save()
        self.manager.run(
            "save", {"settings": {**self.manager.settings, "opener_channel_id": "12"}}
        )
        self.worker()
        self.assertEqual(
            [path for path, _ in self.api.messages], ["/channels/12/messages"]
        )
        payload = self.calls[-1][1]
        self.assertEqual(payload["messages"], [])
        self.assertTrue(payload["recurring_opener"])

    def test_direct_mention_interrupts_designated_channel_quiet_timer(self):
        now = 1795370400.0
        self.wall.return_value = now
        self.api = ChannelHistoryApi()
        self.save(mode="fixed")
        self.manager.run(
            "save", {"settings": {**self.manager.settings, "opener_channel_id": "12"}}
        )
        with patch(
            "cardinal_discord.time.monotonic",
            side_effect=lambda: self.wall.return_value - now + 10000,
        ):
            self.worker()
            self.assertEqual(len(self.api.messages), 1)
            self.wall.return_value += 10
            mention = human(
                "How does a smell bring back a memory?",
                discord_id(self.wall.return_value),
                ["90"],
            )
            self.api.history["12"].append(mention)
            self.direct(
                {
                    "kind": "mention",
                    "guild_id": "1",
                    "channel_id": "12",
                    "message_id": mention["id"],
                    "author_id": "66",
                    "received_at": time.monotonic(),
                }
            )
            self.assertEqual(len(self.api.messages), 2)
            self.assertEqual(
                self.api.messages[-1][1]["message_reference"]["message_id"],
                mention["id"],
            )
            self.wall.return_value = now + 120
            self.worker()
            self.assertEqual(len(self.api.messages), 2)
            self.wall.return_value = now + 130
            self.reply = "Is there a song you associate with home?"
            self.worker()
            self.assertEqual(len(self.api.messages), 3)

    def test_model_can_pass_and_reconsider_in_two_minutes(self):
        now = 1795370400.0
        self.wall.return_value = now
        self.save(mode="fixed")
        self.manager.run(
            "save", {"settings": {**self.manager.settings, "opener_channel_id": "12"}}
        )
        self.reply = None
        with patch(
            "cardinal_discord.time.monotonic",
            side_effect=lambda: self.wall.return_value - now + 10000,
        ):
            self.worker()
            self.assertEqual(len(self.calls), 1)
            self.wall.return_value = now + 119
            self.worker()
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(self.api.messages, [])
            self.wall.return_value = now + 120
            self.reply = "I've been thinking about how we remember music."
            self.worker()
            self.assertEqual(len(self.calls), 2)
            self.assertEqual(len(self.api.messages), 1)

    def test_new_human_message_discards_opening_generated_during_quiet_period(self):
        self.wall.return_value = 1795370400.0
        self.save(mode="fixed")
        self.manager.run(
            "save", {"settings": {**self.manager.settings, "opener_channel_id": "12"}}
        )

        def speak(kind, payload):
            self.calls.append((kind, payload))
            if payload.get("recurring_opener"):
                self.api.history["12"].append(
                    human("I have a question", discord_id(self.wall.return_value))
                )
                return "A topic the room has already moved past."
            return None

        self.manager.model = speak
        self.worker()
        self.assertTrue(self.calls[0][1]["recurring_opener"])
        self.assertEqual(self.api.messages, [])
        self.assertFalse(self.manager.opener_file.exists())

    def test_explicit_reply_retrieves_only_its_named_archived_context(self):
        self.save(mode="fixed")
        now = 1795370400.0
        self.wall.return_value = now
        old = human("rebuild the bridge", discord_id(1680000000))
        unrelated = human("entirely different old topic", discord_id(1680000100))
        named = dict(
            human("does that proposal still stand?", discord_id(now)),
            type=19,
            message_reference={"channel_id": "12", "message_id": old["id"]},
        )
        self.api.history["12"] = [unrelated, named]
        original = self.api.request

        def archived(method, path, body=None, **kwargs):
            if path == "/channels/12/messages/" + old["id"]:
                return {**old, "channel_id": "12"}
            return original(method, path, body, **kwargs)

        self.api.request = archived
        self.worker()
        speak = self.calls[-1][1]
        self.assertEqual(speak["reference_message_id"], old["id"])
        self.assertEqual(
            [m["text"] for m in speak["messages"]], [old["content"], named["content"]]
        )

    def test_multi_channel_routing_decision_is_reused_between_events(self):
        self.save()
        self.choose = None
        self.worker(10)
        self.assertEqual([mode for mode, _ in self.calls], ["choose"])

    def test_typing_refreshes_only_while_direct_turn_is_pending_and_stops_on_completion(
        self,
    ):
        release, renewed, entered = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        signals = []
        original = self.api.request

        def api(method, path, body=None, **kwargs):
            if path == "/channels/12/typing":
                signals.append(time.monotonic())
                if len(signals) >= 3:
                    renewed.set()
            return original(method, path, body, **kwargs)

        def model(_, payload):
            entered.set()
            release.wait(2)
            return "ready"

        self.api.request, self.manager.model = api, model
        self.api.history["12"] = [human("question", "82", ["90"])]
        activity = {
            "kind": "mention",
            "guild_id": "1",
            "channel_id": "12",
            "message_id": "82",
            "author_id": "66",
            "received_at": time.monotonic(),
        }
        with patch("cardinal_discord.TYPING_INTERVAL", 0.02):
            thread = threading.Thread(target=self.direct, args=(activity,))
            thread.start()
            try:
                self.assertTrue(entered.wait(0.5))
                self.assertTrue(renewed.wait(0.5))
            finally:
                release.set()
                thread.join(1)
            count = len(signals)
            self.assertGreaterEqual(count, 3)
            self.assertEqual(len(self.api.messages), 1)
            time.sleep(0.065)
            self.assertEqual(len(signals), count)

    def test_typing_cooldown_and_cancel_never_delay_or_restart_generation(self):
        wait, attempt, release = threading.Event(), threading.Event(), threading.Event()

        def api(method, path, body=None, **kwargs):
            if path.endswith("/typing"):
                attempt.set()
                error = RuntimeError("rate limited")
                error.status, error.retry_after = 429, 12
                raise error
            return Api.request(self.api, method, path, body, **kwargs)

        def slow(_, payload):
            wait.set()
            release.wait(2)
            return "obsolete"

        self.api.request, self.manager.model = api, slow
        self.api.history["12"] = [human("question", "83", ["90"])]
        activity = {
            "kind": "mention",
            "guild_id": "1",
            "channel_id": "12",
            "message_id": "83",
            "author_id": "66",
            "received_at": time.monotonic(),
        }
        with patch("cardinal_discord.TYPING_INTERVAL", 0.01):
            thread = threading.Thread(target=self.direct, args=(activity,))
            thread.start()
            try:
                self.assertTrue(wait.wait(0.5))
                self.assertTrue(attempt.wait(0.5))
                self.manager.run("stop")
                self.assertTrue(
                    all(signal.is_set() for signal in self.manager.typing_stops)
                )
            finally:
                release.set()
                thread.join(1)
        self.assertFalse(self.api.messages)
        self.assertGreater(self.manager.typing_backoff, time.monotonic() + 10)

    def direct(self, activity):
        event = threading.Event()
        self.manager.cancel = event
        gateway = Gateway(self.api, lambda *_: None)
        gateway.start()
        roster = {"12": {"id": "12", "guild_id": "1", "name": "room", "guild": "guild"}}
        self.manager._direct_turn(
            self.api,
            event,
            gateway,
            {"id": "90"},
            roster,
            dict(self.manager.settings, share_signal_graph=True),
            activity,
        )

    def test_incoming_dm_checks_recipient_keeps_history_local_and_skips_all_ambient_delays(
        self,
    ):
        self.traced_model()
        self.api.history["44"] = [human("only in the private chat", "601")]
        original = self.api.request
        recipients = [{"id": "77"}]

        def with_dm(method, path, body=None, **kwargs):
            if path == "/channels/44":
                return {"id": "44", "type": 1, "recipients": recipients}
            return original(method, path, body, **kwargs)

        self.api.request = with_dm
        activity = {
            "kind": "dm",
            "guild_id": "",
            "channel_id": "44",
            "message_id": "601",
            "author_id": "66",
            "received_at": time.monotonic(),
        }
        self.direct(activity)
        self.assertEqual(self.calls, [])
        recipients[0]["id"] = "66"
        self.manager.sent_by_bot["90"] = self.manager.sent_in_room[("90", "44")] = (
            time.monotonic()
        )
        self.direct(activity)
        self.direct(activity)
        self.assertEqual(len(self.api.messages), 1)
        self.assertEqual(self.api.messages[0][0], "/channels/44/messages")
        self.assertEqual(
            self.api.messages[0][1]["message_reference"],
            {"message_id": "601", "fail_if_not_exists": True},
        )
        self.assertEqual(
            self.api.messages[0][1]["allowed_mentions"],
            {"parse": [], "replied_user": False},
        )
        self.assertNotIn("Signal graph", self.api.messages[0][1]["content"])
        self.assertEqual(self.api.messages[0][1]["content"], self.reply)
        self.assertEqual(len(self.api.attachments), 1)
        self.assertTrue(self.calls[-1][1]["is_dm"])
        self.assertNotIn("private topic here", repr(self.calls))
        result = self.manager.status()
        self.assertEqual(result["last_direct"]["kind"], "dm")
        self.assertGreaterEqual(
            result["last_direct"]["sent_ms"], result["last_direct"]["start_ms"]
        )
        self.assertFalse(result["last_message"])
        self.assertFalse(result["active_channel_id"])
        self.assertNotIn("only in the private chat", repr(result))
        self.assertFalse(result["speech_traces"])

    def test_direct_event_requires_allowed_guild_and_own_reference(self):
        self.traced_model()
        original = self.api.request
        referenced = human("unrelated human", "40")

        def with_ref(method, path, body=None):
            if path == "/channels/12/messages/40":
                return {**referenced, "channel_id": "12"}
            return original(method, path, body)

        self.api.request = with_ref
        target = dict(
            human("my specific reply", "55"),
            type=19,
            message_reference={"message_id": "40"},
        )
        self.api.history["12"] = [target]
        activity = {
            "kind": "reference",
            "guild_id": "2",
            "channel_id": "12",
            "message_id": "55",
            "author_id": "66",
            "received_at": time.monotonic(),
        }
        self.direct(activity)
        self.assertFalse(self.api.calls)
        activity["guild_id"] = "1"
        self.direct(activity)
        self.assertFalse(self.api.messages)
        referenced["author"] = {"id": "90", "bot": True}
        self.direct(activity)
        self.assertEqual(len(self.api.messages), 1)
        self.assertEqual(self.calls[-1][1]["addressed_message_id"], "55")
        self.assertEqual(self.manager.status()["last_speech_trace"]["trigger"], "reply")

    def test_direct_reply_completes_while_ambient_model_is_blocked_and_retries_before_sending(
        self,
    ):
        entered, release, pending, delivered = (threading.Event() for _ in range(4))
        gate_ready = threading.Event()
        self.save()
        self.api.history["12"] = [human("what do you hear?", "512", ["90"])]
        typing_received, typing_release = threading.Event(), threading.Event()
        original_request = self.api.request

        def slow_typing(method, path, body=None):
            if path == "/channels/12/typing":
                typing_received.set()
                typing_release.wait(3)
            return original_request(method, path, body)

        self.api.request = slow_typing
        direct_attempts = []

        class StreamingGateway(Gateway):
            def watch_channels(inner, ids):
                self.assertEqual(set(ids), {"12", "22"})

            def next_activity(inner, direct_only=False, ambient_only=False):
                if direct_only and pending.is_set():
                    pending.clear()
                    return {
                        "kind": "mention",
                        "guild_id": "1",
                        "channel_id": "12",
                        "author_id": "66",
                        "message_id": "512",
                        "received_at": time.monotonic(),
                    }

            def wait_activity(
                inner, event, seconds, direct_only=False, ambient_only=False
            ):
                if direct_only:
                    gate_ready.set()
                    pending.wait(0.05)
                else:
                    event.wait(0.05)

            def remember_own(inner, channel, msg):
                delivered.set()

        def model(mode, payload):
            if mode == "choose":
                entered.set()
                release.wait(3)
                return None
            direct_attempts.append(payload)
            if len(direct_attempts) == 1:
                raise RuntimeError("transient local model outage")
            return "I hear you."

        self.manager.model = model
        self.manager.gateway_factory = StreamingGateway
        try:
            self.manager.run("start")
            self.assertTrue(entered.wait(2))
            self.assertTrue(gate_ready.wait(1))
            pending.set()
            self.assertTrue(delivered.wait(2))
            self.assertFalse(release.is_set())
            self.assertTrue(typing_received.wait(0.5))
            self.assertFalse(typing_release.is_set())
            self.assertEqual(len(self.api.messages), 1)
            self.assertEqual(len(direct_attempts), 2)
            self.assertEqual(
                self.api.messages[0][1]["message_reference"]["message_id"], "512"
            )
        finally:
            typing_release.set()
            self.manager.run("stop")
            release.set()
            self.manager.thread.join(3)


if __name__ == "__main__":
    unittest.main()
