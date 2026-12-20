import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch

from cardinal_discord_transport import (
    DiscordHTTPError,
    DiscordTransport,
    DiscordTransportFactory,
    ManagerTunnel,
    _valid_relays,
)


def ready():
    return {
        "phase": "ready",
        "talon": {
            "phase": "ready",
            "game_port": 34111,
            "proxy_port": 34112,
            "proxy_token": "a" * 64,
        },
        "discord": {
            "phase": "ready",
            "game_port": 0,
            "proxy_port": 34113,
            "proxy_token": "b" * 64,
        },
    }


def session():
    return {
        "ready": ready(),
        "lost": threading.Event(),
        "child": Mock(poll=Mock(return_value=None)),
        "users": 0,
    }


class DiscordTransportTests(unittest.TestCase):
    def test_only_interaction_callback_and_original_edit_omit_bot_authorization(self):
        callback = "/interactions/1/not-a-real-token/callback"
        edit = "/webhooks/2/not-a-real-token/messages/@original"
        self.api.request("POST", callback, {"type": 5, "data": {"flags": 64}})
        self.api.request("PATCH", edit, {"content": "received"})
        self.api.request("GET", "/channels/123/messages?limit=1")
        self.api.request("GET", "/channels/123/messages?limit=100&before=123456")
        self.api.request(
            "GET",
            "/guilds/4/messages/search?channel_id=123&max_id=456&limit=10&content=lost%20prism",
        )
        self.api.request("GET", "/applications/@me")
        self.api.request("POST", "/applications/2/commands", {"name": "cardinal"})
        sent = self.conn.request.call_args_list
        self.assertEqual(
            json.loads(sent[0].args[2]), {"type": 5, "data": {"flags": 64}}
        )
        self.assertFalse(any("Authorization" in c.args[3] for c in sent[:2]))
        self.assertTrue(all("Authorization" in c.args[3] for c in sent[2:]))
        self.assertEqual(json.loads(sent[1].args[2])["allowed_mentions"]["parse"], [])
        self.assertNotIn("allowed_mentions", json.loads(sent[-1].args[2]))
        with self.assertRaises(ValueError):
            self.api.request(
                "PATCH",
                "/applications/@me",
                {"interactions_endpoint_url": "https://example.org"},
            )
        with self.assertRaises(ValueError):
            self.api.request(
                "POST",
                "/webhooks/2/not-a-real-token",
                {"content": "unauthorized follow-up"},
            )

    def setUp(self):
        self.lease = SimpleNamespace(
            ready=ready()["discord"],
            lost=threading.Event(),
            session=object(),
            close=Mock(),
        )
        self.token = "synthetic.discord.bot"
        self.api = DiscordTransport(self.lease, self.token)
        patcher = patch("cardinal_discord_transport.HTTPSConnection", autospec=True)
        self.conn_type = patcher.start()
        self.addCleanup(patcher.stop)
        self.conn = self.conn_type.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.will_close = True
        self.response.read.return_value = b'{"id":"123"}'

    def test_sequential_reads_and_upload_reuse_a_single_private_connection(self):
        self.response.will_close = False
        self.api.request("GET", "/users/@me")
        self.api.request("GET", "/channels/123/messages?limit=12")
        self.api.request("POST", "/channels/123/messages", {"content": "hello"})
        self.conn_type.assert_called_once()
        self.conn.close.assert_not_called()
        self.api.close()
        self.conn.close.assert_called_once()

    def test_flags_patch_preserves_every_existing_bit_and_only_enables_limited_message_content(
        self,
    ):
        old = 1 << 17
        self.api.request(
            "PATCH",
            "/applications/@me",
            {"flags": old | (1 << 19)},
            current_app_flags=old,
        )
        self.assertEqual(
            json.loads(self.conn.request.call_args.args[2]), {"flags": old | (1 << 19)}
        )
        for body in (
            {"flags": 1 << 19},
            {"flags": old | (1 << 18)},
            {"flags": old | (1 << 19), "name": "other"},
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.api.request(
                    "PATCH", "/applications/@me", body, current_app_flags=old
                )

    def test_failed_reused_read_reconnects_once_and_failed_post_is_not_replayed(self):
        self.response.will_close = False
        self.api.request("GET", "/users/@me")
        self.conn.request.side_effect = [
            ConnectionError("idle connection closed"),
            None,
        ]
        self.api.request("GET", "/users/@me")
        self.assertEqual(self.conn_type.call_count, 2)
        self.conn.request.side_effect = ConnectionError("delivery unknown")
        with self.assertRaisesRegex(ValueError, "private tunnel"):
            self.api.request("POST", "/channels/123/messages", {"content": "hello"})
        self.assertEqual(self.conn_type.call_count, 2)
        self.assertEqual(self.conn.request.call_count, 4)

    def test_tls_over_scoped_loopback_and_separation_of_credentials(self):
        result = self.api.request(
            "POST",
            "/channels/123/messages",
            {"content": "hello", "allowed_mentions": {"parse": ["everyone"]}},
        )
        self.assertEqual(result, {"id": "123"})
        self.conn_type.assert_called_once_with(
            "127.0.0.1", 34113, timeout=18, context=self.api.tls
        )
        self.assertTrue(self.api.tls.check_hostname)
        encoded = base64.b64encode(("cardinal:" + "b" * 64).encode()).decode()
        self.conn.set_tunnel.assert_called_once_with(
            "discord.com", 443, headers={"Proxy-Authorization": "Basic " + encoded}
        )
        method, path, wire, headers = self.conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/api/v10/channels/123/messages"))
        self.assertEqual(headers["Authorization"], "Bot " + self.token)
        self.assertNotIn("Proxy-Authorization", headers)
        self.assertEqual(
            json.loads(wire)["allowed_mentions"], {"parse": [], "replied_user": False}
        )
        self.conn.close.assert_called_once()

    def test_synapse_upload_is_a_single_scoped_multipart_request(self):
        image = b"\x89PNG\r\n\x1a\n" + bytes(range(20))
        self.api.request(
            "POST",
            "/channels/123/messages",
            {"content": "hi", "nonce": "123", "message_reference": {"message_id": "1"}},
            synapse_png=image,
        )
        method, path, wire, headers = self.conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/api/v10/channels/123/messages"))
        request = BytesParser(policy=default).parsebytes(
            (
                "Content-Type: "
                + headers["Content-Type"]
                + "\r\nMIME-Version: 1.0\r\n\r\n"
            ).encode()
            + wire
        )
        parts = {
            part.get_param("name", header="Content-Disposition"): part
            for part in request.iter_parts()
        }
        message = json.loads(parts["payload_json"].get_payload(decode=True))
        self.assertEqual(
            message["allowed_mentions"], {"parse": [], "replied_user": False}
        )
        self.assertEqual(message["message_reference"], {"message_id": "1"})
        self.assertEqual(message["attachments"][0]["filename"], "cardinal-synapses.png")
        self.assertEqual(parts["files[0]"].get_content_type(), "image/png")
        self.assertEqual(parts["files[0]"].get_payload(decode=True), image)
        self.assertNotIn(self.token.encode(), wire)
        with self.assertRaises(ValueError):
            self.api.request("POST", "/channels/123/typing", synapse_png=image)
        with self.assertRaises(ValueError):
            self.api.request(
                "POST",
                "/channels/123/messages",
                {"content": "hi"},
                synapse_png=b"invalid",
            )

    def test_gateway_probe_no_bot_token_and_exact_gateway_origin(self):
        fake = Mock(local=Path("."), acquire=Mock(return_value=self.lease))
        factory = DiscordTransportFactory(fake)
        for address, expected in (
            ("wss://gateway.discord.gg", True),
            ("wss://gateway.discord.gg.example.org", False),
            ("wss://gateway.discord.gg@other.example", False),
            ("ws://gateway.discord.gg", False),
        ):
            self.response.read.return_value = json.dumps({"url": address}).encode()
            with self.subTest(url=address):
                self.assertEqual(factory.probe(), expected)
        for call in self.conn.request.call_args_list:
            self.assertEqual(call.args[:3], ("GET", "/api/v10/gateway", None))
            self.assertNotIn("Authorization", call.args[3])
        self.assertEqual(self.lease.close.call_count, 4)
        without_token = DiscordTransport(self.lease, None)
        with self.assertRaises(ValueError):
            without_token.request("GET", "/users/@me")

    def test_typing_is_an_authenticated_empty_post_only(self):
        self.response.status = 204
        self.response.read.return_value = b""
        self.assertIsNone(self.api.request("POST", "/channels/123/typing"))
        method, path, body, headers = self.conn.request.call_args.args
        self.assertEqual(
            (method, path, body), ("POST", "/api/v10/channels/123/typing", None)
        )
        self.assertEqual(headers["Authorization"], "Bot " + self.token)
        for method, path, body in (
            ("GET", "/channels/123/typing", None),
            ("POST", "/channels/123/typing", {"content": "text"}),
            ("POST", "//example.org/typing", None),
        ):
            with self.assertRaises(ValueError):
                self.api.request(method, path, body)

    def test_invalid_paths_status_redirect_and_proxy_failure_never_retry_direct(self):
        for path in (
            "https://other.example/users/@me",
            "//discord.com/gateway",
            "/users/@me/../gateway",
            "/channels/42/messages?limit=12&url=https://example.org",
            "/gateway#external",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.api.request("GET", path)
        self.conn_type.assert_not_called()
        self.response.status = 307
        self.response.getheader.return_value = "https://elsewhere.example/"
        with self.assertRaises(DiscordHTTPError) as cm:
            self.api.request("GET", "/users/@me")
        self.assertEqual(cm.exception.status, 307)
        self.conn.request.side_effect = OSError("offline")
        with self.assertRaisesRegex(ValueError, "private tunnel"):
            self.api.request("GET", "/users/@me")
        self.assertEqual(self.conn_type.call_count, 2)
        self.assertTrue(
            all(
                call.args[:2] == ("127.0.0.1", 34113)
                for call in self.conn_type.call_args_list
            )
        )
        self.assertEqual(self.conn.close.call_count, 2)

    def test_429_finite_retry_intervals(self):
        self.response.status = 429
        self.response.getheader.return_value = "6"
        for body, expected in (
            ({"retry_after": 12.5}, 12.5),
            ({}, 6),
            ({"retry_after": "nan"}, 1),
            ({"retry_after": -10}, 1),
            ({"retry_after": "invalid"}, 1),
        ):
            self.response.read.return_value = json.dumps(body).encode()
            with self.subTest(body=body), self.assertRaises(DiscordHTTPError) as cm:
                self.api.request("GET", "/users/@me")
            self.assertEqual(
                (cm.exception.status, cm.exception.retry_after), (429, expected)
            )

    def test_revoked_or_closed_lease_stops_before_any_connection(self):
        self.lease.lost.set()
        with self.assertRaisesRegex(ValueError, "closed"):
            self.api.request("GET", "/gateway")
        self.lease.lost.clear()
        self.lease.session = None
        with self.assertRaisesRegex(ValueError, "closed"):
            self.api.request("GET", "/gateway")
        self.conn_type.assert_not_called()

    def test_startup_event_rejects_cross_scope_ports_and_tokens(self):
        clean = ready()
        self.assertTrue(_valid_relays(clean))
        for scope, key, new in (
            ("discord", "game_port", 100),
            ("discord", "proxy_port", 34111),
            ("talon", "game_port", 34112),
            ("discord", "proxy_token", "a" * 64),
            ("talon", "proxy_token", "short"),
            ("discord", "proxy_port", True),
            ("discord", "proxy_port", 0),
            ("talon", "phase", "starting"),
        ):
            bad = deepcopy(clean)
            bad[scope][key] = new
            with self.subTest(scope=scope, key=key, value=new):
                self.assertFalse(_valid_relays(bad))

    def test_concurrent_leases_share_worker_and_last_close_stops_it(self):
        owner = ManagerTunnel(Path("."), Path("."))
        state = session()
        with (
            patch.object(owner, "_start", return_value=state) as start,
            patch.object(owner, "_terminate") as terminate,
        ):
            services = ["talon", "discord"] * 8
            with ThreadPoolExecutor(max_workers=8) as pool:
                leases = list(pool.map(owner.acquire, services))
                self.assertEqual(start.call_count, 1)
                self.assertEqual(state["users"], len(leases))
                for lease, service in zip(leases, services):
                    self.assertEqual(lease.ready, state["ready"][service])
                list(pool.map(lambda lease: lease.close(), leases[:-1] * 2))
            self.assertFalse(leases[-1].lost.is_set())
            self.assertEqual(state["users"], 1)
            terminate.assert_not_called()
            leases[-1].close()
            terminate.assert_called_once_with(state["child"])
            self.assertTrue(state["lost"].is_set())
            self.assertIsNone(owner.session)

    def test_old_lease_cannot_stop_a_replacement_tunnel(self):
        owner = ManagerTunnel(Path("."), Path("."))
        old, new = session(), session()
        with (
            patch.object(owner, "_start", side_effect=[old, new]),
            patch.object(owner, "_terminate") as terminate,
        ):
            first = owner.acquire("discord")
            old["child"].poll.return_value = 1
            old["lost"].set()
            second = owner.acquire("talon")
            first.close()
            self.assertIs(owner.session, new)
            self.assertFalse(second.lost.is_set())
            self.assertEqual(terminate.call_count, 1)
            owner.close()
            self.assertTrue(second.lost.is_set())
            second.close()
            self.assertEqual(terminate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
