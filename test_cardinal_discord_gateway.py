import base64
import json
import queue
import ssl
import threading
import unittest
from unittest.mock import Mock, patch

from cardinal_discord_gateway import (
    DiscordGateway,
    GatewayError,
    _dial,
    _Retry,
    gateway_host,
)


URL = "wss://gateway.discord.gg"
REGION = "wss://gateway-us-east1-b.discord.gg"


def hello():
    return {"op": 10, "d": {"heartbeat_interval": 41000}}


def ready():
    return {
        "op": 0,
        "t": "READY",
        "s": 4,
        "d": {
            "session_id": "fake-session",
            "resume_gateway_url": REGION,
            "user": {"id": "1234", "bot": True},
        },
    }


class FakeSocket:
    def __init__(self, *packets):
        self.inbox = queue.Queue()
        self.sent = queue.Queue()
        self.closed = threading.Event()
        for packet in packets:
            self.inbox.put(packet)

    def recv(self, timeout):
        if self.closed.is_set():
            raise OSError("closed")
        try:
            packet = self.inbox.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None
        if isinstance(packet, Exception):
            raise packet
        return json.dumps(packet)

    def send(self, data):
        self.sent.put(json.loads(data))

    def close(self, code):
        self.closed.set()
        self.inbox.put(OSError("closed"))


class GatewayTests(unittest.TestCase):
    def test_global_command_dispatches_outside_ambient_scope(self):
        event = {"type": 2, "application_id": "1234", "channel_id": "54321"}
        ws = FakeSocket(
            hello(), ready(), {"op": 0, "s": 5, "t": "INTERACTION_CREATE", "d": event}
        )
        gateway = self.gateway(ws)
        received = threading.Event()

        def handle(payload):
            self.assertEqual(payload, event)
            received.set()

        gateway.watch_channels([])
        gateway.set_command_handler(handle)
        gateway.start()
        self.assertTrue(received.wait(1))
        self.assertIsNone(gateway.next_activity())

    def setUp(self):
        self.api = Mock()
        self.api.token = "synthetic-token"
        self.api.tls = ssl.create_default_context()
        self.api.lease.lost = threading.Event()
        self.api.lease.ready = {"proxy_port": 33554, "proxy_token": "a" * 64}
        self.api.request.return_value = {
            "url": URL,
            "shards": 1,
            "session_start_limit": {"remaining": 10},
        }
        self.notify = Mock()

    def gateway(self, ws):
        g = DiscordGateway(self.api, self.notify, dial=Mock(return_value=ws))
        # Unit test sessions are synthetic and shouldn't sleep for a real Identify bucket.
        g._reserve_identify = lambda: not g.stop.is_set()
        self.addCleanup(g.close)
        return g

    def test_only_verifiable_discord_hosts(self):
        for url in (URL, REGION, URL.upper() + ":443/"):
            self.assertTrue(gateway_host(url).endswith(".discord.gg"))
        for url in (
            "wss://gateway.discord.gg.example",
            "http://gateway.discord.gg",
            "wss://token@gateway.discord.gg",
            URL + ":80",
            URL + "/private",
            URL + "?other=1",
            URL + "#other",
            "wss://gateway-x.y.discord.gg",
            "wss://gateway-" + "a" * 65 + ".discord.gg",
        ):
            with self.subTest(url=url), self.assertRaises(GatewayError):
                gateway_host(url)

    def test_granted_message_content_is_requested_and_revocation_preserves_unprivileged_gateway(
        self,
    ):
        refused = RuntimeError("Intent revoked")
        refused.rcvd = Mock(code=4014)
        first = FakeSocket(hello(), refused)
        second = FakeSocket(hello(), ready())
        gateway = self.gateway(first)
        gateway.dial.side_effect = [first, second]
        gateway.message_content = True
        with patch("cardinal_discord_gateway.random.uniform", return_value=0):
            gateway.start()
        self.assertEqual(
            first.sent.get(timeout=1)["d"]["intents"], (1 << 9) | (1 << 12) | (1 << 15)
        )
        self.assertEqual(
            second.sent.get(timeout=1)["d"]["intents"], (1 << 9) | (1 << 12)
        )
        self.assertFalse(gateway.message_content)
        self.assertTrue(gateway.online)

    @patch("cardinal_discord_gateway._ws_connect")
    @patch("cardinal_discord_gateway.HTTPConnection")
    def test_tls_upgrade_owns_preconnected_scoped_socket(self, connection, websocket):
        raw = connection.return_value.sock
        result = _dial(self.api, REGION)
        self.assertIs(result, websocket.return_value)
        connection.assert_called_once_with("127.0.0.1", 33554, timeout=8)
        auth = base64.b64encode(("cardinal:" + "a" * 64).encode()).decode()
        connection.return_value.set_tunnel.assert_called_once_with(
            "gateway-us-east1-b.discord.gg",
            443,
            headers={"Proxy-Authorization": "Basic " + auth},
        )
        url = websocket.call_args.args[0]
        options = websocket.call_args.kwargs
        self.assertEqual(url, REGION + "/?v=10&encoding=json")
        self.assertIs(options["sock"], raw)
        self.assertIs(options["ssl"], self.api.tls)
        self.assertTrue(options["ssl"].check_hostname)
        self.assertEqual(options["server_hostname"], "gateway-us-east1-b.discord.gg")
        self.assertIsNone(options["proxy"])
        self.assertNotIn(self.api.token, str(websocket.call_args))
        self.assertIsNone(connection.return_value.sock)
        connection.return_value.close.assert_called_once()

    def test_ready_is_required_to_start_and_stop_releases_reader(self):
        ws = FakeSocket(hello())
        g = self.gateway(ws)
        results = queue.Queue()
        starter = threading.Thread(target=lambda: (g.start(), results.put(True)))
        starter.start()
        packet = ws.sent.get(timeout=2)
        self.assertEqual(packet["op"], 2)
        self.assertEqual(packet["d"]["intents"], (1 << 9) | (1 << 12))
        self.assertEqual(packet["d"]["presence"]["status"], "online")
        self.assertFalse(g.online)
        self.assertTrue(results.empty())
        ws.inbox.put(ready())
        self.assertTrue(results.get(timeout=2))
        starter.join(1)
        self.assertTrue(g.online)
        self.assertEqual(g.user_id, "1234")
        ws.inbox.put({"op": 1})
        self.assertEqual(ws.sent.get(timeout=2), {"op": 1, "d": 4})
        ws.inbox.put({"op": 11})
        g.close()
        self.assertFalse(g.thread.is_alive())
        self.assertFalse(g.online)
        self.api.lease.close.assert_not_called()
        self.assertNotIn(self.api.token, str(self.notify.call_args_list))

    def test_gateway_wakes_direct_and_ambient_consumers_independently(self):
        ws = FakeSocket(hello(), ready())
        g = self.gateway(ws)
        g.watch_channels(["10"])
        g.start()

        def deliver(message, author="7", channel="10", guild="2", **fields):
            data = dict(id=message, channel_id=channel, author={"id": author}, **fields)
            if guild:
                data["guild_id"] = guild
            ws.inbox.put({"op": 0, "t": "MESSAGE_CREATE", "d": data})

        deliver("11", channel="66", mentions=[{"id": "1234"}])
        deliver("12", content="ordinary chat")
        deliver(
            "13",
            mentions=[{"id": "1234"}],
            content="private content stays off the queue",
        )
        deliver("14", author="8", channel="50", guild="")
        deliver("15", author="1234")
        deliver(
            "16",
            author="9",
            type=19,
            message_reference={"channel_id": "10", "message_id": "15"},
        )
        deliver("17", type=19, message_reference={"message_id": "999"})
        deliver("18", author="8", channel="50", guild="")
        deliver("18", author="8", channel="50", guild="")
        deliver("19", author="1234", channel="50", guild="")
        ws.inbox.put({"op": 1})
        ws.sent.get(timeout=2)  # Identify
        ws.sent.get(timeout=2)  # Heartbeat requested after the events above
        self.assertEqual(g.next_activity(ambient_only=True)["message_id"], "12")
        events = []
        while row := g.next_activity(direct_only=True):
            events.append(row)
        self.assertEqual(
            {e["kind"]: e["message_id"] for e in events},
            {"mention": "13", "dm": "18", "reply": "16", "reference": "17"},
        )
        self.assertNotIn("content", str(events))
        self.assertFalse(g.next_activity())
        cancel = threading.Event()
        woke = threading.Event()
        waiter = threading.Thread(
            target=lambda: (g.wait_activity(cancel, 3, direct_only=True), woke.set())
        )
        waiter.start()
        deliver("20", channel="50", guild="")
        self.assertTrue(woke.wait(1), "a DM waited for a polling tick")
        waiter.join()

    def test_resumable_disconnect_uses_saved_host_session_and_sequence(self):
        ws = FakeSocket(hello(), ready(), {"op": 0, "t": "ignored", "s": 19}, {"op": 7})
        g = self.gateway(ws)
        with self.assertRaises(_Retry):
            g._session(ws)
        self.assertEqual(g._address(), REGION)
        self.api.request.assert_not_called()
        g._update("reconnecting")
        resumed = FakeSocket(
            hello(), {"op": 0, "t": "RESUMED", "s": 20}, {"op": 9, "d": False}
        )
        with self.assertRaises(_Retry):
            g._session(resumed)
        self.assertEqual(
            resumed.sent.get_nowait(),
            {
                "op": 6,
                "d": {"token": self.api.token, "session_id": "fake-session", "seq": 19},
            },
        )
        self.assertEqual(g._address(), URL)
        self.api.request.assert_called_once_with("GET", "/gateway/bot")
        self.assertIsNone(g.sequence)

    def test_missing_heartbeat_ack_causes_reconnect(self):
        ws = FakeSocket(hello(), ready())
        g = self.gateway(ws)
        ws.recv = Mock(
            side_effect=[
                json.dumps({"op": 10, "d": {"heartbeat_interval": 1000}}),
                json.dumps(ready()),
                TimeoutError(),
            ]
        )
        with (
            patch("cardinal_discord_gateway.random.random", return_value=0),
            patch(
                "cardinal_discord_gateway.time.monotonic",
                side_effect=[0.0, 0.0, 0.0, 0.5, 1.0],
            ),
            self.assertRaises(_Retry),
        ):
            g._session(ws)
        self.assertEqual(ws.sent.get_nowait()["op"], 2)
        self.assertEqual(ws.sent.get_nowait(), {"op": 1, "d": None})

    def test_terminal_failure_and_exhausted_quota_do_not_retry_login(self):
        for info in (
            {"url": URL, "shards": 2, "session_start_limit": {"remaining": 1}},
            {"url": URL, "session_start_limit": {"remaining": 0}},
            {"url": "wss://example.org", "session_start_limit": {"remaining": 1}},
        ):
            self.api.request.return_value = info
            g = self.gateway(FakeSocket())
            with self.assertRaises(GatewayError):
                g.start()
            self.assertTrue(g.failed)
            self.assertFalse(g.online)
            g.dial.assert_not_called()
        self.api.request.return_value = {
            "url": URL,
            "session_start_limit": {"remaining": 1},
        }
        bad = ready()
        bad["d"]["user"]["bot"] = False
        g = self.gateway(FakeSocket(hello(), bad))
        with self.assertRaisesRegex(GatewayError, "invalid bot session"):
            g.start()

    def test_missing_tunnel_and_nonnative_addresses_never_dial(self):
        with patch("cardinal_discord_gateway.HTTPConnection") as conn:
            with self.assertRaises(GatewayError):
                _dial(self.api, "wss://example.org/")
            self.api.lease.lost.set()
            with self.assertRaises(GatewayError):
                _dial(self.api, URL)
            conn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
