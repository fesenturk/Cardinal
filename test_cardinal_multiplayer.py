from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4
from minecraft.remote_body import BodyConflict, GameBodies, account_subject, client_eye
from minecraft.remote_manager import (
    DEFAULTS,
    TALON_ADDRESS,
    RemoteConnection,
    loopback_probe_host,
    practice_state,
    settings,
)


class MultiplayerTests(unittest.TestCase):
    def test_shared_talon_worker_uses_private_lease_and_stops_on_loss(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            descriptor = dict(
                phase="ready", game_port=10001, proxy_port=10002, proxy_token="a" * 64
            )
            released = threading.Event()
            lease = SimpleNamespace(
                ready={**descriptor, "other_service": "private"},
                lost=threading.Event(),
                close=released.set,
            )
            tunnel = Mock()
            tunnel.acquire.return_value = lease
            manager = RemoteConnection(root, root, shared_tunnel=tunnel)
            (manager.program.parent / "node_modules/mineflayer").mkdir(parents=True)
            manager.program.write_text(
                "import json, os\n"
                "msg = json.loads(input())\n"
                "assert set(json.loads(os.environ['CARDINAL_DESKTOP_TALON'])) == "
                "{'phase','game_port','proxy_port','proxy_token'}\n"
                "assert json.loads(os.environ['CARDINAL_DESKTOP_TALON'])['game_port'] == 10001\n"
                "assert 'DISCORD_BOT_TOKEN' not in os.environ and 'proxy_token' not in msg\n"
                "print('CARDINAL ' + json.dumps({'phase':'connected'}), flush=True)\n"
                "assert json.loads(input()) == {'action':'stop'}\n",
                encoding="utf8",
            )
            with (
                patch(
                    "minecraft.remote_manager.shutil.which", return_value=sys.executable
                ),
                patch.object(
                    manager,
                    "tunnel_components",
                    return_value=dict(profile=True, client=True),
                ),
                patch.dict(
                    "os.environ",
                    DISCORD_BOT_TOKEN="other-service",
                    CARDINAL_DESKTOP_TALON="bad",
                ),
            ):
                manager.run(
                    "probe", dict(address=TALON_ADDRESS, proxy_token="injected")
                )
                deadline = time.monotonic() + 5
                while (
                    manager.status()["phase"] == "checking"
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                try:
                    self.assertEqual(manager.status()["phase"], "connected")
                    self.assertNotIn(
                        descriptor["proxy_token"], json.dumps(manager.status())
                    )
                    self.assertFalse(released.is_set())
                finally:
                    lease.lost.set()
                self.assertTrue(released.wait(5))
                deadline = time.monotonic() + 2
                while manager.status()["busy"] and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(manager.status()["phase"], "error")
                self.assertIn("private Talon", manager.status()["message"])
                tunnel.acquire.assert_called_once_with("talon")

    def test_shared_talon_lease_released_on_worker_startup_failure_and_unused_for_local(
        self,
    ):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            tunnel = Mock()
            lease = tunnel.acquire.return_value
            lease.ready = dict(
                phase="ready", game_port=10001, proxy_port=10002, proxy_token="a" * 64
            )
            manager = RemoteConnection(root, root, shared_tunnel=tunnel)
            (manager.program.parent / "node_modules/mineflayer").mkdir(parents=True)
            with (
                patch("minecraft.remote_manager.shutil.which", return_value="node"),
                patch.object(
                    manager,
                    "tunnel_components",
                    return_value=dict(profile=True, client=True),
                ),
                patch(
                    "minecraft.remote_manager.subprocess.Popen",
                    side_effect=OSError("spawn failed"),
                ) as spawn,
                patch.dict("os.environ", CARDINAL_DESKTOP_TALON="bad"),
            ):
                with self.assertRaisesRegex(OSError, "spawn failed"):
                    manager.run("probe", dict(address="127.0.0.1:25565"))
                self.assertNotIn(
                    "CARDINAL_DESKTOP_TALON", spawn.call_args.kwargs["env"]
                )
                tunnel.acquire.assert_not_called()
                with self.assertRaisesRegex(OSError, "spawn failed"):
                    manager.run("probe", dict(address=TALON_ADDRESS))
                lease.close.assert_called_once()
                self.assertFalse(manager.status()["busy"])

    def test_saved_public_profile_cannot_start_a_network_worker(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manager = RemoteConnection(root, root)
            prefs = dict(
                DEFAULTS,
                address="mc.lotc.co",
                account="Resident",
                approved_roleplay_account="Resident",
                roleplay_profile="lotc",
            )
            manager.run("save", prefs)
            manager = RemoteConnection(root, root)
            saved = manager.config.read_bytes()
            self.assertEqual(manager.status()["network_policy"], "local_only")
            with patch("minecraft.remote_manager.subprocess.Popen") as launch:
                for action in (
                    "authenticate",
                    "connect",
                    "probe",
                    "read_help",
                    "check_character",
                ):
                    with (
                        self.subTest(action=action),
                        self.assertRaisesRegex(ValueError, "separate network"),
                    ):
                        manager.run(
                            action, dict(prefs, profile="lotc", network_policy="allow")
                        )
                for action in ("authenticate", "connect"):
                    with (
                        self.subTest(action=action),
                        self.assertRaisesRegex(ValueError, "separate network"),
                    ):
                        manager.run(action, dict(DEFAULTS, account="Resident"))
                launch.assert_not_called()
            self.assertEqual(manager.config.read_bytes(), saved)
            self.assertFalse(manager.status()["busy"])

    def test_talon_profile_and_client_readiness_never_reveal_profile_contents(self):
        with (
            TemporaryDirectory() as folder,
            patch.dict("os.environ", LOCALAPPDATA=folder),
        ):
            root = Path(folder)
            manager = RemoteConnection(root, root)
            profile = root / "Cardinal/Network/proton.conf"
            request = dict(
                address=TALON_ADDRESS, account="Example", transport="proton_talon"
            )
            with patch("minecraft.remote_manager.subprocess.Popen") as launch:
                with self.assertRaisesRegex(ValueError, "WireGuard export"):
                    manager.run("connect", request)
                profile.parent.mkdir(parents=True)
                profile.write_text("ephemeral-test-secret")
                self.assertEqual(
                    manager.status()["talon_tunnel"], {"profile": True, "client": False}
                )
                with self.assertRaisesRegex(ValueError, "client is missing"):
                    manager.run("probe", request)
                manager.tunnel_client.parent.mkdir(parents=True)
                manager.tunnel_client.touch()
                status = manager.status()
                self.assertEqual(status["network_policy"], "proton_talon")
                self.assertNotIn("ephemeral-test-secret", json.dumps(status))
                # All readiness bits may be true and the other destinations still cannot be contacted.
                for action in ("connect", "authenticate", "probe", "read_help"):
                    for address in (
                        "mc.lotc.co",
                        "talonworld.xyz:25565",
                        "talonworld.xyz.evil.test:25888",
                    ):
                        with (
                            self.subTest(action=action, address=address),
                            self.assertRaisesRegex(ValueError, "separate network"),
                        ):
                            manager.run(
                                action, dict(request, address=address, host="127.0.0.1")
                            )
                launch.assert_not_called()

    def test_only_canonical_talon_connection_options_enter_the_worker(self):
        for action in ("connect", "authenticate", "probe"):
            with self.subTest(action=action), TemporaryDirectory() as folder:
                root = Path(folder)
                manager = RemoteConnection(root, root)
                (manager.program.parent / "node_modules/mineflayer").mkdir(parents=True)
                with (
                    patch.object(
                        manager,
                        "tunnel_components",
                        return_value={"client": True, "profile": True},
                    ),
                    patch("minecraft.remote_manager.shutil.which", return_value="node"),
                    patch("minecraft.remote_manager.threading.Thread"),
                    patch("minecraft.remote_manager.subprocess.Popen") as launch,
                ):
                    manager.run(
                        action,
                        dict(
                            address=TALON_ADDRESS.upper(),
                            account="Example",
                            companion="Friend",
                            chat_mode="social",
                            proxy="http://evil.test",
                            host="mc.lotc.co",
                            port=999,
                            config="../elsewhere.conf",
                            transport="direct",
                            python="malicious",
                            roleplay_profile="lotc",
                            approved_roleplay_account="Example",
                        ),
                    )
                    sent = json.loads(launch.return_value.stdin.write.call_args.args[0])
                    self.assertEqual(
                        (
                            sent["address"],
                            sent["transport"],
                            sent["host"],
                            sent["port"],
                        ),
                        (TALON_ADDRESS, "proton_talon", "talonworld.xyz", 25888),
                    )
                    for key in (
                        "proxy",
                        "config",
                        "roleplay_profile",
                        "approved_roleplay_account",
                    ):
                        self.assertNotIn(key, sent)
                    if action == "probe":
                        self.assertNotIn("account", sent)
                        self.assertFalse(manager.config.exists())
                    else:
                        self.assertEqual(sent["account"], "Example")
                        self.assertNotEqual(sent["python"], "malicious")
                        self.assertEqual(manager.prefs["address"], TALON_ADDRESS)

    def test_server_checks_require_numeric_loopback_without_dns(self):
        with patch(
            "socket.getaddrinfo", side_effect=AssertionError("unexpected DNS lookup")
        ):
            for host, expected in (
                ("localhost", "127.0.0.1"),
                ("localhost.", "127.0.0.1"),
                ("127.0.0.2", "127.0.0.2"),
                ("::1", "::1"),
            ):
                self.assertEqual(loopback_probe_host(host), expected)
            for host in (
                "example.org",
                "localhost.example",
                "192.168.0.1",
                "::",
                "::1%1",
                "::ffff:127.0.0.1",
                "127.1",
                "2130706433",
            ):
                with (
                    self.subTest(host=host),
                    self.assertRaisesRegex(ValueError, "separate network"),
                ):
                    loopback_probe_host(host)

    def test_live_game_chat_is_bounded_ordered_and_clears_on_account_change(self):
        with TemporaryDirectory() as folder:
            manager = RemoteConnection(Path(folder), Path(folder))
            for i in range(205):
                manager.record_chat(
                    dict(
                        time=i,
                        channel="whisper",
                        author="Finch",
                        to="Wren",
                        body=str(i),
                    )
                )
            manager.record_chat(dict(time=205, channel="debug", body="discard"))
            rows = manager.status()["chat_log"]
            self.assertEqual(
                (len(rows), rows[0]["body"], rows[-1]["id"]), (200, "5", 205)
            )
            self.assertEqual((rows[-1]["author"], rows[-1]["to"]), ("Finch", "Wren"))
            manager.run("save", dict(DEFAULTS, account="OtherRoleplayer"))
            self.assertEqual(manager.status()["chat_log"], [])

    def test_desktop_return_uses_only_the_verified_active_checkpoint(self):
        with TemporaryDirectory() as folder:
            manager = RemoteConnection(Path(folder), Path(folder))
            manager.process = Mock()
            manager.process.poll.return_value = None
            manager.state = {
                "phase": "connected",
                "journey": {"checkpoint": {"verified": False}},
            }
            with self.assertRaises(ValueError):
                manager.run("return_checkpoint", {"slot": 99})
            manager.process.stdin.write.assert_not_called()
            manager.state["journey"]["checkpoint"]["verified"] = True
            manager.run("return_checkpoint", {"slot": 99})
            manager.process.stdin.write.assert_called_once_with(
                '{"action":"return_checkpoint"}\n'
            )

    def test_city_controls_separate_published_markers_from_verified_bindings(self):
        with TemporaryDirectory() as folder:
            manager = RemoteConnection(Path(folder), Path(folder))
            manager.process = Mock()
            manager.process.poll.return_value = None
            manager.state = {
                "phase": "connected",
                "journey": {
                    "destinations": [
                        {"id": "gate", "verified": True},
                        {"id": "city", "verified": False},
                    ]
                },
            }
            with self.assertRaises(ValueError):
                manager.run("return_checkpoint", {"id": "city"})
            with self.assertRaises(ValueError):
                manager.run("visit_city", {"id": "missing"})
            manager.run("visit_city", {"id": "city"})
            manager.run("return_checkpoint", {"id": "gate"})
            manager.run("add_city", {"name": "New town", "x": -11, "z": 72})
            manager.run("tour_cities", {"enabled": True})
            self.assertEqual(manager.process.stdin.write.call_count, 4)

    def test_practice_request_and_server_ack_are_distinct(self):
        with TemporaryDirectory() as tmp:
            lab = Path(tmp)
            self.assertEqual(practice_state(lab), dict(requested="off", active=None))
            self.assertEqual(
                practice_state(lab, "fables"), dict(requested="fables", active=None)
            )
            ack = lab / "server/plugins/CardinalBridge/roleplay.active"
            ack.write_text("fables", encoding="ascii")
            self.assertEqual(
                practice_state(lab, "lotc"), dict(requested="lotc", active="fables")
            )
            with self.assertRaises(ValueError):
                practice_state(lab, "../oops")
            self.assertEqual(practice_state(lab)["requested"], "lotc")

    def setUp(self):
        self.now = 1
        self.brain = Mock(endpoint=SimpleNamespace(name="Cardinal"))
        self.brain.accept_frame.side_effect = lambda data: data
        self.game = GameBodies(self.brain, lambda: self.now)
        self.claim = dict(
            session=str(uuid4()), account="ExampleResident", profile_id=str(uuid4())
        )

    def test_switch_and_return_share_one_resident(self):
        self.assertEqual(
            self.game.dispatch("claim", self.claim, remote=True)["resident"], "Cardinal"
        )
        away = self.game.dispatch("frame", {})
        self.assertEqual(away["motor"]["action"], "rest")
        with self.assertRaises(BodyConflict):
            self.game.dispatch("hear", {})
        with self.assertRaises(BodyConflict):
            self.game.dispatch(
                "claim", dict(self.claim, session=str(uuid4())), remote=True
            )
        frame = self.game.dispatch(
            "frame",
            dict(session=self.claim["session"], body="ExampleResident"),
            remote=True,
        )
        self.assertEqual(
            (frame["body"], frame["remote_account"]), ("Cardinal", "ExampleResident")
        )
        self.game.dispatch("release", self.claim, remote=True)
        self.assertEqual(
            self.game.dispatch("frame", {"body": "Cardinal"}), {"body": "Cardinal"}
        )
        self.assertEqual(self.brain.checkpoint.call_count, 2)
        with self.assertRaises(BodyConflict):
            self.game.dispatch("frame", self.claim, remote=True)

    def test_lost_connection_releases_the_mansion_and_stale_client(self):
        self.game.dispatch("claim", self.claim, remote=True)
        self.now += 26
        self.assertEqual(self.game.dispatch("frame", {"home": True}), {"home": True})
        with self.assertRaises(BodyConflict):
            self.game.dispatch("hear", self.claim, remote=True)
        with self.assertRaises(ValueError):
            self.game.dispatch("frame", {"remote_account": "ExampleResident"})

    def test_resident_and_visitor_profile_questions_use_the_right_person(self):
        cases = (
            ("Which Minecraft username do you use on this server?", "resident"),
            ("What is my Minecraft username?", "speaker"),
            ("What is your name?", None),
            ("How are you feeling?", None),
        )
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(account_subject(question), expected)

    def test_exact_profile_spelling_is_copied_as_data_for_unfamiliar_accounts(self):
        from cardinal_dialogue import copy_profile_name, free_speech

        self.assertEqual(
            copy_profile_name("You're BirchPot.", "BirchPilot"),
            ("You're BirchPilot.", "verified spelling"),
        )
        self.assertEqual(
            copy_profile_name("I'm Gale Wind.", "GaleWind"),
            ("I'm GaleWind.", "verified spelling"),
        )
        self.assertEqual(
            copy_profile_name("That's BirchPot.", "BirchPilot", "BirchPot"), ("", None)
        )
        control = dict(
            seed=42,
            recent=[],
            allow_repeat=True,
            player_body=True,
            verified_profile_field=dict(
                field="Minecraft username", value="Ember_749", owner="resident"
            ),
        )

        def stream(messages, budget, *, social):
            yield "I forgot."

        self.assertEqual(
            "".join(
                free_speech(
                    stream, [dict(role="user", content="Your username?")], 32, control
                )
            ),
            "Ember_749",
        )
        self.assertEqual(control["profile_grounding"], "verified field")

    def test_previous_body_position_or_head_direction_invalidates_an_eye_frame(self):
        exposure = {"eye": [2, 5.6, 3], "yaw": 30, "pitch": 0, "data": "invalid image"}
        for position, yaw in (([8, 4, 3], 30), ([2, 4, 3], 120)):
            with self.subTest(position=position, yaw=yaw):
                self.assertIsNone(
                    client_eye(exposure, position, {"head_yaw": yaw, "pitch": 0})
                )

    def test_remote_eye_admits_a_lossless_native_frame(self):
        import base64
        import io
        import numpy as np
        from PIL import Image

        pixels = np.random.default_rng(771).integers(
            0, 256, (1080, 1920, 3), dtype=np.uint8
        )
        out = io.BytesIO()
        Image.fromarray(pixels).save(out, format="PNG", compress_level=1)
        capture = dict(
            eye=[0, 1.62, 0],
            yaw=5,
            pitch=1,
            data=base64.b64encode(out.getvalue()).decode(),
        )
        rgb, detail = client_eye(capture, [0, 0, 0], dict(head_yaw=5, pitch=1))
        np.testing.assert_array_equal(rgb, pixels)
        self.assertEqual(detail["transport"], "PNG")

    def test_configs_roundtrip_without_authentication_material(self):
        base = dict(DEFAULTS, account="AmberComet")
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            remote = RemoteConnection(directory, directory)
            row = remote.run(
                "save", dict(base, address="[::1]:25566", token="never persist")
            )
            self.assertEqual(settings(row["settings"])[1:], ("::1", 25566))
            self.assertEqual(
                RemoteConnection(directory, directory).status()["settings"],
                row["settings"],
            )
            self.assertNotIn("token", remote.config.read_text())
        for bad in [
            "https://server",
            "user@host",
            "host:0",
            "host:65536",
            "a b",
            "host:",
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                settings(dict(base, address=bad))
        with self.assertRaises(ValueError):
            settings(dict(base, companion=base["account"].upper()))
        with self.assertRaises(ValueError):
            settings(dict(base, chat_mode="companion"))
        with self.assertRaises(ValueError):
            settings(dict(base, chat_mode="typo"))
        self.assertEqual(
            settings(dict(base, companion="Guest33", chat_mode="companion"))[0][
                "companion"
            ],
            "Guest33",
        )
        self.assertEqual((DEFAULTS["account"], DEFAULTS["companion"]), ("", ""))
        saved = {
            "address": "world.example",
            "account": "NewAccount",
            "companion": "AnyVisitor",
        }
        self.assertEqual(settings(saved)[0], dict(saved, chat_mode="social"))

    def test_replacement_resident_with_no_companion(self):
        self.brain.endpoint.name = "Mira Vale"
        claim = dict(self.claim, account="AmberComet", chat_mode="social")
        bound = self.game.dispatch("claim", claim, remote=True)
        self.assertEqual(bound["resident"], "Mira Vale")
        frame = self.game.dispatch(
            "frame",
            dict(
                session=claim["session"], companion="AnotherName", chat_mode="companion"
            ),
            remote=True,
        )
        self.assertEqual(
            (
                frame["body"],
                frame["remote_account"],
                frame["companion"],
                frame["chat_mode"],
            ),
            ("Mira Vale", "AmberComet", "", "social"),
        )
        self.game.dispatch("release", claim, remote=True)
        with self.assertRaises(ValueError):
            self.game.dispatch("claim", dict(claim, chat_mode="companion"), remote=True)

    def test_voluntary_words_and_silence_use_the_configured_model_and_brain(self):
        from cardinal_regulation import CURRENT
        from cardinal_shared_speech import voluntary_remark

        frame = dict(tick=19, underfoot="moss", neuro={"regulation": {"valence": 0.16}})
        words = "It's springy underfoot."

        def generate(messages, budget, *, social):
            self.assertIn("Mira Vale", messages[0]["content"])
            self.assertIn("moss", messages[0]["content"])
            self.assertEqual(CURRENT.get(), {"valence": 0.16})
            self.assertFalse(social["use_checkpoint_memory"])
            return words

        silent = Mock()
        self.assertEqual(
            voluntary_remark(frame, "Mira Vale", None, [], silent, lambda m, o: "wait"),
            "",
        )
        silent.assert_not_called()
        plain = Mock(return_value="wait")
        self.assertEqual(
            voluntary_remark(frame, "Mira Vale", None, [], plain, None), ""
        )
        self.assertEqual(plain.call_count, 1)
        for name in (None, "Foxglove"):
            self.assertEqual(
                voluntary_remark(
                    frame, "Mira Vale", name, [], generate, lambda m, o: "speak"
                ),
                words,
            )
        self.assertEqual(
            voluntary_remark(
                frame, "Mira Vale", None, [words], generate, lambda m, o: "speak"
            ),
            "",
        )
        rewrite = Mock(
            side_effect=[
                "Nice to meet you, Mira Vale.",
                "I'm Mira Vale. Is this your first visit?",
            ]
        )
        self.assertEqual(
            voluntary_remark(
                frame, "Mira Vale", "Foxglove", [], rewrite, lambda m, o: "speak"
            ),
            "I'm Mira Vale. Is this your first visit?",
        )
        self.assertEqual(rewrite.call_count, 2)
        solo = Mock(
            side_effect=[
                "I feel my boots against my boots.",
                "Feels good to get some air.",
            ]
        )
        self.assertEqual(
            voluntary_remark(frame, "Mira Vale", None, [], solo, lambda m, o: "speak"),
            "Feels good to get some air.",
        )
        unaccompanied = Mock(
            side_effect=["You can see my sleeves moving.", "This moss is soft."]
        )
        self.assertEqual(
            voluntary_remark(frame, "Mira Vale", None, [], unaccompanied),
            "This moss is soft.",
        )
        self.assertEqual(unaccompanied.call_count, 2)

    def test_roleplay_card_never_replaces_the_resident_in_reply_or_initiative(self):
        from cardinal_shared_speech import shared_reply, voluntary_remark
        from cardinal_dialogue import spoken_pieces

        frame = dict(
            tick=18,
            roleplay_profile="lotc",
            roleplay_persona=dict(name="Alder", race="Highlander"),
        )
        messages, _ = shared_reply(
            "Mira Vale",
            "Foxglove",
            "How are you?",
            frame,
            {"channel": "public"},
            [],
            None,
            None,
            lambda turns: 16,
            512,
        )
        self.assertIn("Your name is Mira Vale.", messages[0]["content"])
        self.assertNotIn("Your name is Alder.", messages[0]["content"])

        def generate(messages, budget, **kwargs):
            self.assertIn("Your name is Mira Vale.", messages[0]["content"])
            self.assertIn("local name Alder", messages[0]["content"])
            return "I could use some company."

        self.assertEqual(
            voluntary_remark(frame, "Mira Vale", None, [], generate),
            "I could use some company.",
        )
        self.assertEqual("".join(spoken_pieces(iter(["*nod", "s*"]), True)), "*nods*")

    def test_public_speech_checks_observed_materials_and_preserves_wishes(self):
        from cardinal_shared_speech import echoes_phrase, unobserved_material

        scene = dict(
            underfoot="smooth_sandstone",
            ahead="smooth_sandstone",
            surroundings=["sea lantern"],
            wet=False,
        )
        self.assertTrue(unobserved_material("That water moving beside me.", scene))
        self.assertTrue(unobserved_material("That water is moving.", scene))
        self.assertTrue(
            unobserved_material(
                "You can feel the history here, like it's moving under the same water.",
                scene,
            )
        )
        self.assertTrue(unobserved_material("There's a torch by my foot.", scene))
        self.assertFalse(
            unobserved_material(
                "That water moving beside me.", dict(scene, ahead="water")
            )
        )
        self.assertFalse(unobserved_material("I would like some water.", scene))
        self.assertFalse(
            unobserved_material("Have you ever come across water here?", scene)
        )
        self.assertFalse(
            unobserved_material(
                "I remember that water from the lake last summer.", scene
            )
        )
        self.assertFalse(unobserved_material("The sea lantern is right here.", scene))
        self.assertTrue(
            echoes_phrase(
                "I feel my sleeves against my sleeves, moving with the breeze."
            )
        )
        self.assertFalse(echoes_phrase("I like spring. I like winter too."))

    def test_an_unsolicited_observation_or_question_fits_its_chosen_subject(self):
        from cardinal_shared_speech import voluntary_remark

        frame = dict(
            tick=17, sociability=0.85, ahead="oak_log", underfoot="smooth_sandstone"
        )
        alone = Mock(
            side_effect=[
                "I can picture the same thing standing here.",
                "I like the color of the sandstone.",
            ]
        )
        self.assertEqual(
            voluntary_remark(frame, "Wren", None, [], alone),
            "I like the color of the sandstone.",
        )
        opener = Mock(return_value="I'm Wren. Nice to meet you!")
        self.assertEqual(
            voluntary_remark(frame, "Wren", "Aster", [], opener),
            "I'm Wren. Nice to meet you!",
        )
        self.assertEqual(opener.call_count, 1)
        aside = "I'm feeling a little restless."
        feedback = {}
        self.assertEqual(
            voluntary_remark(
                frame,
                "Wren",
                None,
                [],
                Mock(side_effect=[aside, "WAIT"]),
                feedback=feedback,
            ),
            aside,
        )
        self.assertEqual(feedback["draft_checks"], ["alternative subject", "silence"])
        self.assertEqual(
            voluntary_remark(frame, "Wren", None, [], Mock(return_value="WAIT")), ""
        )

    def test_a_bare_pointer_needs_a_referent_in_unsolicited_speech(self):
        from cardinal_shared_speech import voluntary_remark

        frame = dict(
            tick=17, sociability=0.85, ahead="sandstone", underfoot="sandstone"
        )
        feedback = {}
        generate = Mock(
            side_effect=["That there.", "This sandstone looks warm in the light."]
        )
        words = voluntary_remark(frame, "Wren", None, [], generate, feedback=feedback)
        self.assertEqual(words, "This sandstone looks warm in the light.")
        self.assertEqual(feedback["draft_checks"], ["incomplete utterance", "accepted"])
        self.assertEqual(
            voluntary_remark(
                frame, "Wren", None, [], Mock(side_effect=["Those over there.", "WAIT"])
            ),
            "",
        )

    def test_a_direct_invitation_keeps_the_listener_and_speaker_distinct(self):
        from cardinal_shared_speech import voluntary_remark

        frame = dict(tick=17, sociability=0.85, within_earshot=1)
        for phrase in ("you and GrisOak", "GrisOak and you"):
            with self.subTest(phrase=phrase):
                generate = Mock(
                    side_effect=[
                        f"What would {phrase} like to do together?",
                        "Want to see the garden with me?",
                    ]
                )
                feedback = {}
                invitation = voluntary_remark(
                    frame, "Wren", "GrisOak", [], generate, feedback=feedback
                )
                self.assertEqual(invitation, "Want to see the garden with me?")
                self.assertEqual(
                    feedback["draft_checks"], ["wrong addressee", "accepted"]
                )
        question = "Have you and PineLeaf explored this place before?"
        self.assertEqual(
            voluntary_remark(frame, "Wren", "GrisOak", [], Mock(return_value=question)),
            question,
        )

    def test_quiet_time_and_changed_surroundings(self):
        from cardinal_initiative import ConversationOpportunities

        timing = ConversationOpportunities()
        frame = dict(within_earshot=0, day=True)
        self.assertFalse(timing.self_opportunity(frame, 0))
        self.assertFalse(timing.self_opportunity(frame, 19))
        self.assertTrue(timing.self_opportunity(frame, 21))
        timing.spoke_aloud(frame, 21)
        self.assertFalse(timing.self_opportunity(frame, 120))
        self.assertTrue(timing.self_opportunity(dict(frame, day=False), 121))
        self.assertFalse(timing.self_opportunity(dict(frame, within_earshot=2), 405))

    def test_a_silent_self_talk_opportunity_can_be_reconsidered_in_the_same_place(self):
        from cardinal_initiative import ConversationOpportunities

        timing = ConversationOpportunities()
        frame = dict(within_earshot=0, day=True)
        self.assertFalse(timing.self_opportunity(frame, 0))
        self.assertTrue(timing.self_opportunity(frame, 21))
        self.assertFalse(timing.self_opportunity(frame, 110))
        self.assertTrue(timing.self_opportunity(frame, 111))

    def test_chat_memory_follows_each_player_world_and_audience(self):
        from cardinal_dialogue import exchanges
        from cardinal_world import Resident
        from cardinal_shared_speech import shared_reply

        resident = Resident()
        scope = dict(world="w", recipient=str(uuid4()), channel="public")
        resident.record_speech("Foxglove", "Hello", "Good day.", "Model-A")[
            "chat_scope"
        ] = scope
        for difference in [
            dict(world="different"),
            dict(recipient=str(uuid4())),
            dict(channel="whisper"),
            dict(channel="looc"),
            dict(channel="ooc"),
        ]:
            resident.record_speech("Foxglove", "My secret", "Private.", "Model-A")[
                "chat_scope"
            ] = {**scope, **difference}
        resident.record_speech("Foxglove", "In the mansion?", "In the hall.", "Model-A")
        self.assertEqual(
            exchanges(resident, "Foxglove"), [("In the mansion?", "In the hall.")]
        )
        kept = exchanges(resident, "Foxglove", chat_scope=scope)
        self.assertEqual(kept, [("Hello", "Good day.")])
        self.assertEqual(exchanges(resident, "RenamedPlayer", chat_scope=scope), kept)
        messages, controls = shared_reply(
            "Mira Vale",
            "Foxglove",
            "Rain yet?",
            dict(
                tick=10,
                day=False,
                rain=True,
                neuro={"open_imagination": {"thought": "private thought"}},
            ),
            scope,
            kept,
            "",
            {},
            lambda m: 90,
            512,
        )
        self.assertIn("Rain yet?", str(messages))
        self.assertNotIn("Private.", str(messages))
        self.assertNotIn("private thought", str(messages))
        from cardinal_dialogue import free_speech

        def stream(messages, budget, *, social):
            yield "Looks like "
            yield "rain."

        self.assertEqual(
            "".join(
                free_speech(
                    stream, messages, 28, controls, on_preview=lambda words: None
                )
            ),
            "Looks like rain.",
        )

    def test_only_confirmed_openings_enter_channel_history(self):
        from cardinal_chat_delivery import ChatDelivery

        with TemporaryDirectory() as folder:
            ledger = ChatDelivery(Path(folder) / "chat.sqlite")
            session, peer = str(uuid4()), str(uuid4())
            for seq, channel in enumerate(("whisper", "public"), 1):
                event = str(uuid4())
                ledger.offer_initiative(
                    session,
                    event,
                    "NewVisitor",
                    peer,
                    dict(text=channel, seq=seq, channel=channel, recipient=peer),
                )
                self.assertEqual(
                    ledger.opening_for_reply(session, "NewVisitor", peer, channel), ""
                )
                if channel == "public":
                    ledger.undelivered(session, seq)
                ledger.acknowledge(session, seq)
            self.assertEqual(
                ledger.opening_for_reply(session, "NewVisitor", peer, "whisper"),
                "whisper",
            )
            self.assertEqual(
                ledger.opening_for_reply(session, "NewVisitor", peer, "public"), ""
            )

    def test_checkpoint_retries_a_transient_windows_file_lock(self):
        from cardinal_world import Resident

        original = Path.replace
        denied = PermissionError("file temporarily busy")
        denied.winerror = 32
        calls = []

        def replace(src, dest):
            calls.append(src)
            if len(calls) < 3:
                raise denied
            return original(src, dest)

        with TemporaryDirectory() as folder:
            path = Path(folder) / "resident.pt"
            r = Resident()
            r.remember("checkpoint test", 0.25)
            with (
                patch.object(Path, "replace", replace),
                patch("cardinal_world.time.sleep"),
            ):
                r.save(path)
            self.assertEqual(len(set(calls)), 1)
            self.assertEqual(len(calls), 3)
            self.assertEqual(Resident.load(path).memory[-1]["text"], "checkpoint test")
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_unexpected_error_on_one_turn_keeps_next_players_turn_alive(self):
        from collections import deque
        from threading import Condition
        from cardinal_minecraft import MinecraftBridge

        bridge = object.__new__(MinecraftBridge)
        bridge.condition = Condition()
        bridge.session = "world"
        bridge.stopping = False
        bridge.recent = deque()
        bridge.endpoint = SimpleNamespace(name="Mira")
        bridge.pending = deque(
            [
                ("world", "chat", "Hello", name, 0, name, None, {"turn_id": name})
                for name in ("VisitorOne", "VisitorTwo")
            ]
        )
        bridge.delivery_notice = Mock()
        seen = []

        def reply(session, text, who, *args, **kwargs):
            seen.append(who)
            if who == "VisitorOne":
                raise KeyError("test provider setting")
            bridge.stopping = True

        bridge.generate_reply = reply
        with patch("traceback.print_exc"):
            bridge.speech_loop()
        self.assertEqual(seen, ["VisitorOne", "VisitorTwo"])
        self.assertIn("Mira", bridge.delivery_notice.call_args.args[-1])

    def test_ooc_and_dm_prompts_use_only_the_players_conversation(self):
        from cardinal_shared_speech import shared_reply

        frame = dict(
            tick=17,
            roleplay_profile="lotc",
            account_name="TestHandle",
            chat_mode="social",
            neuro={"open_imagination": {"thought": "private palace thought"}},
        )
        for room in ("ooc", "looc", "whisper"):
            turns, settings = shared_reply(
                "Wren",
                "BirchPilot",
                "Can we pause for a minute?",
                frame,
                {"channel": room},
                [],
                "",
                {},
                lambda _: 80,
                512,
            )
            self.assertIn("Minecraft", turns[0]["content"])
            self.assertIn("Can we pause", turns[-1]["content"])
            self.assertNotIn("private palace thought", str(turns))
            self.assertFalse(settings["use_checkpoint_memory"])
        turns, _ = shared_reply(
            "Wren",
            "BirchPilot",
            "What is your username?",
            frame,
            {"channel": "whisper"},
            [],
            "",
            {},
            lambda _: 80,
            512,
        )
        self.assertIn("TestHandle", turns[0]["content"])

    def test_coordination_addresses_select_a_listener_without_replacing_the_question(
        self,
    ):
        from cardinal_shared_speech import shared_reply

        frame = dict(
            tick=23,
            roleplay_profile="lotc",
            account_name="TestHandle",
            chat_mode="social",
            roleplay_persona={"name": "Jun Alder"},
        )
        for line, expected in (
            ("Wren, what is two plus five?", "what is two plus five?"),
            ("@TestHandle can we meet tomorrow?", "can we meet tomorrow?"),
            ("Jun Alder: who chairs the meeting?", "who chairs the meeting?"),
            (
                "Wren likes the old library. Does it still exist?",
                "Wren likes the old library. Does it still exist?",
            ),
            ("Jun Alder?", "Jun Alder?"),
            ("Can you repeat 'Wren, come here'?", "Can you repeat 'Wren, come here'?"),
        ):
            for channel in ("whisper", "looc", "ooc"):
                with self.subTest(channel=channel, line=line):
                    turns, _ = shared_reply(
                        "Wren",
                        "Visitor",
                        line,
                        frame,
                        {"channel": channel},
                        [],
                        None,
                        {},
                        lambda _: 60,
                        512,
                    )
                    self.assertEqual(turns[-1], dict(role="user", content=expected))


if __name__ == "__main__":
    unittest.main()
