from collections import deque
from pathlib import Path
import tempfile
import unittest

from cardinal_chat_delivery import ChatDelivery
from cardinal_minecraft import MinecraftBridge
from embodied_motivation import choose_behavior


class DeliveryAndBehaviorTests(unittest.TestCase):
    def test_paper_channel_reaches_generation_preview_and_addressed_reply(self):
        import threading
        import time
        import uuid
        from cardinal_world import Resident
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / "resident.pt"
            Resident().save(state)
            session, world, guest = (str(uuid.uuid4()) for _ in range(3))
            previews = []

            def generate(prompt, budget):
                previews.append((dict(bridge.active_speech), prompt))
                return "I'll meet you at the bridge in five minutes."

            bridge = MinecraftBridge(
                state, threading.Lock(), Path(temp) / "key", generate=generate
            )
            try:
                bridge.session = session
                bridge.delivery.enter_world(session, world)
                bridge.frame = dict(
                    body_type="player",
                    place="hall",
                    position=[0, 0, 0],
                    tick=100,
                    food=20,
                    world_id=world,
                    table_action={},
                    pose={},
                    neuro=bridge.connectome.readout(),
                )
                bridge.receive_contact = Mock(
                    side_effect=AssertionError(
                        "Coordination entered in-character processing"
                    )
                )
                after = 0
                for profile, channel in (
                    (None, "whisper"),
                    ("lotc", "looc"),
                    ("fables", "ooc"),
                ):
                    with self.subTest(profile=profile, channel=channel):
                        bridge.seen_at = time.monotonic()
                        bridge.frame["roleplay_profile"] = profile
                        event = str(uuid.uuid4())
                        request = dict(
                            session=session,
                            speaker="Ari",
                            text="When can we meet at the bridge?",
                            channel=channel,
                            recipient=guest,
                            event_id=event,
                        )
                        self.assertTrue(bridge.hear(request)["queued"])
                        self.assertTrue(bridge.hear(request)["duplicate"])
                        reply = bridge.wait_for_speech(session, after, 5)
                        self.assertIsNotNone(reply)
                        self.assertEqual(
                            (reply["turn"], reply["channel"], reply["recipient"]),
                            (event, channel, guest),
                        )
                        self.assertEqual(
                            reply["text"],
                            "I'll meet you at the bridge in five minutes.",
                        )
                        resident = Resident.load(state)
                        receipt = next(
                            r
                            for r in resident.speech_receipts.values()
                            if r.get("chat_event") == event
                        )
                        self.assertEqual(
                            receipt["chat_scope"],
                            dict(world=world, channel=channel, recipient=guest),
                        )
                        self.assertFalse(
                            any(
                                request["text"] in memory["text"]
                                for memory in resident.memory
                            )
                        )
                        preview, prompt = previews[-1]
                        self.assertEqual(
                            (preview["turn"], preview["channel"], preview["recipient"]),
                            (event, channel, guest),
                        )
                        self.assertIn(request["text"], str(prompt))
                        after = reply["seq"]
                del request["recipient"]
                with self.assertRaises(ValueError):
                    bridge.hear(request)
                bridge.frame.pop("roleplay_profile")
                with self.assertRaises(ValueError):
                    bridge.hear(dict(request, channel="looc", recipient=guest))
            finally:
                bridge.close()
                bridge.worker.join(5)

    def test_utterance_memory_respects_acknowledgement_channel_and_listener(self):
        from cardinal_spoken_memory import evidence_for, heard_record
        from cardinal_world import Resident

        with tempfile.TemporaryDirectory() as temp:
            inbox = ChatDelivery(Path(temp) / "speech.db")
            for event, listener, recipient, channel, words in (
                ("self", "@self", None, None, "I felt dizzy after the climb."),
                ("neighbor", "Bea", "B", None, "I carried a brass lantern."),
                ("secret", "Bea", "B", "whisper", "I hid a blue envelope."),
                ("public", "Bea", "B", "public", "I fixed a green wheel."),
            ):
                seq = inbox.offer_initiative(
                    "world",
                    event,
                    listener,
                    recipient,
                    dict(text=words, channel=channel),
                )
                inbox.acknowledge("world", seq)
            inbox.offer_initiative(
                "world", "pending", "Ari", "A", dict(text="I planted a plum tree.")
            )
            rows = inbox.heard_statements("world", "A", "Ari", None)
            self.assertEqual([row["event"] for row in rows], ["self"])
            self.assertEqual(
                [
                    row["event"]
                    for row in inbox.heard_statements("world", "A", "Ari", "public")
                ],
                ["public"],
            )
            self.assertEqual(inbox.heard_statements("world", "A", "Ari", "whisper"), [])
            self.assertEqual(inbox.heard_statements("other", "A", "Ari", None), [])
            record = heard_record(Resident(), rows)
            self.assertEqual(
                evidence_for("but you said you felt dizzy", record)["event"], "self"
            )
            self.assertIsNone(evidence_for("but you said I felt dizzy", record))
            self.assertIsNone(evidence_for("but you said you never felt dizzy", record))
            self.assertIsNone(evidence_for("don't lie to me", record))

    def test_unrelated_or_false_claim_cannot_replace_a_verified_utterance(self):
        from cardinal_spoken_memory import recall_speech
        from unittest.mock import patch

        settings = dict(resident_name="River", seed=1)
        record = dict(
            quote="I misplaced the ladder.",
            later="I didn't say that.",
            kind="challenge",
        )
        candidates = iter(
            ("I am an assistant.", "You're right. I misplaced the ladder.")
        )
        with patch("cardinal_memory_voice.wording", return_value=None):
            result = recall_speech(
                None,
                "Really?",
                40,
                settings,
                record,
                lambda *a, **kw: [next(candidates)],
            )
        self.assertEqual(result, "You're right. I misplaced the ladder.")
        self.assertEqual(settings["recall_rendering"], "grounded spoken memory")

    def test_audible_self_remark_survives_server_restart_and_reaches_the_normal_chat_path(
        self,
    ):
        import threading
        import time
        import uuid
        from cardinal_memory_voice import fitted
        from cardinal_world import Resident

        if not fitted():
            self.skipTest("Speech memory weights unavailable")
        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / "resident.pt"
            Resident().save(state)
            archive = ChatDelivery(state.with_suffix(".chat.sqlite3"))
            session, previous, world, guest = (str(uuid.uuid4()) for _ in range(4))
            archive.enter_world(previous, world)
            seq = archive.offer_initiative(
                previous,
                "first",
                "@self",
                None,
                dict(text="I misplaced the brass compass."),
            )
            archive.acknowledge(previous, seq)
            # Transport can expire its retry queue after seven days.
            with archive.connection() as db:
                db.execute("DELETE FROM turn WHERE session=?", (previous,))
            bridge = MinecraftBridge(
                state,
                threading.Lock(),
                Path(temp) / "key",
                generate=lambda *_: self.fail("Expected a witnessed recollection"),
            )
            try:
                bridge.session = session
                bridge.seen_at = time.monotonic()
                bridge.delivery.enter_world(session, world)
                bridge.frame = dict(
                    body_type="player",
                    place="hall",
                    position=[0, 0, 0],
                    tick=100,
                    food=20,
                    world_id=world,
                    table_action={},
                    pose={},
                    neuro=bridge.connectome.readout(),
                )
                words = bridge.generate_reply(
                    session,
                    "But you said you misplaced the brass compass",
                    "Ari",
                    "chat",
                    time.monotonic(),
                    recipient=guest,
                )
                self.assertIn("I misplaced the brass compass", words)
                self.assertEqual(
                    bridge.snapshot()["events"][-1]["speech_receipt"][
                        "recalled_utterance"
                    ]["event"],
                    "first",
                )
                other = str(uuid.uuid4())
                bridge.delivery.enter_world(other, str(uuid.uuid4()))
                self.assertEqual(
                    bridge.delivery.heard_statements(other, guest, "Ari", None), []
                )
            finally:
                bridge.close()
                bridge.worker.join(5)

    def test_inline_emphasis_reaches_player_before_generation_finishes(self):
        from cardinal_dialogue import spoken_pieces

        emitted = []

        def native():
            for token in ("Bring ", "*", "*", "warm", " socks", "**", "."):
                emitted.append(token)
                yield token

        stream = spoken_pieces(native())
        self.assertEqual(next(stream), "Bring ")
        self.assertEqual(next(stream), "warm")
        self.assertEqual(emitted[-1], "warm")
        self.assertEqual("".join(stream), " socks.")

    def test_unrelated_software_intro_is_redrafted_without_censoring_a_question_about_assistants(
        self,
    ):
        from cardinal_dialogue import generated_speech, irrelevant_interface_claim

        candidates = iter(("I am an assistant.", "I remember our walk."))
        settings = dict(
            seed=2,
            recent=[],
            allow_repeat=False,
            player_body=True,
            resident_name="River",
        )
        answer = "".join(
            generated_speech(
                lambda *args, **kwargs: iter([next(candidates)]),
                [dict(role="user", content="What do you remember about yesterday?")],
                36,
                settings,
            )
        )
        self.assertEqual(answer, "I remember our walk.")
        self.assertFalse(
            irrelevant_interface_claim(
                "I am an assistant.", "Are you the librarian's assistant?"
            )
        )

    def test_player_wording_round_trips_across_emphasis_and_split_tokens(self):
        from cardinal_dialogue import free_speech

        with tempfile.TemporaryDirectory() as temp:
            inbox = ChatDelivery(Path(temp) / "inbox.db")
            words = "That was fucking brilliant."
            inbox.accept("world", "turn", "Jo", None, words, {})
            self.assertEqual(inbox.recover("world", 0)[0][0][3], words)
        examples = (
            ("That was *fucking* brilliant.", words),
            ("*nods* That was **damn** good.", "That was damn good."),
            ("Fuck! I lost the map.", "Fuck! I lost the map."),
            ("It is f**king late.", "It is f**king late."),
        )
        for raw, expected in examples:
            with self.subTest(raw=raw):

                def stream(*args, **kwargs):
                    return iter(raw)

                self.assertEqual(
                    "".join(
                        free_speech(
                            stream,
                            [],
                            52,
                            dict(
                                recent=[], allow_repeat=False, player_body=True, seed=4
                            ),
                        )
                    ),
                    expected,
                )

    def test_text_retry_survives_reopen_and_cannot_repeat_a_motor_action(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "inbox.db"
            inbox = ChatDelivery(path)
            for event in ("text", "physical"):
                inbox.accept("world", event, "Jo", None, "hello", {})
            inbox.mark_physical("world", "physical")
            self.assertTrue(inbox.retry_speech("world", "text"))
            self.assertFalse(ChatDelivery(path).retry_speech("world", "text"))
            self.assertFalse(ChatDelivery(path).retry_speech("world", "physical"))

    def test_focus_redraft_keeps_a_relevant_boundary(self):
        from cardinal_dialogue import free_speech

        questions = [
            {"role": "system", "content": "A private scene."},
            {"role": "user", "content": "What kind of closeness feels right to you?"},
        ]
        controls = dict(
            recent=[],
            allow_repeat=False,
            player_body=True,
            seed=4,
            focus_alignment=["I would like to hold hands with my partner."],
        )
        with self.subTest("irrelevant first draft"):
            drafts = iter(
                ["My sleeves are already there.", "I would like to hold hands."]
            )
            self.assertEqual(
                "".join(
                    free_speech(
                        lambda *a, **k: iter([next(drafts)]), questions, 50, controls
                    )
                ),
                "I would like to hold hands.",
            )
            self.assertTrue(controls["focus_redrafted"])
        with self.subTest("a relevant refusal"):
            drafts = iter(["I don't want you to touch me without asking."])
            self.assertEqual(
                "".join(
                    free_speech(
                        lambda *a, **k: iter([next(drafts)]), questions, 50, controls
                    )
                ),
                "I don't want you to touch me without asking.",
            )
            self.assertFalse(controls["focus_redrafted"])

    def test_a_simulated_drive_can_be_expressed_without_reversing_an_answer(self):
        from cardinal_dialogue import free_speech, focus_conversation
        from cardinal_regulation import regulating, CURRENT

        question = "Can we have sex?"
        thought = "I feel a strong physical longing."
        dream = dict(
            id=7,
            controller_focus=True,
            subject=thought,
            felt_needs={"sexual_desire": 0.91, "thirst": 0.0},
            scene_attention={"episode": 7, "paths": {"thought": {"recalled": thought}}},
        )
        frame = {
            "neuro": {
                "regulation": dict(
                    valence=0.4, arousal=0.35, affiliation=0.1, exploration=0.2
                ),
                "open_imagination": dream,
            }
        }
        opts = dict(recent=[], allow_repeat=False, player_body=True, seed=4)
        messages = focus_conversation(
            [{"role": "user", "content": question}],
            opts,
            {"episode": 7, "thought": thought, "drives": dream["felt_needs"]},
        )
        self.assertEqual(opts["focus_expression"], ("sexual_desire", 0.91))
        for addition, expected in (
            ("I'm quite turned on.", "No. I'm quite turned on."),
            ("Yes, let's do that!", "No."),
        ):
            drafts = iter(["No.", addition])
            with regulating(frame):
                self.assertEqual(CURRENT.get()["felt_needs"], dream["felt_needs"])
                self.assertEqual(
                    "".join(
                        free_speech(
                            lambda *a, **k: iter([next(drafts)]), messages, 48, opts
                        )
                    ),
                    expected,
                )
        plain = dict(recent=[], seed=1)
        focus_conversation(
            [{"role": "user", "content": "What time is it?"}],
            plain,
            {"episode": 7, "thought": thought, "drives": dream["felt_needs"]},
        )
        self.assertNotIn("focus_expression", plain)

    def test_retryable_probe_yields_before_any_text_is_published(self):
        import json
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen
        from balanced_serve import ModelServer

        entered, proceed = threading.Event(), threading.Event()

        class Decoder:
            device = SimpleNamespace(type="cpu")
            on_inference_stage = None

            def decode(self, messages, budget, temperature, top_p, seed, stats):
                stats.update(prompt_tokens=2, completion_tokens=2, stop="stop")
                mode = messages[0]["content"]
                if mode == "prefill":
                    entered.set()
                    proceed.wait(4)
                    self.on_inference_stage()
                    raise AssertionError(
                        "A private prefill continued while a player waited"
                    )
                if mode == "hello":
                    assert self.on_inference_stage is None
                yield "first"
                if mode == "probe":
                    entered.set()
                    proceed.wait(4)
                yield " second"

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "config.json").write_text(
                json.dumps({"parameters": 1, "context": 20, "model_id": "fixture"})
            )
            with (
                ModelServer(
                    path,
                    0,
                    "cpu",
                    training_lock=path / "training.lock",
                    factory=lambda *args: Decoder(),
                ) as server,
                ThreadPoolExecutor(2) as pool,
            ):
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()

                def call(line, rank):
                    data = json.dumps(
                        dict(
                            model="fixture",
                            messages=[dict(role="user", content=line)],
                            metadata=dict(cardinal_priority=rank, yield_to_player=True),
                        )
                    ).encode()
                    req = Request(
                        f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                        data,
                        {"Content-Type": "application/json"},
                    )
                    try:
                        with urlopen(req, timeout=6) as response:
                            return response.status, json.load(response)
                    except HTTPError as exc:
                        with exc:
                            return exc.code, json.load(exc)

                try:
                    for stage, low, high in (
                        ("prefill", "background", "interactive"),
                        ("probe", "background", "interactive"),
                        ("prefill", "background", "initiative"),
                        ("probe", "initiative", "interactive"),
                    ):
                        with self.subTest(stage=stage, low=low, high=high):
                            entered.clear()
                            proceed.clear()
                            probe = pool.submit(call, stage, low)
                            self.assertTrue(entered.wait(4))
                            player = pool.submit(
                                call,
                                "hello" if high == "interactive" else "new visitor",
                                high,
                            )
                            end = time.monotonic() + 3
                            while (
                                not server.use_lock.higher_priority_waiting(low)
                                and time.monotonic() < end
                            ):
                                time.sleep(0.002)
                            self.assertTrue(
                                server.use_lock.higher_priority_waiting(low)
                            )
                            proceed.set()
                            self.assertEqual(
                                probe.result()[1]["error"]["code"], "player_waiting"
                            )
                            status, reply = player.result()
                            self.assertEqual(status, 200)
                            self.assertEqual(
                                reply["choices"][0]["message"]["content"],
                                "first second",
                            )
                            self.assertEqual(reply["timings"]["completion_tokens"], 2)
                finally:
                    proceed.set()
                    server.shutdown()
                    thread.join(2)
                    if server.idle_timer:
                        server.idle_timer.cancel()

    def test_player_admission_precedes_queued_background_work_and_keeps_fifo(self):
        import threading
        import time
        from balanced_serve import InferenceQueue

        queue = InferenceQueue()
        order = []
        workers = []

        def work(rank, index):
            with queue.request(rank):
                order.append(index)

        with queue.request("background"):
            for i, rank in enumerate(
                ("background", "interactive", "interactive", "maintenance")
            ):
                worker = threading.Thread(target=work, args=(rank, i), daemon=True)
                worker.start()
                workers.append(worker)
                deadline = time.monotonic() + 2
                while (
                    sum(queue.snapshot()["waiting"].values()) < i + 1
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.002)
                self.assertEqual(sum(queue.snapshot()["waiting"].values()), i + 1)
        for worker in workers:
            worker.join(3)
        self.assertEqual(order, [1, 2, 0, 3])
        with self.assertRaises(ValueError), queue.request("interactive"):
            raise ValueError("client disconnected")
        with queue.request("background"):
            self.assertEqual(queue.snapshot()["running"], "background")

    def test_short_lead_does_not_cut_off_explanation_in_a_burst(self):
        from cardinal_dialogue import free_speech

        controls = dict(
            seed=3,
            recent=[],
            allow_repeat=False,
            player_body=True,
            waiting_speakers=True,
        )

        def stream(*args, **kwargs):
            yield from ["I would.", " I like the forest.", " Another sentence."]

        self.assertEqual(
            "".join(free_speech(stream, [], 40, controls)),
            "I would. I like the forest.",
        )

    def test_inbox_order_and_native_ack_survive_reopen(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "inbox.db"
            db = ChatDelivery(path)
            for i in range(12):
                db.accept(
                    "world",
                    str(i),
                    "guest",
                    None,
                    "hello " + str(i),
                    {"turn_id": str(i)},
                )
            db.mark_physical("world", "1")
            db.finish("world", "0", dict(seq=5, text="Generated answer", turn="0"))
            other = ChatDelivery(path)
            waiting, ready = other.recover("world", 4)
            self.assertEqual([row[0] for row in waiting], list(map(str, range(1, 12))))
            self.assertEqual(waiting[0][-1], "physical")
            self.assertEqual([row["turn"] for row in ready], ["0"])
            other.acknowledge("world", 5)
            self.assertEqual(other.recover("world", 5)[1], [])
            self.assertTrue(other.contains("world", "0"))
            self.assertEqual(other.recover("new world", 0), ([], []))

    def test_anger_can_select_player_without_retrying_every_frame(self):
        bridge = object.__new__(MinecraftBridge)
        target = dict(handle="e:abc", kind="entity", name="player")
        bridge.attempted_targets = {}
        bridge.food_focus = {}
        bridge.shared_attention = {}
        bridge.movement_history = deque()
        bridge.encounter_anger = 0.0
        bridge.motor = {}

        def frame(t, anger, present=True):
            return dict(
                tick=t,
                opportunities=[target] if present else [],
                neuro={"emotions": {"anger": anger}},
            )

        self.assertEqual(
            choose_behavior({"emotions": {"anger": 0.98}}, "listen", [target])[0],
            target,
        )
        self.assertIsNone(
            choose_behavior({"emotions": {"joy": 0.75}}, "listen", [target])[0]
        )
        self.assertIsNone(
            choose_behavior(
                {"emotions": {"fear": 0.95, "anger": 0.2}}, "listen", [target]
            )[0]
        )
        bridge.track_encounter(frame(10, 0.7))
        bridge.attempted_targets[target["handle"]] = 10
        for t in range(20, 750, 10):
            f = frame(t, 0.7)
            bridge.track_encounter(f)
            self.assertEqual(bridge.autonomous_opportunities(f), [])
        f = frame(751, 0.98)
        bridge.track_encounter(f)
        self.assertEqual(bridge.autonomous_opportunities(f), [target])
        bridge.attempted_targets[target["handle"]] = 751
        bridge.track_encounter(frame(1000, 0.98, False))
        self.assertEqual(bridge.autonomous_opportunities(frame(1001, 0.98)), [target])
