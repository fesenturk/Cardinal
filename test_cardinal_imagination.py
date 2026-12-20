import base64
import copy
import unittest
import torch

from cardinal_imagination import FoodImagination, food_thought_relevance
from cardinal_minecraft import MinecraftBridge


class AssociationTest(unittest.TestCase):
    def test_legacy_paper_connection_reads_the_identity_of_its_own_save(self):
        import tempfile
        import uuid
        from pathlib import Path
        import nbtlib
        from cardinal_minecraft import legacy_paper_world_id

        with tempfile.TemporaryDirectory() as folder:
            world = Path(folder)
            metadata = world / "dimensions/minecraft/overworld/data/paper/metadata.dat"
            metadata.parent.mkdir(parents=True)
            for session in ("first connection", "replacement world"):
                identity = uuid.uuid4()
                words = [
                    int.from_bytes(identity.bytes[i : i + 4], "big", signed=True)
                    for i in range(0, 16, 4)
                ]
                nbtlib.File(
                    {"data": nbtlib.Compound({"uuid": nbtlib.IntArray(words)})}
                ).save(metadata, gzipped=True)
                self.assertEqual(legacy_paper_world_id(world, session), str(identity))
            self.assertIsNone(
                legacy_paper_world_id(world / "missing", "other connection")
            )

    def test_background_location_repeated_onset_and_genuinely_new_sound(self):
        from cardinal_imagination import associate

        splash = "You heard a splash ahead in Builtmore Mansion."
        memories = [
            dict(tick=6, text=splash, salience=0.85),
            dict(tick=6, text="A visitor asked whether you had a mind.", salience=0.75),
        ]
        frame = dict(
            place="billiards in Builtmore Mansion",
            tick=1200,
            session="first",
            underfoot="oak_planks",
            player_action={"held": "book"},
        )
        legacy = [dict(activity="Chase an echo")]
        self.assertIsNone(associate(frame, memories, legacy))
        sound = dict(kind="splash", tick=1199, strength=0.8)
        audible = dict(frame, sound=sound)
        selected = associate(audible, memories, legacy)
        self.assertEqual(selected["recalled_fragments"], [splash])
        recent = legacy + [dict(activity="Listen", recall_sources=selected["sources"])]
        self.assertIsNone(associate(audible, memories, recent))
        self.assertIsNone(associate(dict(audible, tick=1400), memories, recent))
        for changed in (
            dict(audible, tick=1260, sound=dict(sound, tick=1259)),
            dict(audible, session="new game session"),
        ):
            renewed = associate(changed, memories, recent)
            self.assertEqual(renewed["recalled_fragments"], [splash])
            self.assertNotEqual(renewed["sources"], selected["sources"])
        repeated = associate(audible, memories + [dict(memories[0])], recent)
        self.assertEqual(repeated["sources"][0]["memory_index"], 2)
        self.assertEqual(
            associate(audible, memories, recent + legacy * 8)["sources"],
            selected["sources"],
        )


class FoodProjectionTest(unittest.TestCase):
    def setUp(self):
        self.catalog = {
            name: {"nutrition": 4, "colours": ["green"]} for name in ("seed", "leaf")
        }
        self.catalog["tonic"] = {"nutrition": None}
        self.frame = {
            "food": 8,
            "tick": 90,
            "player_action": {"consumables": ["leaf", "tonic", "seed"]},
        }
        self.model = FoodImagination(self.catalog)

    def meal(self, name, request, gain):
        return dict(
            name=name,
            detail=name,
            session="one",
            request=request,
            state="done",
            verb="eatheld",
            count_before=2,
            count_after=1,
            stat_delta=1,
            food_before=8,
            food_after=8 + gain,
        )

    def test_experience_changes_the_choice_in_the_same_inventory(self):
        first = self.model.forecast(self.frame)
        self.assertEqual(
            first["alternatives"][0]["value"], first["alternatives"][1]["value"]
        )
        receipt = self.meal("seed", 100, 7)
        self.assertTrue(self.model.observe(receipt, "kitchen", 0.2))
        self.assertFalse(self.model.observe(receipt, "kitchen", 0.2))
        self.assertEqual(self.model.forecast(self.frame)["goal"]["item"], "seed")
        other = FoodImagination(self.catalog)
        other.observe(self.meal("leaf", 101, 7), "garden", 0.2)
        self.assertEqual(other.forecast(self.frame)["goal"]["item"], "leaf")
        restored = FoodImagination(self.catalog)
        restored.restore(self.model.save())
        self.assertEqual(restored.forecast(self.frame), self.model.forecast(self.frame))
        self.assertFalse(restored.observe(receipt))

    def test_thought_is_separate_from_sight_satiety_and_meal_evidence(self):
        self.assertFalse(
            self.model.observe(dict(self.meal("leaf", 1, 2), state="busy"))
        )
        self.model.observe(self.meal("leaf", 2, 3), "the library")
        before = copy.deepcopy(self.model.save())
        unseen = self.model.forecast({"food": 5})
        self.assertEqual(unseen["goal"]["source"], "memory")
        self.assertNotIn("position", unseen["goal"])
        self.assertEqual(unseen["goal"]["remembered_place"], "the library")
        visible = {"kind": "leaf", "position": [3, 4, 5], "distance": 2.0}
        self.assertEqual(
            self.model.forecast({"objects": [visible], "food": 5})["goal"]["source"],
            "visible",
        )
        self.assertIsNone(self.model.forecast(dict(self.frame, food=20))["goal"])
        self.assertNotIn(
            "tonic",
            [row["item"] for row in self.model.forecast(self.frame)["alternatives"]],
        )
        self.assertEqual(self.model.save(), before)

    def test_a_plan_cannot_eat_a_memory_or_a_missing_target(self):
        bridge = MinecraftBridge.__new__(MinecraftBridge)
        bridge.food_focus = {}
        bridge.hand_command = {}
        bridge.table_command = {}
        bridge.stay_until = -1
        scene = dict(
            self.frame,
            objects=[{"kind": "leaf", "position": [2, 4, 1], "distance": 2.0}],
            player_action={},
        )
        goal = self.model.forecast(scene)["goal"]
        choice = bridge.food_plan_option(scene, goal)
        self.assertIsNotNone(choice)
        self.assertEqual(
            bridge.enact_food_plan(dict(scene, objects=[]), goal, choice), "observe"
        )
        self.assertFalse(bridge.table_command)
        bridge.food_focus = {"Visitor": {"position": goal["position"], "until": 100}}
        self.assertIsNone(bridge.food_plan_option(scene, goal))
        bridge.food_focus.clear()
        bridge.enact_food_plan(scene, goal, choice)
        self.assertEqual(bridge.table_command["position"], goal["position"])
        bridge.table_command = {}
        self.model.observe(self.meal("seed", 1, 6))
        memory = self.model.forecast({"food": 4})["goal"]
        self.assertEqual(
            bridge.enact_food_plan(
                {"food": 4, "tick": 100}, memory, "look around for seed"
            ),
            "explore",
        )
        self.assertFalse(bridge.hand_command or bridge.table_command)

    def test_dialogue_attention_distinguishes_desire_from_a_request_to_act(self):
        for line in (
            "Which snack would you most enjoy having right now?",
            "If you pictured a snack for yourself, which one comes to mind?",
        ):
            self.assertTrue(food_thought_relevance(line), line)
        for line in (
            "Did you actually take a bite?",
            "Do you think I'm a good person?",
            "Come here",
        ):
            self.assertFalse(food_thought_relevance(line), line)


class NeuralPictureTest(unittest.TestCase):
    def test_free_text_keeps_unicode_passages_and_flags_repeating_captions(self):
        from cardinal_open_imagination import visual_passages
        from cardinal_visual_semantics import caption_is_complete, complete_caption

        description = ("İzmir at dusk, a paper lantern above the water.\n" * 50).strip()
        parts = list(visual_passages(description, 128))
        self.assertEqual("".join(parts), description)
        self.assertTrue(all(len(part.encode("utf8")) <= 128 for part in parts))
        self.assertFalse(
            caption_is_complete(
                "A path bends away, a path bends away, a path bends away, a path bends away."
            )
        )
        self.assertTrue(
            caption_is_complete(
                complete_caption(
                    "The view:\n\nA lantern hangs above the water. Across the"
                )
            )
        )

    def test_open_scene_is_read_from_measured_rates_and_disjoint_activity_fields(self):
        from cardinal_connectome import Connectome
        from cardinal_open_vision import VisualTransmission

        brain = Connectome()
        circuit = VisualTransmission(brain.graph, brain.visual.population)
        brain.open_imagination = circuit
        stimulated = set(circuit.indices.tolist())
        remaining = {
            int(cell)
            for cells, _, _ in circuit.spatial.groups
            for cell in cells.tolist()
        }
        self.assertFalse(stimulated & remaining)
        self.assertEqual(len(stimulated | remaining), brain.graph.size)
        embedding = torch.randn(77, 1024, generator=torch.Generator().manual_seed(57))
        circuit.start(embedding)
        for _ in range(40):
            brain.advance(torch.zeros_like(brain.rates), 0.13)
        measured, seed, agreement, field = circuit.result
        self.assertGreater(agreement, 0.97)
        self.assertIsInstance(seed, int)
        self.assertFalse(torch.equal(measured, embedding))
        self.assertEqual(tuple(field.shape), (4, 16, 16))
        self.assertTrue(torch.isfinite(field).all())
        self.assertGreater(float(field.std()), 0.0)

    def test_replacing_a_visual_request_withholds_old_pixels_and_measurements(self):
        from cardinal_connectome import Connectome
        from cardinal_open_imagination import OpenImagination

        brain = Connectome()
        world = OpenImagination(brain.graph, brain.visual, lambda *_: "")
        try:
            with world.condition:
                old = world.request("blue canoe", "controller", "session", {})["id"]
                world.png = b"old"
                world.last_signal = (torch.ones(1), 123, torch.ones(1))
                new = world.request("ultimate", "controller", "session", {})["id"]
                self.assertGreater(new, old)
                self.assertIsNone(world.capture(old))
                self.assertIsNone(world.capture(new))
                self.assertIsNone(world.captured_signal(old))
                world.daydream("session", {}, {})
                self.assertEqual(world.snapshot()["id"], new)
                world.resume()
                stale = {
                    "concept": "reading",
                    "origin": "predicted activity preference",
                    "frames": 15,
                }
                world.frame("session", 10, stale, {}, {"food": 8})
                self.assertIsNone(world.pending)
                world.frame("session", 20, {}, {}, {"food": 8})
                self.assertEqual(
                    world.snapshot()["origin"],
                    "resident-composed during an idle interval",
                )
                self.assertNotIn("reading", repr(world.pending))
        finally:
            world.close()

    def test_suggestions_do_not_teach_a_private_preference(self):
        from cardinal_connectome import Connectome
        from cardinal_desire import preferences
        from cardinal_visual_imagination import concept

        brain = Connectome()
        vision = brain.visual
        if not vision.data or "planner_subjects" not in vision.data:
            self.skipTest("Requires the caption-trained imagery weights")
        frame = dict(day=True, food=20, sheltered=True, tick=100)
        vision.prepare(
            "trial",
            frame,
            None,
            brain.rates,
            brain.spiking.trace,
            brain.regulation,
            brain.emotions,
        )
        for _ in range(3):
            vision.suggest(concept("two grown adults kissing"), "trial", 100)
        self.assertEqual(vision.private_choices, {})
        self.assertEqual(vision.private_memory, [])
        for tick in range(100, 108):
            vision.intention("imagine adult attraction", "trial", tick)
            vision.intention("imagine adult attraction", "trial", tick)
        self.assertEqual(len(vision.private_memory), 8)
        self.assertEqual(vision.private_choices["adult attraction"]["count"], 8)
        before = preferences(frame, brain.regulation, brain.emotions, {})
        after = preferences(
            frame,
            brain.regulation,
            brain.emotions,
            vision.history,
            vision.private_memory,
        )
        self.assertFalse(any(x["activity"] == "adult attraction" for x in before))
        self.assertEqual(after[0]["activity"], "adult attraction")
        fresh = Connectome()
        fresh.restore(brain.save_dynamic())
        self.assertEqual(fresh.visual.private_choices, vision.private_choices)
        self.assertEqual(fresh.visual.private_memory, vision.private_memory)

    def test_idle_legacy_imagery_keeps_classified_estimates_out_of_neural_cues(self):
        from cardinal_connectome import Connectome
        from cardinal_visual_imagination import concept

        brain = Connectome()
        visual = brain.visual
        if not visual.data:
            self.skipTest("Requires the local neural imagery weights")
        frame = dict(day=True, food=20, sheltered=True, tick=50)
        visual.prepare(
            "room",
            frame,
            None,
            brain.rates,
            brain.spiking.trace,
            brain.regulation,
            brain.emotions,
        )
        self.assertTrue(visual.desires)
        self.assertEqual(visual.desires, visual.activity_estimates[:3])
        self.assertIsNone(visual.focus)
        self.assertIsNone(visual.code)
        self.assertFalse(visual.private_memory)
        visual.intention("imagine fishing", "room", 51)
        self.assertEqual(
            visual.choose("room", {**frame, "tick": 51}, None),
            (concept("fishing"), "resident's chosen activity"),
        )
        self.assertEqual(visual.private_memory[-1]["subject"], "fishing")
        visual.suggest(concept("reading"), "room", 52)
        self.assertEqual(
            visual.choose("room", {**frame, "tick": 52}, None),
            (concept("reading"), "visitor suggestion"),
        )
        self.assertEqual(len(visual.private_memory), 1)

    def test_private_imagery_is_distinct_from_sight_outfits_and_negation(self):
        from cardinal_visual_imagination import (
            weights,
            requested_picture,
            asks_about_imagery,
        )

        data = weights()
        if not data or "caption_vectors" not in data:
            self.skipTest("Requires the caption-trained imagery weights")
        cases = {
            "Could you picture two lovers kissing at dusk?": "adult attraction",
            "Imagine two friends chatting after work.": "companionship",
            "Don't picture a couple kissing.": None,
            "I'm wearing a low-backed dress.": None,
            "I'm imagining two adults kissing.": None,
        }
        for line, label in cases.items():
            idx = requested_picture(line)
            self.assertEqual(
                data["names"][idx] if idx is not None else None, label, line
            )
        self.assertTrue(asks_about_imagery("What are you picturing right now?"))
        self.assertFalse(asks_about_imagery("What do you see here?"))

    def test_speech_uses_the_image_at_the_time_of_the_question(self):
        from cardinal_dialogue import speech_context
        from cardinal_world import Resident

        heard = dict(
            decoded_subject="fishing",
            description="fishing",
            origin="visitor suggestion",
            tick=20,
        )
        now = dict(
            decoded_subject="reading",
            description="reading",
            origin="resident's chosen activity",
            tick=120,
        )
        frame = {"body_type": "player", "neuro": {"visual_imagination": now}}

        def state(line, at_contact=None):
            _, control = speech_context(
                Resident(),
                frame,
                line,
                "Guest",
                lambda messages: 0,
                picture_at_contact=at_contact,
            )
            return control.get("attended_picture")

        self.assertEqual(
            state("What are you picturing right now?", heard)["subject"], "fishing"
        )
        self.assertEqual(
            state("What are you picturing right now?")["subject"], "reading"
        )
        stale = {**now, "origin": "predicted activity preference"}
        self.assertIsNone(state("What are you picturing right now?", stale))
        self.assertIsNone(state("What can you see in the room?", heard))

    @unittest.skipUnless(
        __import__("cardinal_visual_imagination").WEIGHTS.is_file(),
        "Requires the trained neural image decoder",
    )
    def test_eye_input_changes_neural_image_for_the_same_private_thought(self):
        from cardinal_connectome import Connectome
        from cardinal_visual_imagination import concept, decode_activity

        torch.set_num_threads(1)

        def trial(colour):
            brain = Connectome()
            visual = brain.visual
            scan = {
                "width": 24,
                "height": 16,
                "tick": 1,
                "rgb": base64.b64encode(bytes(colour) * (24 * 16)).decode(),
            }
            visual.receive_scan("room", 1, scan)
            visual.suggest(concept("sky"), "room", 1)
            for i in range(1, 10):
                f = {"tick": i * 4, "day": True, "sheltered": False, "food": 20}
                visual.prepare(
                    "room",
                    f,
                    None,
                    brain.rates,
                    brain.spiking.trace,
                    brain.regulation,
                    brain.emotions,
                )
                brain.step(0.2, sensory=(0.3, 0.1, 0.0))
                visual.observe(brain.rates, brain.spiking.trace, f["tick"])
            measured = (
                visual.population.response(brain.rates, brain.spiking.trace)
                if visual.data.get("paired_reference")
                else visual.population.measure(brain.rates, brain.spiking.trace)
                - visual.baseline
            )
            return (
                visual,
                measured,
                torch.tensor(list(visual.pixels), dtype=torch.float32),
            )

        red, ra, pa = trial((190, 45, 40))
        blue, rb, pb = trial((48, 100, 199))
        self.assertEqual(red.report["concept"], blue.report["concept"])
        self.assertGreater((ra - rb).abs().max().item(), 0.001)
        self.assertGreater((pa - pb).abs().mean().item(), 0.2)
        recovered = (decode_activity(ra, red.data["readout"]) * 255).round().flatten()
        torch.testing.assert_close(pa, recovered)
        self.assertTrue(red.recall_scan("room", 40, "test recall"))
        held = red.recalled[0].clone()
        red.receive_scan(
            "room",
            41,
            {
                "width": 24,
                "height": 16,
                "tick": 41,
                "rgb": base64.b64encode(bytes([30]) * 1152).decode(),
            },
        )
        torch.testing.assert_close(red.recalled[0], held)
        self.assertFalse(torch.equal(red.scan_code, held))
        self.assertFalse(red.recall_scan("another room", 42, "test recall"))

    def test_corrupt_sensor_frame_never_becomes_a_seen_image(self):
        from cardinal_connectome import Connectome

        brain = Connectome()
        vision = brain.visual
        if not vision.data:
            self.skipTest("Requires the local visual decoder")
        with self.assertRaises(ValueError):
            vision.receive_scan(
                "test", 12, {"tick": 13, "width": 24, "height": 16, "rgb": ""}
            )
        with self.assertRaises(ValueError):
            vision.receive_scan(
                "test", 12, {"tick": 12, "width": 24, "height": 16, "rgb": "AA=="}
            )
        self.assertIsNone(vision.scan)
