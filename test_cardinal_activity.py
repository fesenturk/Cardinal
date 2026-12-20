"""Exercise a complete private plan on the native bridge with deterministic decoder outputs."""

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import uuid

import torch

import cardinal_minecraft
from cardinal_minecraft import MinecraftBridge
from cardinal_neural_imagination import NeuralImagination
from cardinal_world import Resident


ROOT = Path(__file__).resolve().parent
IDEA = "Design a constellation quilt for the staircase landing"
STEP = "imagine the activity"


class PrivateActivityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.state = self.folder / "resident.pt"
        Resident().save(self.state)
        self.session = str(uuid.uuid4())
        self.interrupt_at = ""
        self.idea = IDEA
        self.first_prompt = self.step_prompt = None
        self.step = STEP
        generate = patch.object(
            cardinal_minecraft, "cardinal_chat", side_effect=self.propose
        )
        stream = patch.object(
            cardinal_minecraft, "cardinal_stream", side_effect=self.select_step
        )
        native_generate, native_stream = generate.start(), stream.start()
        self.addCleanup(generate.stop)
        self.addCleanup(stream.stop)
        self.bridge = self.open_bridge(native_generate, native_stream)
        # Keep the native acceptance, queue, manual-mode and snapshot methods. Stop
        # after cue submission so the test itself never encodes or renders an image.
        with patch.object(NeuralImagination, "encode", return_value=None):
            brain = self.bridge.connectome
            self.image = NeuralImagination(
                brain.graph, brain.visual.population, brain.saved_visual_learning
            )
            brain.open_imagination = self.image
        self.bridge.frame = json.loads(
            (
                ROOT / "artifacts/cardinal-minecraft/recorded-avatar-26.3.json"
            ).read_text()
        )
        self.bridge.frame["neuro"] = self.bridge.connectome.readout()
        self.bridge.frame["neuro"]["activity_desires"] = [
            {"activity": "classifier-only-canary", "share": 0.99}
        ]
        self.bridge.session = self.session

    def open_bridge(self, generate, stream):
        bridge = MinecraftBridge(
            self.state,
            threading.Lock(),
            self.folder / "private.key",
            generate=generate,
            stream=stream,
        )
        self.addCleanup(bridge.worker.join, 3)
        self.addCleanup(bridge.close)
        return bridge

    def interrupt(self):
        with self.bridge.condition:
            self.bridge.interrupt += 1

    def propose(self, messages, budget, *, speculative=False, social=None):
        self.first_prompt = messages
        self.assertTrue(speculative)
        self.assertEqual(
            social["recent"],
            [row["activity"] for row in self.bridge.connectome.activity_proposals[-5:]],
        )
        self.assertNotIn("classifier-only-canary", json.dumps(messages))
        self.assertNotIn("imagine the activity", json.dumps(messages))
        for classifier_label in ("jogging", "fishing", "dancing"):
            self.assertNotIn(classifier_label, json.dumps(messages))
        if self.interrupt_at == "proposal":
            self.interrupt()
        return self.idea

    def select_step(self, messages, budget, options):
        self.step_prompt = messages
        self.assertEqual(
            json.loads(messages[-1]["content"])["intended_activity"], self.idea
        )
        self.assertNotIn(self.idea, options)
        self.assertIn(self.step, options)
        if self.interrupt_at == "first step":
            self.interrupt()
        return iter([self.step])

    def run_plan(self):
        self.bridge.seen_at = time.monotonic()
        return self.bridge.generate_reply(
            self.session, "Decide what to do next.", None, "plan", time.monotonic()
        )

    def test_native_plan_persists_the_exact_idea_and_sends_it_to_direct_imagery(self):
        self.assertEqual(self.run_plan(), STEP)
        plan = self.bridge.snapshot()["plan"]
        self.assertEqual(
            (plan["activity"], plan["choice"], plan["action"]), (IDEA, STEP, "observe")
        )
        self.assertNotIn("executed", plan)
        self.assertFalse(
            self.bridge.hand_command or self.bridge.table_command or self.bridge.out
        )
        record = self.bridge.connectome.readout()["activity_proposals"]
        self.assertEqual(
            record,
            [
                dict(
                    activity=IDEA,
                    first_step=STEP,
                    source="Cardinal-M",
                    tick=self.bridge.frame["tick"],
                )
            ],
        )
        self.assertEqual(self.image.pending[1], IDEA)
        self.assertEqual(self.image.snapshot()["subject"], IDEA)
        self.assertFalse(self.image.manual)
        self.bridge.checkpoint()
        self.assertEqual(
            Resident.load(self.state).connectome_state["activity_proposals"], record
        )
        restored = self.open_bridge(self.bridge.generate, self.bridge.stream)
        self.assertEqual(restored.connectome.readout()["activity_proposals"], record)

    def test_interruption_at_either_generation_stage_cannot_publish_the_proposal(self):
        for stage in ("proposal", "first step"):
            with self.subTest(stage=stage):
                self.interrupt_at = stage
                self.step_prompt = None
                self.assertEqual(self.run_plan(), "")
                self.assertEqual(self.step_prompt is None, stage == "proposal")
                self.assertEqual(self.bridge.plan, {})
                self.assertEqual(
                    self.bridge.connectome.readout()["activity_proposals"], []
                )
                self.assertEqual(
                    self.bridge.connectome.language_counts.get("intention", 0), 0
                )
                self.assertFalse(
                    self.bridge.hand_command
                    or self.bridge.table_command
                    or self.bridge.out
                )
                self.assertIsNone(self.image.pending)

    def test_only_successful_recall_is_persisted_and_habituates_after_restore(self):
        resident = Resident.load(self.state)
        memory = "A visitor rang a bell in the music room."
        resident.remember(memory, 0.9)
        resident.save(self.state)
        self.bridge.frame["place"] = "music room"
        self.bridge.frame["player_action"] = {"held": "bell"}
        self.bridge.frame["neuro"]["imagination"] = {
            "alternatives": [{"action": "observe"}],
            "horizon_seconds": 1.2,
        }
        self.interrupt_at = "first step"
        self.assertEqual(self.run_plan(), "")
        self.assertEqual(self.bridge.connectome.activity_proposals, [])
        self.interrupt_at = ""
        self.assertEqual(self.run_plan(), STEP)
        self.assertIn("Past episodes recalled here", self.first_prompt[0]["content"])
        self.assertIn(memory, self.first_prompt[0]["content"])
        row = self.bridge.connectome.activity_proposals[-1]
        self.assertEqual(len(row["recall_sources"]), 1)
        self.bridge.checkpoint()
        restored = self.open_bridge(self.bridge.generate, self.bridge.stream)
        self.assertEqual(
            restored.connectome.activity_proposals[-1]["recall_sources"],
            row["recall_sources"],
        )
        self.assertEqual(self.run_plan(), STEP)
        self.assertNotIn(memory, self.first_prompt[0]["content"])
        self.assertNotIn(
            "recall_sources", self.bridge.connectome.activity_proposals[-1]
        )

    def test_an_existing_manual_image_survives_a_private_plan(self):
        self.image.request(
            "A measured earlier suggestion", "visitor suggestion", self.session
        )
        original = self.image.pending
        self.assertEqual(self.run_plan(), STEP)
        self.assertEqual(self.image.pending, original)
        self.assertTrue(self.image.manual)
        self.assertEqual(self.bridge.plan["activity"], IDEA)

    def test_proposal_sees_the_decoded_image_and_the_held_item(self):
        from cardinal_activity import activity_messages

        frame = {
            "player_action": {"held": "book"},
            "neuro": {
                "open_imagination": {
                    "id": 28,
                    "status": "Ready",
                    "subject": "the visitor's requested scene",
                    "scene_attention": {
                        "episode": 28,
                        "paths": {
                            "image": {"description": "a pale crescent over a roof"}
                        },
                    },
                },
                "activity_desires": [{"activity": "reading", "share": 0.99}],
            },
        }
        text = activity_messages(frame, "River", [])[0]["content"]
        self.assertIn("a pale crescent over a roof", text)
        self.assertIn('"holding":"book"', text)
        self.assertNotIn("visitor's requested scene", text)
        self.assertNotIn("reading", text)
        frame.update(
            tick=100,
            sound={
                "kind": "block_open",
                "direction": "behind",
                "tick": 99,
                "strength": 0.7,
            },
        )
        self.assertIn(
            '"recent_sound":{"kind":"block_open","direction":"behind"}',
            activity_messages(frame, "River", [])[0]["content"],
        )
        frame["tick"] = 200
        self.assertNotIn(
            "recent_sound", activity_messages(frame, "River", [])[0]["content"]
        )
        frame["neuro"]["open_imagination"]["status"] = "Pending"
        self.assertNotIn("pale crescent", str(activity_messages(frame, "River", [])))

    def test_same_suggestion_can_generate_a_private_plan_before_and_after_optical_feedback(
        self,
    ):
        self.idea = "Sketch the creek from memory"
        self.image.request("Consider the creek", "controller suggestion", self.session)
        episode = self.image.serial
        self.image.attention.episode = episode
        self.image.attention.receipts = {"thought": {"recalled": "Consider the creek"}}
        self.assertEqual(self.run_plan(), STEP)
        self.assertEqual(self.bridge.last_planned_scene, (episode, ("thought",)))
        self.assertIn("Consider the creek", self.first_prompt[0]["content"])
        self.assertNotIn("decoded_mental_image", self.first_prompt[0]["content"])
        self.image.info["status"] = "Ready"
        self.image.attention.receipts["image"] = {
            "associations": ["cloud"],
            "description": "A pale cloud over the hill.",
        }
        self.assertEqual(self.run_plan(), STEP)
        self.assertEqual(
            self.bridge.last_planned_scene, (episode, ("thought", "image"))
        )
        self.assertIn("A pale cloud over the hill.", self.first_prompt[0]["content"])
        self.assertEqual(
            [p["scene_routes"] for p in self.bridge.connectome.activity_proposals],
            [["thought"], ["thought", "image"]],
        )

    def test_held_thought_survives_busy_chat_and_a_non_activity(self):
        from cardinal_activity import focus_with_plan

        self.image.request(
            "I keep imagining a little boat in the creek",
            "controller suggestion",
            self.session,
        )
        self.image.attention.episode = self.image.serial
        self.image.attention.receipts = {
            "thought": {"recalled": "I keep imagining a little boat in the creek"}
        }
        self.idea = "No."
        self.interrupt_at = "proposal"
        self.bridge.active_speech = {"kind": "chat"}

        def select(prompt, budget, options):
            self.assertIn("little boat", prompt[0]["content"])
            return iter([options[1]])

        self.bridge.stream.side_effect = select
        self.assertEqual(self.run_plan(), "")
        plans = self.bridge.connectome.activity_proposals
        self.assertEqual(len(plans), 1)
        self.assertEqual(
            plans[0]["decision_source"], "model choice from available activities"
        )
        self.assertNotEqual(plans[0]["activity"], self.idea)
        self.assertEqual(
            focus_with_plan(self.image.snapshot(), plans)["plan"], plans[0]["activity"]
        )
        self.assertFalse(self.bridge.hand_command or self.bridge.out)
        stale = {**plans[0], "scene_id": self.image.serial - 1}
        self.assertNotIn("plan", focus_with_plan(self.image.snapshot(), [stale]))

    def test_operator_focus_survives_restarting_its_own_world(self):
        self.image.prepare("first", 10, None, world_id="estate")
        first = self.image.request(
            "A woodcut of a bridge", "controller suggestion", "first"
        )["id"]
        self.image.prepare("restart", 1, None, world_id="estate")
        self.assertEqual(self.image.pinned["subject"], "A woodcut of a bridge")
        self.assertEqual(self.image.pinned["session"], "restart")
        self.assertNotEqual(self.image.snapshot()["id"], first)
        self.image.prepare("new game", 1, None, world_id="other world")
        self.assertIsNone(self.image.pinned)

    def test_ordinary_first_steps_keep_only_eight_chosen_ideas_without_executing_the_idea(
        self,
    ):
        ideas = []
        self.step = "observe"
        for pattern in (
            "Hare",
            "Fox",
            "Wren",
            "Bear",
            "Lynx",
            "Heron",
            "Koi",
            "Seal",
            "Stag",
        ):
            self.idea = f"Sketch a {pattern} pattern for a door panel"
            self.bridge.frame["tick"] += 1
            self.assertEqual(self.run_plan(), "observe")
            prompt = json.loads(self.first_prompt[0]["content"].splitlines()[1])
            self.assertNotIn("previous_ideas", prompt)
            self.assertTrue(
                all(earlier not in str(self.first_prompt) for earlier in ideas)
            )
            ideas.append(self.idea)
        self.assertEqual(
            [
                r["activity"]
                for r in self.bridge.connectome.readout()["activity_proposals"]
            ],
            ideas[-8:],
        )
        self.assertEqual(self.bridge.plan["action"], "observe")
        self.assertEqual(self.image.own_thought, (self.session, ideas[-1]))
        self.assertEqual(self.image.pending, (self.image.serial, ideas[-1]))
        self.assertFalse(self.image.manual)
        self.image.prepare(self.session, 20, None, world_id="house")
        saved = self.image.save()
        self.image.resume()
        self.image.restore(saved)
        self.image.prepare("new body", 1, None, world_id="house")
        self.assertEqual(self.image.own_thought, ("new body", ideas[-1]))
        self.image.prepare("different server", 1, None, world_id="garden")
        self.assertIsNone(self.image.own_thought)
        self.assertFalse(
            self.bridge.hand_command or self.bridge.table_command or self.bridge.out
        )

    def test_chasing_an_echo_cannot_give_a_strike_preference_to_the_motor_policy(self):
        self.idea = "Chasing the echo, I walk toward the splash."
        self.step = "explore"
        self.bridge.frame["opportunities"] = [
            {"handle": "e:visitor", "kind": "entity", "name": "player"}
        ]
        self.assertEqual(self.run_plan(), "explore")
        self.assertIsNone(self.bridge.plan["target"])
        self.assertFalse(self.bridge.hand_command)

    def test_first_step_binds_the_action_and_observed_referent_separately(self):
        from cardinal_minecraft import activity_steps

        opportunities = [
            dict(kind="entity", name="zombie", handle="e:mob"),
            dict(kind="entity", name="player", handle="e:visitor"),
            dict(kind="block", name="oak_planks", handle="b:wall"),
        ]
        frame = {
            "avatars": [{"name": "Jo", "id": "visitor"}],
            "player_action": {},
            "life": {"postures_available": True},
        }
        for idea, expected in (
            ("Chasing the echo, I walk toward the splash.", "explore"),
            ("Watch the player spar with the zombie.", "observe"),
            ("Follow Jo.", "approach"),
            ("Sit by the wall.", "sit down"),
            ("Imagine hitting the player.", "imagine the activity"),
            ("I will not strike Jo.", "observe"),
            ("Strike a skeleton beside the player.", "observe"),
            ("Break a window near the oak planks.", "observe"),
        ):
            with self.subTest(idea=idea):
                options, contacts = activity_steps(
                    idea, frame, opportunities, None, True
                )
                self.assertIn(expected, options)
                self.assertFalse(contacts)
                if idea.startswith("Imagine"):
                    self.assertEqual(options, ["imagine the activity"])
        for idea, handle in (
            ("I want to punch the zombie near the player.", "e:mob"),
            ("Strike Jo.", "e:visitor"),
            ("Attack the player.", "e:visitor"),
            ("Break the oak planks.", "b:wall"),
        ):
            with self.subTest(idea=idea):
                _, contacts = activity_steps(idea, frame, opportunities, None, True)
                self.assertEqual(list(contacts.values()), [handle])
        _, generic = activity_steps(
            "Attack a nearby entity.", frame, opportunities, None, True
        )
        self.assertEqual(set(generic.values()), {"e:mob", "e:visitor"})

    def test_all_observed_registered_entity_types_can_be_named_by_an_aggressive_goal(
        self,
    ):
        from cardinal_minecraft import activity_steps

        registry = ROOT / "artifacts/embodied-action-policy/minecraft-entities.json"
        for name in json.loads(registry.read_text()):
            with self.subTest(entity=name):
                target = dict(kind="entity", name=name, handle="e:visible")
                _, contacts = activity_steps(
                    "Attack the " + name.replace("_", " "), {}, [target], None, False
                )
                self.assertEqual(list(contacts.values()), [target["handle"]])


if __name__ == "__main__":
    unittest.main()
