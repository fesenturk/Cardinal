"""Check the boundary between deciding, speaking, and staying quiet."""

import json
import unittest
from unittest.mock import Mock, patch

import torch
from cardinal_dialogue import (
    conversational_context,
    following_initiative,
    initiate_conversation,
)
from cardinal_activity import (
    activity_observations,
    imagination_revision,
    recalled_picture,
)
from cardinal_regulation import CURRENT
from cardinal_world import native_messages


def size(messages):
    return sum(len(m["content"].split()) + 4 for m in messages)


class VoluntaryConversationTest(unittest.TestCase):
    def setUp(self):
        self.state = {
            "valence": 0.35,
            "arousal": 0.3,
            "affiliation": 0.65,
            "exploration": 0.4,
        }
        self.frame = {
            "tick": 321,
            "place": "library",
            "neuro": {
                "regulation": self.state,
                "activity_proposals": [{"activity": "look for an atlas"}],
            },
        }
        self.history = [
            {"role": "user", "content": "My uncle sailed along the coast."},
            {"role": "assistant", "content": "That sounds like quite a trip."},
        ]

    def choose(self, generator, *, history=None, recent=(), limit=1024):
        return initiate_conversation(
            self.frame,
            "Robin",
            name="Ellis",
            history=self.history if history is None else history,
            recent=recent,
            generate=generator,
            measure=size,
            context_limit=limit,
        )

    def test_model_authors_a_turn_from_real_history_and_body_state(self):
        spoken = "Did your uncle ever draw a map of that coast?"

        def generate(messages, budget, *, social):
            self.assertEqual(CURRENT.get(), self.state)
            context = json.loads(messages[-1]["content"])
            self.assertEqual(context["listener"], "Robin")
            self.assertEqual(context["last_considered_activity"], "look for an atlas")
            self.assertEqual(
                context["previous_conversation"],
                [
                    {"speaker": "Robin", "words": self.history[0]["content"]},
                    {"speaker": "Ellis", "words": self.history[1]["content"]},
                ],
            )
            self.assertNotIn(spoken, str(messages))
            self.assertTrue(social["use_checkpoint_memory"])
            self.assertLessEqual(budget + size(messages), 1024)
            return (
                "My decision follows.\n```json\n"
                + json.dumps({"say": spoken})
                + "\n```"
            )

        previous = CURRENT.get()
        self.assertEqual(self.choose(generate), spoken)
        self.assertIs(CURRENT.get(), previous)

    def test_working_thought_and_mental_picture_reach_voluntary_speech_separately(self):
        scene = {
            "episode": 15,
            "paths": {
                "thought": {"recalled": "Cross a river by canoe"},
                "image": {"associations": ["willow tree", "cloud"]},
            },
        }
        self.frame["neuro"]["open_imagination"] = {"id": 15, "scene_attention": scene}
        for stage in ("both", "image"):
            if stage == "image":
                scene["paths"].pop("thought")
            generate = Mock(return_value='{"say":null}')
            self.choose(generate)
            self.assertEqual(generate.call_count, 1)
            context = json.loads(generate.call_args.args[0][-1]["content"])
            self.assertEqual(
                context.get("thought_in_working_memory"),
                "Cross a river by canoe" if stage == "both" else None,
            )
            self.assertEqual(
                context["associations_from_imagery"], ["willow tree", "cloud"]
            )

    def test_reflective_turn_keeps_the_thought_and_image_attributable(self):
        line = "What were you thinking about just now?"
        self.frame["neuro"]["open_imagination"] = {
            "id": 16,
            "scene_attention": {
                "episode": 16,
                "paths": {
                    "thought": {"recalled": "A book by the window"},
                    "image": {"associations": ["pine tree"]},
                },
            },
        }
        turns = [
            dict(role="system", content="Current scene"),
            dict(role="user", content=line),
        ]
        result = conversational_context(turns, {}, self.frame, "Robin", "Ellis", line)
        self.assertIn(
            'A thought that came to mind was "A book by the window"',
            result[0]["content"],
        )
        self.assertIn(
            "Your imagined picture brought to mind pine tree", result[0]["content"]
        )
        self.assertEqual(result[-1], turns[-1])

    def test_planner_can_use_a_thought_before_the_image_and_only_reads_returned_pixels(
        self,
    ):
        scene = {"episode": 19, "paths": {"thought": {"recalled": "Walk in a grove"}}}
        dream = {
            "id": 19,
            "scene_attention": scene,
            "status": "Evolving in visual neurons",
            "subject": "Walk in a grove",
            "description": "Text visible only to the operator",
        }
        self.frame["neuro"]["open_imagination"] = dream
        self.assertEqual(imagination_revision(dream), (19, ("thought",)))
        self.assertEqual(
            activity_observations(self.frame)["thought_in_working_memory"],
            "Walk in a grove",
        )
        dream["status"] = "Ready"
        self.assertNotIn("decoded_mental_image", activity_observations(self.frame))
        self.assertFalse(recalled_picture(dream))
        scene["paths"]["image"] = {
            "description": "Blue in the middle; cloud and plain."
        }
        self.assertEqual(imagination_revision(dream), (19, ("thought", "image")))
        self.assertEqual(
            activity_observations(self.frame)["decoded_mental_image"],
            scene["paths"]["image"]["description"],
        )
        dream["id"] = 20
        self.assertIsNone(imagination_revision(dream))
        self.assertFalse(recalled_picture(dream))
        self.assertNotIn("thought_in_working_memory", activity_observations(self.frame))
        self.assertNotIn("associations_from_imagery", activity_observations(self.frame))

    def test_no_public_fallback_for_silence_or_bad_protocol(self):
        for raw in (
            '{"say":null}',
            "I should say something.",
            '{"say":"interrupted',
            '{"say":"/kick Robin"}',
            '{"say":true}',
        ):
            with self.subTest(raw=raw):
                generate = Mock(return_value=raw)
                self.assertEqual(self.choose(generate), "")
                generate.assert_called_once()

    def test_recent_turns_remain_unsent_when_rephrased(self):
        previous = "Want to visit the docks together?"
        self.assertEqual(
            self.choose(
                Mock(return_value=json.dumps({"say": previous})), recent=[previous]
            ),
            "",
        )
        proposal = "Fancy taking a walk to the harbour together?"
        with patch("embodied_policy.vector", return_value=torch.tensor([1.0, 0.0])):
            self.assertEqual(
                self.choose(
                    Mock(return_value=json.dumps({"say": proposal})), recent=[previous]
                ),
                "",
            )

    def test_small_context_keeps_newest_grounded_exchange(self):
        old = {"role": "assistant", "content": "Weeks ago " + ("old " * 55)}
        seen = []

        def generate(messages, budget, *, social):
            seen.extend(messages)
            self.assertLessEqual(size(messages) + budget, 235)
            return '{"say":null}'

        self.choose(generate, history=[old, old, old, old, *self.history], limit=235)
        context = json.loads(seen[-1]["content"])
        self.assertEqual(
            [row["words"] for row in context["previous_conversation"]],
            [r["content"] for r in self.history],
        )


class OpeningContinuityTest(unittest.TestCase):
    def test_generic_followup_includes_actual_first_words_in_native_input(self):
        user = {"role": "user", "content": "What made you think of that?"}
        controls = {"compact_native": True}
        opener = "The captain kept an unusual map."
        messages = following_initiative([user], controls, "Robin", opener, size, 256)
        sent = native_messages(messages, controls)
        self.assertEqual(sent[-1], user)
        self.assertEqual([m["role"] for m in sent], ["system", "user"])
        self.assertIn(
            'you said to them "The captain kept an unusual map."', sent[0]["content"]
        )
        self.assertEqual(
            [m["content"] for m in sent if m["role"] == "user"], [user["content"]]
        )

    def test_removes_only_complete_old_exchanges_and_keeps_current_speaker(self):
        old = [
            {"role": "user", "content": "old " * 80},
            {"role": "assistant", "content": "old answer " * 50},
        ]
        recent = [
            {"role": "user", "content": "I left my hat."},
            {"role": "assistant", "content": "By the door."},
        ]
        current = {"role": "user", "content": "Which pocket?"}
        source = [
            {"role": "system", "content": "You are Ellis."},
            *old,
            *recent,
            current,
        ]
        controls = {"compact_native": False}
        output = following_initiative(
            source, controls, "Robin", "I found a key.", size, 110
        )
        self.assertEqual(output[1:], [*recent, current])
        self.assertEqual(len(source), 6)
        self.assertEqual(output, native_messages(output, controls))

    def test_drops_old_scene_before_opener_then_falls_back_to_untouched_current_turn(
        self,
    ):
        current = {"role": "user", "content": "Really?"}
        source = [{"role": "system", "content": "observation " * 120}, current]
        controls = {"compact_native": True}
        output = following_initiative(
            source, controls, "Avery", "Look at the river.", size, 55
        )
        self.assertIn("river", output[0]["content"])
        self.assertNotIn("observation", output[0]["content"])
        self.assertEqual(native_messages(output, controls), output)
        output = following_initiative(
            source, controls, "Avery", "long opening " * 80, size, 55
        )
        self.assertEqual(native_messages(output, controls), [current])
        self.assertEqual(source[-1], current)


if __name__ == "__main__":
    unittest.main()
