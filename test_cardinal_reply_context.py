import unittest
from unittest.mock import patch

from cardinal_dialogue import generated_speech, spoken_pieces
from cardinal_shared_speech import roleplay_convention, shared_reply


class ReplyContextTests(unittest.TestCase):
    def reply(self, question, channel, *, nearby=(), **data):
        frame = {"tick": 80, "roleplay_profile": "lotc", "chat_mode": "social", **data}
        return shared_reply(
            "Mira",
            "Birch",
            question,
            frame,
            {"channel": channel},
            [],
            None,
            None,
            lambda turns: sum(len(turn["content"]) for turn in turns) // 4,
            512,
            nearby=nearby,
        )

    def test_final_user_turn_is_only_the_current_speaker(self):
        question = "Which gate did you enter"
        overheard = ["Jay: I saw blueberries by the mill."]
        turns, controls = self.reply(question, "public", nearby=overheard)
        self.assertEqual(turns[-1], {"role": "user", "content": question})
        self.assertIn(overheard[0], turns[0]["content"])
        self.assertFalse(controls["roleplay_emotes"])
        for channel in ("whisper", "looc", "ooc"):
            with self.subTest(channel=channel):
                turns, _ = self.reply(question, channel, nearby=overheard)
                self.assertNotIn(overheard[0], str(turns))
                self.assertNotIn("account .", str(turns))
                self.assertEqual(turns[-1]["content"], question)
                frame = {"roleplay_profile": "lotc", "chat_mode": "social"}
                self.assertEqual(
                    roleplay_convention(frame, "Mira", channel=channel), ""
                )

    def test_uncommitted_plan_stays_out_of_shared_speech(self):
        state = {
            "activity_proposals": [
                {"activity": "Read the sealed letter", "stage": "proposal"}
            ]
        }
        with patch("cardinal_conversation_memory.turn_focus", return_value="intention"):
            turns, _ = self.reply("Where do you want to go?", "public", neuro=state)
        self.assertNotIn("sealed letter", str(turns))
        self.assertEqual(turns[-1]["content"], "Where do you want to go?")

    def test_factual_questions_select_current_evidence_for_each_part(self):
        trip = {"destination": "Market Row", "realm": "Greenfield", "remaining": 4}
        with patch(
            "cardinal_conversation_memory.turn_focus", return_value="suggestion"
        ):
            turns, settings = self.reply(
                "Where are you going? What's the weather like there?",
                "public",
                journey=trip,
                precipitation="rain",
                roleplay_persona={"name": "Mira", "race": "Highlander"},
            )
        self.assertTrue(settings["grounded_shared_reply"])
        self.assertIn("Market Row", turns[0]["content"])
        self.assertIn("raining", turns[0]["content"])
        self.assertNotIn("Highlander", turns[0]["content"])
        self.assertEqual(
            turns[-1]["content"], "Where are you going? What's the weather like there?"
        )

    def test_stage_directions_cannot_consume_the_answer_to_a_question(self):
        turns, settings = self.reply("Why are you by the gate?", "public")
        # Split the two marks from the words as a streaming tokenizer can.
        draft = [
            "*Glan",
            "ces across the road toward the tower.",
            "*",
            " ",
            "I'm waiting for the wagon.",
        ]
        answer = "".join(
            generated_speech(lambda *a, **kw: iter(draft), turns, 50, settings)
        )
        self.assertEqual(answer, "I'm waiting for the wagon.")
        self.assertEqual(
            "".join(spoken_pieces(iter(["*Yes*, ", "today."]))), "Yes, today."
        )
        _, settings = self.reply("*waves across the road*", "public")
        self.assertTrue(settings["roleplay_emotes"])


if __name__ == "__main__":
    unittest.main()
