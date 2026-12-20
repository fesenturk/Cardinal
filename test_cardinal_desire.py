import unittest

import torch

from cardinal_connectome import Connectome
from cardinal_desire import interpersonal_subject, social_motivation
from cardinal_dialogue import conversational_context
from cardinal_visual_imagination import concept


class InterpersonalMotivationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_voluntary_history_survives_restart_and_suggestions_do_not_enter_it(self):
        brain = Connectome()
        vision = brain.visual
        empty = {"adult_attraction": 0, "total": 0}
        self.assertEqual(brain.readout()["voluntary_imagery"], empty)
        vision.suggest(concept("two grown adults kissing"), "visit", 60)
        self.assertEqual(brain.readout()["voluntary_imagery"], empty)
        vision.intention("imagine adult attraction", "visit", 100)
        vision.intention("imagine adult attraction", "visit", 100)
        vision.intention("imagine reading", "visit", 101)
        expected = {"adult_attraction": 1, "total": 2}
        self.assertEqual(brain.readout()["voluntary_imagery"], expected)
        other = Connectome()
        other.restore(brain.save_dynamic())
        self.assertEqual(other.readout()["voluntary_imagery"], expected)
        self.assertEqual(
            set(social_motivation(other.readout(), {"rapport": 0.6})),
            {"social_openness", "physical_attraction"},
        )

    def test_physical_interest_tracks_voluntary_history_rapport_and_distress_separately(
        self,
    ):
        tissue = dict(
            emotions=dict(warmth=0.77, fear=0.08, disgust=0.02),
            regulation=dict(arousal=0.78, affiliation=0.71, nociception=0.02),
            voluntary_imagery=dict(adult_attraction=0, total=0),
        )
        close = {"rapport": 0.75}
        platonic = social_motivation(tissue, close)
        self.assertGreater(platonic["social_openness"], 0.75)
        self.assertLess(platonic["physical_attraction"], 0.35)
        tissue["voluntary_imagery"] = dict(adult_attraction=9, total=9)
        comfortable = social_motivation(tissue, close)["physical_attraction"]
        self.assertGreater(comfortable, platonic["physical_attraction"] + 0.3)
        self.assertLess(
            social_motivation(tissue, {"rapport": -0.69})["physical_attraction"],
            comfortable - 0.35,
        )
        tissue["emotions"].update(fear=0.90, disgust=0.26)
        tissue["regulation"]["nociception"] = 0.69
        self.assertLess(
            social_motivation(tissue, close)["physical_attraction"], comfortable - 0.35
        )
        self.assertIsNone(social_motivation({}, close))

    def test_only_relevant_feelings_reach_the_conversation(self):
        brain = Connectome()
        frame = {"neuro": brain.readout(), "place": "the garden"}
        for question, subject in (
            ("Do you consider me a friend of yours?", "social"),
            ("Would you call what you feel for me romantic interest?", "attraction"),
            ("Does my sister have feelings for him?", None),
            ("What did I nickname my rowboat earlier?", None),
            ("Do you consent?", None),
        ):
            with self.subTest(question=question):
                self.assertEqual(interpersonal_subject(question), subject)
                controls = {"compact_native": True}
                msgs = [
                    {"role": "system", "content": "A visitor is here."},
                    {"role": "user", "content": question},
                ]
                actual = conversational_context(
                    msgs,
                    controls,
                    frame,
                    "Alex",
                    "Cardinal",
                    question,
                    {"rapport": 0.65},
                )
                self.assertEqual(actual[-1], msgs[-1])
                self.assertEqual(
                    "social_openness" in actual[0]["content"], bool(subject)
                )
                self.assertEqual(
                    "physical_attraction" in actual[0]["content"],
                    subject == "attraction",
                )
                self.assertEqual("adult_social_motivation" in controls, bool(subject))
                self.assertNotIn("consent", controls)


if __name__ == "__main__":
    unittest.main()
