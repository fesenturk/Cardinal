from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cardinal_dialogue import (
    complete_opening,
    describe_fixation,
    repeats_subject,
    stale_opening,
)
from cardinal_fieldwork import Fieldwork
from cardinal_initiative import ConversationOpportunities


class ResidentLearning(unittest.TestCase):
    def setUp(self):
        where = TemporaryDirectory()
        self.addCleanup(where.cleanup)
        self.root = Path(where.name)
        self.work = Fieldwork(self.root / "learner.db")
        self.work.enter("private")

    def test_occlusion_relocation_and_world_separation(self):
        w = self.work

        def see(t, rows):
            w.observe(
                {"tick": t, "position": [0, 0, 0]},
                [{"position": pos, "kind": kind} for pos, kind in rows],
                [],
            )

        see(10, [((1, 1, 1), "lantern")])
        w.start_search("lantern", 11)
        see(12, [((2, 1, 1), "stone")])
        self.assertEqual(w.search["state"], "checking")
        see(15, [((1, 1, 1), "air"), ((2, 1, 2), "lantern")])
        self.assertEqual(w.search["site"], (2, 1, 2))
        w.enter("other")
        self.assertFalse(w.places)
        w.enter("private")
        self.assertEqual(w.places[(2, 1, 2)][0], "lantern")
        self.assertNotIn((1, 1, 1), w.places)

    def test_share_recipe_without_migrating_identity_or_settings(self):
        w = self.work
        student = Fieldwork(self.root / "student.db")
        student.enter("another")
        w.sociability(0.4)
        w.save_lesson(
            dict(
                version=1,
                name="tea tray",
                anchor="oak_stairs",
                steps=[dict(item="red_carpet", offset=[1, 0, 0])],
            )
        )
        student.save_lesson(w.get_lesson("tea tray"))
        self.assertEqual(student.lessons(), ["tea tray"])
        self.assertEqual(student.sociability(), 0.85)
        self.assertEqual(Fieldwork(w.path).sociability(), 0.4)
        self.assertEqual(
            student.spoken_instruction("Could you try tea tray for three guests?"),
            "!practice three tea tray",
        )
        self.assertIsNone(student.spoken_instruction("I have a tea tray in my room"))

    def test_foreign_or_preexisting_block_cannot_confirm_own_placement(self):
        w = self.work
        w.practice = dict(
            name="test",
            state="working",
            queue=[dict(position=(0, 1, 2), item="torch")],
            confirmed=0,
            since=0,
            total=1,
        )
        w.visible = {(0, 1, 2): ("torch", 0)}
        w.reconcile_practice({"tick": 2})
        self.assertEqual(w.practice["confirmed"], 0)
        self.assertEqual(w.practice["state"], "stopped")

    def test_later_social_subjects_and_fair_listener_choice(self):
        scheduler = ConversationOpportunities(0.85)
        people = [
            {"id": s, "name": s, "detail": "clear", "distance": d}
            for s, d in (("Aster", 3), ("Rowan", 5))
        ]
        near = scheduler.observe(people, 0)
        first = scheduler.choose(near, 4, ("day",))
        scheduler.people[first["id"]].last_considered = 4
        scheduler.offered(first["id"], 4, ("day",))
        self.assertEqual(scheduler.choose(near, 60, ("day",))["id"], "Rowan")
        scheduler.people["Rowan"].last_considered = 60
        scheduler.offered("Rowan", 60, ("day",))
        self.assertIsNone(scheduler.choose(near, 180, ("day",)))
        self.assertEqual(scheduler.choose(near, 180, ("night",))["id"], "Aster")
        self.assertTrue(
            repeats_subject(
                "The weight of my book pulls my sleeves against the stone.",
                ["My sleeves pull against the stone from the weight of this book."],
            )
        )
        self.assertFalse(
            repeats_subject("Did you build the balcony?", ["My book feels heavy."])
        )
        self.assertEqual(
            complete_opening("Did you build this? I was wondering,"),
            "Did you build this?",
        )
        self.assertEqual(complete_opening("I was wondering,"), "")

    def test_glancing_away_preserves_a_recognized_listener(self):
        scheduler = ConversationOpportunities(0.85)
        peer = {"id": "p", "name": "Aster", "detail": "clear", "distance": 3}
        scheduler.observe([peer], 0)
        scheduler.observe([], 3)
        self.assertEqual(
            scheduler.choose(scheduler.within_reach([], ["p"], 3), 3), peer
        )
        self.assertFalse(scheduler.within_reach([], ["p"], 12))
        self.assertFalse(scheduler.within_reach([], ["unknown"], 3))
        frame = {"pose": {"head_yaw": 10}, "audible_ids": ["unknown"], "avatars": []}
        self.assertIsNotNone(scheduler.scan_bearing(frame, 4))
        self.assertGreater(
            scheduler.scan_bearing(frame, 6), scheduler.scan_bearing(frame, 4)
        )
        self.assertIsNone(scheduler.scan_bearing(frame, 12))

    def test_an_unseen_listener_does_not_trigger_repeated_circles_from_the_same_viewpoint(
        self,
    ):
        scheduler = ConversationOpportunities(0.85)
        frame = {
            "pose": {"head_yaw": 120},
            "position": [4, 62, -2],
            "audible_ids": ["peer"],
            "avatars": [],
        }
        bearings = [scheduler.scan_bearing(frame, t) for t in [0, 1, 2, 3]]
        self.assertEqual(bearings, [55, 55, 185, 185])
        self.assertIsNone(scheduler.scan_bearing(frame, 5))
        self.assertIsNone(scheduler.scan_bearing(frame, 90))
        self.assertIsNotNone(
            scheduler.scan_bearing({**frame, "position": [9, 62, -2]}, 91)
        )
        self.assertIsNone(scheduler.scan_bearing(frame, 96))
        self.assertIsNotNone(
            scheduler.scan_bearing({**frame, "audible_ids": ["another"]}, 160)
        )

    def test_new_audience_waits_for_quiet_but_does_not_inherit_a_departed_listeners_cooldown(
        self,
    ):
        timing = ConversationOpportunities(0.85)
        guests = [
            dict(id=name, name=name, detail="clear", distance=3)
            for name in ("Rowan", "Aster")
        ]
        timing.observe(guests[:1], 0)
        timing.offered("Rowan", 5, ("day",))
        present = timing.observe(guests[1:], 9)
        timing.changed_audience(present, ["Rowan", "Aster"], 9)
        self.assertEqual(timing.next_attempt, 5 + timing.cooldown_seconds)
        timing.changed_audience(present, ["Aster"], 10)
        self.assertEqual(timing.next_attempt, 5 + timing.quiet_seconds)
        self.assertIsNone(timing.choose(present, 12, ("day",)))
        self.assertEqual(
            timing.choose(present, timing.next_attempt, ("day",))["name"], "Aster"
        )

    def test_visual_reply_and_preview_use_the_same_measured_object(self):
        fix = {"block": "birch_planks", "position": [65, 72, 43], "tick": 10}
        for draft, answer, source in (
            ("Chalk. I see it.", "Birch planks.", "verified visual label"),
            ("Oak planks.", "Birch planks.", "verified visual label"),
            (
                "It's oak planks or birch planks.",
                "Birch planks.",
                "verified visual label",
            ),
            ("I see SEEN_OBJECT.", "I see birch planks.", "resolved visual reference"),
            ("SEEN_OBJECT.", "Birch planks.", "verified visual label"),
            ("Is it SEEN_OBJECT? I see birch planks.", "I see birch planks.", "model"),
            ("There's the birch planks!", "There's the birch planks!", "model"),
        ):
            with self.subTest(draft=draft):
                control = {}
                shown = []
                result = list(
                    describe_fixation(
                        lambda *a, **k: iter([draft[:3], draft[3:]]),
                        [],
                        32,
                        control,
                        fix,
                        shown.append,
                    )
                )
                self.assertEqual(result, [answer])
                self.assertEqual(shown, result)
                self.assertEqual(
                    control["visual_fixation"], {**fix, "rendering": source}
                )

    def test_spontaneous_openings_remember_subjects_across_interruptions(self):
        recent = ["I wonder if my thoughts can walk beside me.", "It's a long hall."]
        self.assertTrue(stale_opening("I wonder where the lake is.", recent))
        recent.append("Look at me, lost in thought.")
        self.assertTrue(stale_opening("Sometimes my thoughts race.", recent))
        self.assertFalse(stale_opening("Did you build that balcony?", recent))


if __name__ == "__main__":
    unittest.main()
