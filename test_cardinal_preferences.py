import json
import unittest

from cardinal_dialogue import focus_conversation, free_speech
from cardinal_preferences import (
    answer_selection,
    ballot,
    direct_choice,
    gives_reason,
    prior_choice,
    select_reply,
    uncertain_reason,
)


class ResidentPreferenceTests(unittest.TestCase):
    def test_introductory_task_is_separate_from_offered_options(self):
        self.assertEqual(
            direct_choice(
                "Which would you bring to a dark cellar, a lantern or a spoon?"
            ).options,
            ("a lantern", "a spoon"),
        )
        self.assertEqual(
            direct_choice("What would you plant by the window: basil or mint?").options,
            ("basil", "mint"),
        )
        self.assertEqual(
            direct_choice("Which would you rather learn, carving or baking?").options,
            ("carving", "baking"),
        )
        self.assertEqual(
            direct_choice("Which would you rather, paint, dance or sing?").options,
            ("paint", "dance", "sing"),
        )
        prompt = "The foal needs a name. Would you call it Alder or Driftwood?"
        self.assertEqual(
            (direct_choice(prompt).question, direct_choice(prompt).options),
            (prompt, ("Alder", "Driftwood")),
        )
        self.assertIsNone(
            direct_choice("I heard a noise. Are you carrying tea or coffee?")
        )
        history = [(prompt, "Driftwood has a nice ring to it.")]
        self.assertEqual(
            prior_choice(
                direct_choice("What makes Driftwood sound good to you?"), history
            ).reason_subject,
            "Driftwood",
        )
        self.assertIsNone(
            prior_choice(direct_choice("Why did you pick the paint?"), history)
        )

    def test_offered_alternatives_are_not_motor_instructions_or_world_facts(self):
        for line in (
            "Are you bottom or top",
            "Which do you prefer, tea or coffee?",
            "Would you rather paint or dance?",
            "Tea or coffee?",
        ):
            with self.subTest(line=line):
                self.assertEqual(direct_choice(line).kind, "alternatives")
        for line in (
            "Please pick up the tea or coffee.",
            "Are you carrying tea or coffee?",
            "Is the door on the left or the right?",
            "Which one did you pick up?",
            "Can we see the river from here?",
            "Say exactly: are you bottom or top?",
        ):
            with self.subTest(line=line):
                self.assertIsNone(direct_choice(line))

    def test_reference_follows_an_unbroken_exchange_and_survives_reordering(self):
        history = [
            ("Would you rather drink tea or coffee?", "I prefer coffee."),
            ("Which one?", "Coffee."),
        ]
        repeated = prior_choice(direct_choice("Do you prefer coffee or tea?"), history)
        self.assertEqual(
            (repeated.prior_selection, repeated.options), ("coffee", ("coffee", "tea"))
        )
        reason = prior_choice(direct_choice("Why that one?"), history)
        self.assertEqual((reason.kind, reason.prior_selection), ("reason", "coffee"))
        changed = history + [("Who built that bridge?", "Jules.")]
        self.assertIsNone(prior_choice(direct_choice("Why?"), changed))
        self.assertEqual(
            prior_choice(direct_choice("Which one do you prefer?"), changed).previous,
            (),
        )
        self.assertEqual(
            prior_choice(direct_choice("Which one do you prefer?"), []).kind,
            "reference",
        )
        self.assertFalse(gives_reason("I just prefer coffee.", reason))
        self.assertFalse(
            gives_reason("I chose coffee because it is my personal preference.", reason)
        )
        self.assertFalse(
            gives_reason("I felt like my sleeves were shifting beside me.", reason)
        )
        self.assertFalse(gives_reason("I'm curious about you.", reason))
        self.assertTrue(gives_reason("I like the bitter taste of coffee.", reason))
        self.assertTrue(uncertain_reason("I can't explain why."))
        self.assertFalse(gives_reason("I can't explain why.", reason))

    def test_symmetric_roles_retain_speaker_and_listener(self):
        choice = direct_choice("Will you lead or do you want me to lead?")
        self.assertEqual(ballot(choice)[:2], ["the first option", "the second option"])
        self.assertEqual(
            answer_selection("I'd like to lead.", choice), "the first option"
        )
        self.assertEqual(
            answer_selection("I'd like you to lead.", choice), "the second option"
        )
        self.assertIsNone(
            answer_selection("I want to see what we can do together.", choice)
        )
        self.assertIsNone(answer_selection("Yes.", choice))
        distinct = direct_choice(
            "Will you pour the tea or do you want me to brew coffee?"
        )
        self.assertIsNone(
            answer_selection("I would like you to pour the tea.", distinct)
        )
        self.assertIsNone(answer_selection("I would rather brew the coffee.", distinct))
        self.assertEqual(
            answer_selection("I would like you to brew coffee.", distinct),
            "the second option",
        )

    def test_a_measured_drive_is_not_an_invitation_decision(self):
        choice = direct_choice("Can we play chess together?")
        for words, selection in [
            ("Yes, let’s play.", "yes"),
            ("Yes, I don't mind.", "yes"),
            ("Not now.", "not now"),
            ("No.", "no"),
            ("Maybe.", "undecided"),
            ("I do feel strong arousal.", None),
            ("I'd like to explore what we can do together.", None),
        ]:
            with self.subTest(words=words):
                self.assertEqual(answer_selection(words, choice), selection)

        def stream(prompt, budget, *, social):
            json.dumps(social)
            self.assertIn("chess", prompt[-1]["content"])
            self.assertIn("0.92", prompt[0]["content"])
            return iter(["No, I don't feel like playing."])

        controls = dict(
            choice=choice,
            choice_listener="Guest",
            choice_measure=lambda m: len(str(m)) // 4,
            choice_limit=1024,
            seed=4,
            recent=[],
            allow_repeat=False,
        )
        prompt = [dict(role="user", content=choice.question)]
        focus_conversation(
            prompt,
            controls,
            dict(episode=8, thought="A date", drives={"sexual_desire": 0.92}),
        )
        self.assertNotIn("focus_expression", controls)
        previews = []
        result = "".join(
            free_speech(
                stream,
                prompt,
                48,
                controls,
                on_preview=previews.append,
                choose=lambda p, opts: "no",
            )
        )
        self.assertEqual(
            (result, previews),
            ("No, I don't feel like playing.", ["No, I don't feel like playing."]),
        )
        self.assertEqual(controls["choice_receipt"]["selected"], "no")

    def test_selection_does_not_leak_rejected_or_contradictory_prose(self):
        choice = direct_choice("Will you lead or do you want me to lead?")
        controls = dict(
            choice=choice,
            choice_listener="Guest",
            choice_measure=lambda m: 0,
            choice_limit=1024,
            seed=42,
            recent=[],
            allow_repeat=False,
        )
        for draft in ("I feel close to you.", "I'm standing right here with you."):
            with self.subTest(draft=draft):
                previews = []
                text = "".join(
                    free_speech(
                        lambda *a, **k: iter([draft]),
                        [],
                        48,
                        controls,
                        on_preview=previews.append,
                        choose=lambda p, o: "the first option",
                    )
                )
                self.assertEqual(
                    (text, previews), ("The first option.", ["The first option."])
                )

    def test_free_answer_and_fallback_votes_can_choose_different_roles(self):
        choice = direct_choice("Are you bottom or top?")
        controls = dict(
            choice=choice,
            choice_listener="Guest",
            choice_measure=lambda m: 0,
            choice_limit=1024,
            seed=42,
            recent=[],
            allow_repeat=False,
        )
        direct = "".join(
            free_speech(
                lambda *a, **kw: iter(["Bottom. I'm Cardinal."]),
                [],
                48,
                controls,
                choose=lambda *_: self.fail("the free answer already chose"),
            )
        )
        self.assertEqual(direct, "Bottom.")
        for vote in ("top", "bottom", "neither one", "no preference"):
            with self.subTest(vote=vote):
                answer = "".join(
                    free_speech(
                        lambda *a, **kw: iter(["I can feel the air."]),
                        [],
                        48,
                        controls,
                        choose=lambda *_: vote,
                    )
                )
                self.assertEqual(answer, vote.capitalize() + ".")

    def test_merely_mentioning_an_option_does_not_express_a_preference(self):
        question = direct_choice("Do you prefer tea or coffee?")
        for candidate in (
            "You prefer coffee.",
            "There is a cup of coffee on the table.",
            "I see tea.",
        ):
            self.assertIsNone(answer_selection(candidate, question))
        self.assertEqual(answer_selection("Coffee gets my vote.", question), "coffee")

    def test_label_position_is_cross_checked_without_choosing_a_default(self):
        options = ["rain", "wind", "either one", "no preference"]
        for order in (options, options[::-1]):
            calls = []

            def decide(_, labels):
                calls.append(labels[:])
                return ("wind", "rain", "wind")[len(calls) - 1]

            pick, votes, rule = select_reply(decide, [], order)
            self.assertEqual(
                (pick, votes, rule), ("wind", ["wind", "rain", "wind"], "majority")
            )
            self.assertEqual(len({labels.index("wind") for labels in calls}), 3)


if __name__ == "__main__":
    unittest.main()
