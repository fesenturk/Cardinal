import unittest
from unittest.mock import Mock

from cardinal_dialogue import free_speech, initiate_conversation
from cardinal_planned_speech import (
    asks_for_topic,
    names_subject,
    recalls_question,
    record_final_subject,
    subject_of,
    topic_speech,
)
from quinella_encounters import communicated_invitation


class PlannedSpeechTests(unittest.TestCase):
    def test_subject_can_be_any_named_plan(self):
        for plan, subject in (
            ("Ask Robin about oral–anal contact", "oral–anal contact"),
            (
                "I'd like to talk with Robin about the cancelled flight",
                "the cancelled flight",
            ),
            ("Discuss the tide chart with Robin", "the tide chart"),
        ):
            self.assertEqual(subject_of(plan, "Robin")[1], subject)
            self.assertIsNone(subject_of(plan, "Another player"))
        self.assertIsNone(subject_of("Imagine a picnic by the river", "Robin"))
        self.assertTrue(asks_for_topic("What exactly did you want to ask me?"))
        self.assertFalse(asks_for_topic("Do you like tea or coffee?"))

    def test_specific_words_survive_and_unrelated_desire_does_not(self):
        generate = Mock(
            side_effect=["You can feel my desire.", "How do you feel about rimming?"]
        )
        feedback = {}
        actual = topic_speech(
            ("ask", "oral–anal contact"),
            listener="Robin",
            generate=generate,
            feedback=feedback,
        )
        self.assertEqual(actual, "How do you feel about rimming?")
        self.assertTrue(feedback["topic_named"])
        self.assertEqual(feedback["attempts"], 2)
        self.assertFalse(
            names_subject("oral–anal contact", "How do you feel about oral sex?")
        )
        self.assertFalse(names_subject("oral sex", "Would you like to go fishing?"))

    def test_model_can_word_an_addressed_question_around_its_selected_subject(self):
        for topic in ("anal sex", "tomorrow’s ferry"):
            feedback = {}
            generate = Mock(
                side_effect=["I feel good.", "Could we talk about TOPIC for a minute?"]
            )
            actual = topic_speech(
                ("ask", topic), listener="Robin", generate=generate, feedback=feedback
            )
            self.assertEqual(actual, f"Could we talk about {topic} for a minute?")
            self.assertEqual(feedback["wording"], "model phrasing with chosen subject")
        quiet = Mock(side_effect=["I feel good.", "null"])
        self.assertEqual(
            topic_speech(("ask", "the moon"), listener="Robin", generate=quiet), ""
        )

    def test_final_choice_includes_the_literal_subject_and_the_actual_words(self):
        import json

        for decision, expected in [
            ("speak", "How do you feel about the ferry?"),
            ("keep private", ""),
        ]:
            generate = Mock(
                side_effect=["I am distracted.", "How do you feel about TOPIC?"]
            )
            select = Mock(return_value=decision)
            feedback = {}
            output = topic_speech(
                ("ask", "the ferry"),
                listener="Robin",
                generate=generate,
                select=select,
                feedback=feedback,
            )
            self.assertEqual(output, expected)
            offered = json.loads(select.call_args.args[0][-1]["content"])
            self.assertEqual(
                offered,
                dict(
                    listener="Robin",
                    chosen_subject="the ferry",
                    exact_question="How do you feel about the ferry?",
                ),
            )
            self.assertEqual(feedback["wording_decision"], decision)

    def test_an_explicit_privacy_decision_can_be_recalled_without_inventing_a_different_topic(
        self,
    ):
        for draft, expected in [
            ("I'd rather keep that to myself.", "I'd rather keep that to myself."),
            ("I wanted to ask about hats.", "Keep private."),
        ]:
            controls = dict(
                addressed_subject=("ask", "our holiday plans"),
                subject_listener="Robin",
                private_wording_decision="keep private",
            )
            words = "".join(
                free_speech(
                    lambda *args, **kwargs: iter([draft]),
                    [{"role": "user", "content": "What were you asking?"}],
                    32,
                    controls,
                )
            )
            self.assertEqual(words, expected)
            self.assertEqual(
                controls["topic_feedback"]["outcome"], "recalled private decision"
            )

    def test_general_topic_needs_a_question_and_specific_content(self):
        generate = Mock(
            side_effect=["The tide chart is here.", "Did you bring the tide chart?"]
        )
        self.assertEqual(
            topic_speech(
                ("ask", "the tide chart"), listener="Robin", generate=generate
            ),
            "Did you bring the tide chart?",
        )
        self.assertFalse(names_subject("the tide chart", "You're looking thoughtful."))

    def test_silence_and_missed_subjects_are_never_marked_spoken(self):
        for sequence, outcome in [
            (['{"say":null}'], "kept private"),
            (['{"say":', '{"other":42}'], "no usable wording"),
            (["I'm feeling a lot.", "Can you feel my desire?"], "draft missed topic"),
        ]:
            feedback = {}
            self.assertEqual(
                topic_speech(
                    ("ask", "oral sex"),
                    listener="Robin",
                    generate=Mock(side_effect=sequence),
                    feedback=feedback,
                ),
                "",
            )
            self.assertEqual(feedback["outcome"], outcome)
            self.assertFalse(feedback["topic_named"])

    def test_planned_generation_enters_the_existing_brain_context(self):
        from cardinal_regulation import CURRENT

        state = dict(valence=0.3, arousal=0.6, affiliation=0.4, exploration=0.2)

        def generate(messages, budget, *, social):
            self.assertEqual(CURRENT.get(), state)
            self.assertIn("opening hours", messages[-1]["content"])
            return "What are the opening hours?"

        result = initiate_conversation(
            {"tick": 9, "neuro": {"regulation": state}},
            "Robin",
            name="Ellis",
            history=[],
            recent=[],
            generate=generate,
            measure=lambda _: 40,
            intention="Ask Robin about the opening hours",
        )
        self.assertEqual(result, "What are the opening hours?")

    def test_talking_about_an_activity_does_not_authorize_it(self):
        plan = "Ask Robin about oral sex"
        for line in (
            "Would you like to talk about oral sex?",
            "How would you feel about oral sex?",
            "Do you want to share your thoughts on oral sex?",
        ):
            self.assertTrue(names_subject("oral sex", line))
            self.assertFalse(communicated_invitation(plan, line))
        self.assertTrue(
            communicated_invitation(plan, "Would you like to have oral sex with me?")
        )

    def test_similar_wording_can_ask_about_a_different_subject(self):
        line = "What do you think about oral sex?"
        older = "What do you think about oral–anal contact?"
        self.assertEqual(
            topic_speech(
                ("ask", "oral sex"),
                listener="Robin",
                generate=lambda *_: line,
                recent=[older],
            ),
            line,
        )
        self.assertEqual(
            topic_speech(
                ("ask", "oral sex"),
                listener="Robin",
                generate=lambda *_: line,
                recent=[line],
            ),
            "",
        )
        evidence = record_final_subject(
            "oral–anal contact",
            "I wanted your thoughts on oral‑anal contact.",
            {"outcome": "draft missed topic"},
        )
        self.assertTrue(evidence["topic_named"])
        self.assertEqual(evidence["outcome"], "named in conversation")

    def test_explicit_recall_repeats_the_residents_actual_delivered_question(self):
        said = "What do you think of that new telescope?"
        controls = dict(
            addressed_subject=("ask", "new telescope"),
            subject_listener="Kaya",
            delivered_question=said,
        )
        self.assertTrue(recalls_question("What exactly did you want to ask me?"))
        self.assertFalse(recalls_question("What's on your mind?"))
        self.assertEqual("".join(free_speech(None, [], 32, controls)), said)
        self.assertEqual(
            controls["topic_feedback"]["outcome"], "recalled delivered question"
        )

    def test_explicit_recall_can_name_an_intended_topic_without_reissuing_the_request(
        self,
    ):
        from cardinal_planned_speech import recalled_subject

        controls = dict(
            addressed_subject=("ask", "tomorrow’s ferry timetable"),
            subject_listener="Robin",
            recall_intention=True,
        )
        result = "".join(free_speech(None, [], 32, controls))
        self.assertEqual(result, "Tomorrow’s ferry timetable.")
        receipt = record_final_subject(
            controls["addressed_subject"][1], result, controls["topic_feedback"]
        )
        self.assertEqual(receipt["outcome"], "recalled intended subject")
        self.assertEqual(
            recalled_subject(("ask whether", "we could take the ferry")), ""
        )
        self.assertEqual(recalled_subject(("ask", "/say unrelated")), "")

    def test_direct_quantity_questions_can_read_the_current_measurement(self):
        from unittest.mock import patch

        for query, drive, value, expected in (
            ("How thirsty are you?", "thirst", 0.19, "2/10."),
            ("How sexually aroused are you right now?", "sexual_desire", 0.91, "9/10."),
        ):
            controls = dict(
                focus_expression=(drive, value),
                focus_body_question=True,
                focus_alignment=[drive],
            )
            with patch("cardinal_dialogue.felt_state_sentence", return_value=""):
                words = "".join(
                    free_speech(None, [dict(role="user", content=query)], 32, controls)
                )
            self.assertEqual(words, expected)
            self.assertEqual(controls["reported_measurement"]["value"], value)

    def test_persisted_question_matches_the_acknowledged_recipient_and_original_plan(
        self,
    ):
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from cardinal_chat_delivery import ChatDelivery
        from cardinal_planned_speech import saved_question

        resident = SimpleNamespace(speech_receipts={})
        with TemporaryDirectory() as directory:
            store = ChatDelivery(Path(directory) / "turns.sqlite3")
            for index, (words, expected) in enumerate(
                (
                    ("I feel good.", "draft missed topic"),
                    ("When is the last ferry?", "delivered"),
                ),
                start=1,
            ):
                event = f"opening-{index}"
                resident.speech_receipts[index] = dict(
                    initiative_event=event,
                    recipient="R",
                    initiated_with="Robin",
                    planned_activity="Ask Robin about the last ferry",
                    sha256=sha256(words.encode()).hexdigest(),
                )
                seq = store.offer_initiative(
                    "world", event, "Robin", "R", dict(text=words)
                )
                self.assertNotEqual(
                    store.last_delivered_opening("world", "R"), (event, words)
                )
                store.acknowledge("world", seq)
                opening = store.last_delivered_opening("world", "R")
                self.assertEqual(
                    saved_question(resident, "R", opening)["state"], expected
                )
                self.assertFalse(saved_question(resident, "someone else", opening))
                self.assertFalse(
                    saved_question(resident, "R", (event, "A different message."))
                )
                self.assertIsNone(store.last_delivered_opening("another world", "R"))
