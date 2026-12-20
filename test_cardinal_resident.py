import tempfile
import threading
import unittest
import uuid
import io
import json
import hashlib
import time
from pathlib import Path
from unittest.mock import patch

import torch
from cardinal_minecraft import MinecraftBridge, game_senses, sound_response, walk_intent
from cardinal_connectome import Connectome
from cardinal_perception import clean_avatar, observe, visual_request
from cardinal_world import Resident, staged_contact, voice_messages
from cardinal_dialogue import (
    scene_observations,
    free_speech,
    remembered_name,
    speech_context,
    SocialLogits,
)
from minecraft.audit_conversation import denies_player_body
from cardinal_food import verified_bite, verified_item, witnessed_meal
from embodied_actions import (
    ResidentEndpoint,
    Target,
    food_targets,
    resolve_target,
    decide,
    native_hand,
)
from cardinal_estate_route import landmark, waypoint
from cardinal_resident_intent import predict, WEIGHTS


class ResidentSpeechTest(unittest.TestCase):
    def test_private_recall_rotates_a_long_biography_and_preserves_a_full_dialogue(
        self,
    ):
        from cardinal_identity_context import with_identity
        from cardinal_world import chat_length

        source = [
            {"role": "system", "content": "Plan privately."},
            {"role": "user", "content": "What next?"},
        ]
        profile = {"bio": "I sketch. I travel. I sew. I teach. I write."}
        first = with_identity(source, profile, "", chat_length, 994, start=0)
        following = with_identity(source, profile, "", chat_length, 994, start=3)
        self.assertIn("I sketch. I travel. I sew.", first[0]["content"])
        self.assertIn("I teach. I write. I sketch.", following[0]["content"])
        self.assertEqual(first[-1], source[-1])
        self.assertIs(
            with_identity(source, profile, "", chat_length, chat_length(source)), source
        )

    def test_private_planning_and_game_dialogue_read_the_same_self_model(self):
        from cardinal_resident_plan import propose
        from cardinal_world import chat_length

        profile = {
            "bio": "I collect weathered maps. "
            + (" ".join(["Long ago I made ~."] * 40))
            + " I trained as a clockmaker.",
            "has_portrait": True,
            "portrait_impression": "Gold near the top.",
            "portrait_path": "private.png",
        }
        prompts = []

        def generate(messages, budget):
            prompts.append(messages)
            self.assertLessEqual(chat_length(messages) + budget, 1024)
            return "Compare two clockmaker maps."

        with patch("cardinal_resident_plan.semantic_appraisal", return_value={}):
            propose(
                "Rae",
                generate,
                {"self_identity": profile},
                "reflect",
                None,
                "clockmaker",
                [],
            )
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.pt"
            Resident().save(state)
            bridge = MinecraftBridge(
                state,
                threading.Lock(),
                Path(tmp) / "key",
                generate=generate,
                action_model=lambda _: "OK",
            )
            try:
                session = str(uuid.uuid4())
                bridge.session = session
                bridge.seen_at = time.monotonic()
                bridge.frame = dict(
                    body_type="player",
                    place="hall",
                    position=[0, 0, 0],
                    tick=100,
                    food=20,
                    table_action={},
                    pose={},
                    neuro={},
                )
                with (
                    patch.object(bridge, "identity_profile", return_value=profile),
                    patch("cardinal_minecraft.decide", return_value=("chat", "")),
                    patch("cardinal_minecraft.supported_reply", return_value=True),
                ):
                    bridge.generate_reply(
                        session,
                        "What was your clockmaker training like?",
                        "Joe",
                        "chat",
                        time.monotonic(),
                    )
            finally:
                bridge.close()
                bridge.worker.join(5)
        self.assertEqual(len(prompts), 2)
        for messages in prompts:
            self.assertIn("I trained as a clockmaker.", messages[0]["content"])
            self.assertNotIn("private.png", repr(messages))
        self.assertIn("Gold near the top.", prompts[0][0]["content"])
        self.assertNotIn("Gold near the top.", prompts[-1][0]["content"])
        self.assertEqual(
            prompts[-1][-1]["content"], "What was your clockmaker training like?"
        )

    def test_personal_question_selects_its_own_evidence_and_leaves_scene_questions_grounded(
        self,
    ):
        from cardinal_identity_context import spoken_identity
        from cardinal_world import chat_length

        profile = {
            "bio": "I play the cello in a small chamber orchestra. I restore old harps in my workshop.",
            "has_portrait": True,
            "portrait_impression": "Blue near the center, blue across the top.",
        }
        intro = {
            "role": "system",
            "content": "There is a fountain by the courtyard door.",
        }
        earlier = [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "Good morning."},
        ]

        def assemble(question, controls=None):
            turns = [intro, *earlier, {"role": "user", "content": question}]
            return spoken_identity(
                turns,
                profile,
                question,
                controls or {"resident_name": "Rae"},
                chat_length,
                936,
            )

        focused, controls = assemble(
            "Which instruments do you restore in your workshop?"
        )
        self.assertIn("old harps", focused[0]["content"])
        self.assertNotIn("cello", focused[0]["content"])
        self.assertEqual(focused[1:3], earlier)
        self.assertNotIn("old harps", str(controls["observation_reference_messages"]))
        for question in (
            "What is standing in front of you?",
            "Who did I meet in your workshop?",
            "What instrument do you play and what can you see here?",
        ):
            grounded, controls = assemble(question)
            self.assertIn("fountain", grounded[0]["content"])
            self.assertNotIn("observation_reference_messages", controls)

    def test_literal_memory_uses_the_speakers_fact_and_declines_unanswered_queries(
        self,
    ):
        from cardinal_conversation_memory import (
            recalled_fact,
            recalled_name,
            span_reader,
        )

        if not span_reader():
            self.skipTest("Extractive memory weights unavailable")
        history = [
            ("Tavi sewed my sleeve back on.", "That was kind."),
            ("I chose a yellow ribbon for the gate.", "It should stand out."),
        ]
        self.assertEqual(recalled_fact("Who mended my coat?", history), "Tavi")
        self.assertEqual(recalled_fact("What color was the ribbon?", history), "yellow")
        self.assertIsNone(recalled_fact("Who gave me my coat?", history))
        self.assertIsNone(
            recalled_fact(
                "Who made my ring?",
                [("If she had time, Ada might make my ring.", "I see.")],
            )
        )
        self.assertIsNone(
            recalled_fact(
                "What color was the ribbon?",
                history + [("I chose a blue ribbon.", "I see.")],
            )
        )
        self.assertIsNone(recalled_fact("Which would you prefer?", history))
        self.assertEqual(
            recalled_name(
                "What did I name my canoe?",
                [("I named my canoe Juniper Moon.", "Hello.")],
            ),
            "Juniper Moon",
        )
        self.assertEqual(
            recalled_fact(
                "What color was the bell?",
                [("I hung an amber bell. How can I silence it?", "Padding.")],
            ),
            "amber",
        )
        self.assertIsNone(
            recalled_fact(
                "What color was the bell?",
                [("What if I had hung a green bell?", "Interesting.")],
            )
        )

    def test_model_chosen_activity_is_shared_only_from_a_residents_own_imagery(self):
        from cardinal_conversation_memory import shareable_plan

        entry = dict(
            activity="Sketching the bridge",
            first_step="look",
            source="Guest model",
            scene_id=2,
        )
        frame = dict(
            neuro=dict(
                activity_proposals=[entry],
                open_imagination=dict(
                    origin="resident's chosen imagery", subject="Sketching the bridge"
                ),
            )
        )
        self.assertEqual(shareable_plan(frame), "Sketching the bridge.")
        frame["neuro"]["open_imagination"]["manual"] = True
        self.assertIsNone(shareable_plan(frame))

    def test_only_the_resident_can_claim_the_observed_steps(self):
        from embodied_evidence import assess, grounded_redraft

        record = {
            "action": "sequence",
            "confirmed": True,
            "result": {
                "steps": [
                    {
                        "action": "sit",
                        "confirmed": True,
                        "result": {"state": "done", "seat": [1, 2, 3]},
                    }
                ],
                "requested": 1,
            },
        }
        self.assertIs(assess("You sat down on the chair.", record, False), False)
        self.assertIn(
            "I sat down",
            grounded_redraft("River", "Alex", "Have a seat", record)[0]["content"],
        )

    def test_sequence_confirmation_uses_the_last_observed_step(self):
        from embodied_evidence import assess
        from cardinal_food import verified_item

        drink = {
            "state": "done",
            "request": 12,
            "verb": "eatheld",
            "detail": "Amber Tea",
            "use_animation": "drink",
            "count_before": 1,
            "count_after": 0,
            "stat_delta": 1,
        }
        receipt = {
            "action": "sequence",
            "confirmed": True,
            "result": {
                "requested": 2,
                "steps": [
                    {
                        "action": "sit",
                        "confirmed": True,
                        "result": {"state": "done", "seat": [1, 2, 3]},
                    },
                    {
                        "action": "eatheld",
                        "confirmed": True,
                        "consumed": True,
                        "result": drink,
                    },
                ],
            },
        }
        self.assertTrue(verified_item(drink))
        self.assertTrue(assess("I sat down and drank the Amber Tea.", receipt, True))
        self.assertFalse(assess("I picked up my drink.", receipt, True))
        self.assertFalse(assess("I didn't drink it.", receipt, True))

    def test_reflective_followup_uses_free_choices_emotion_and_conversation_history(
        self,
    ):
        from cardinal_dialogue import conversational_context
        from cardinal_world import native_messages

        line = "Tell me what you've been considering."
        history = [("Why are you waiting here?", "I'm deciding where to go next.")]
        question = {"role": "user", "content": line}
        idea = "Arrange shells into a tide calendar."
        for proposals, feeling in (([], "joy"), ([{"activity": idea}], "sadness")):
            with self.subTest(proposals=proposals):
                frame = {
                    "place": "harbour",
                    "neuro": {
                        "activity_desires": [{"activity": "swimming", "share": 0.99}],
                        "activity_proposals": proposals,
                        "emotions": {feeling: 0.6},
                    },
                }
                control = {"compact_native": True}
                selected = conversational_context(
                    [{"role": "system", "content": "observations"}, question],
                    control,
                    frame,
                    "Jules",
                    "River",
                    line,
                    history=history,
                )
                sent = native_messages(selected, control)
                self.assertNotIn("swimming", sent[0]["content"])
                self.assertEqual(idea in sent[0]["content"], bool(proposals))
                self.assertIn(feeling, sent[0]["content"])
                self.assertEqual(
                    [turn["content"] for turn in sent[1:]], [*history[0], line]
                )

    def test_reflection_before_any_choice_is_independent_of_classifier_rank(self):
        from cardinal_dialogue import conversational_context
        from cardinal_world import native_messages

        line = "Tell me what you've been considering."
        messages = [
            {"role": "system", "content": "observations"},
            {"role": "user", "content": line},
        ]

        def prompt(tissue):
            controls = {"compact_native": True}
            selected = conversational_context(
                messages, controls, {"neuro": tissue}, "Jules", "River", line
            )
            return native_messages(selected, controls)

        empty = prompt({})
        for field in ("activity_desires", "activity_estimates"):
            self.assertEqual(
                prompt({field: [{"activity": "reading", "share": 1.0}]}), empty
            )

    def test_a_question_about_someone_else_does_not_disclose_the_residents_preference(
        self,
    ):
        from cardinal_dialogue import private_attention

        for line in (
            "What is she thinking?",
            "What was my idea again?",
            "What can you see in the room?",
        ):
            with self.subTest(line=line):
                self.assertIsNone(private_attention(line))

    def test_general_introspection_does_not_replace_the_question_with_a_picture_description(
        self,
    ):
        frame = {
            "body_type": "player",
            "neuro": {
                "visual_imagination": {
                    "decoded_subject": "reading",
                    "description": "reading",
                    "origin": "predicted activity preference",
                    "tick": 42,
                }
            },
        }
        for line in (
            "so you have a mind?",
            "what do you think in your mind",
            "If you had a minute to daydream here, where would your thoughts go?",
        ):
            with self.subTest(line=line):
                messages, control = speech_context(
                    Resident(), frame, line, "Guest", lambda _: 0
                )
                self.assertNotIn("attended_picture", control)
                self.assertEqual(messages[-1]["content"], line)

    def test_scene_reads_keep_only_versioned_history_that_fit_the_original_budget(self):
        from cardinal_dialogue import conversational_context

        question = {"role": "user", "content": "What do you see on the table?"}
        scene = {"role": "system", "content": "A jar is on the table."}
        old = [
            {"role": "user", "content": "What is on the table?"},
            {"role": "assistant", "content": "An obsolete reply."},
        ]
        control = {"compact_native": True}
        result = conversational_context(
            [scene, *old, question],
            control,
            {},
            "Guest",
            "River",
            question["content"],
            history=[
                (
                    "What was on the table earlier?",
                    "An exchange too long to fit alongside the scene.",
                )
            ],
        )
        self.assertEqual(result, [scene, question])
        self.assertFalse(control["compact_native"])

    def test_completed_clause_survives_a_broken_in_sentence_restart(self):
        from cardinal_dialogue import completed_restatement

        self.assertEqual(
            completed_restatement("No, please don' aNo, please don't eat the cake."),
            "No, please don't eat the cake.",
        )
        self.assertEqual(
            completed_restatement("Take the lef nTake the left door."),
            "Take the left door.",
        )
        ordinary = "Cardinal wrote PostScript in the library."
        self.assertEqual(completed_restatement(ordinary), ordinary)

    def test_asking_about_feelings_preserves_the_circuit_context(self):
        from embodied_actions import decide
        from embodied_policy import DIRECTORY

        if not (DIRECTORY / "readout.safetensors").exists():
            self.skipTest("Body policy unavailable")
        for question in ("How do you feel right now?", "How are you holding up?"):
            self.assertEqual(decide(question, {}, {}), ("chat", ""))
        self.assertEqual(
            decide("Are you feeling hungry right now?", {}, {})[0], "appetite"
        )

    def test_ambiguous_recall_uses_the_previous_referent_without_consuming_anything(
        self,
    ):
        prior = Target("a", "bread", "previously discussed", (2, 3, 4))
        targets = {"a": prior, "b": Target("b", "cake", "visible", (4, 3, 2))}
        question = "Did you already have yours?"
        self.assertEqual(
            decide(question, targets, {"name": "bread", "position": [2, 3, 4]}),
            ("recall", "a"),
        )
        self.assertNotEqual(decide(question, {"b": targets["b"]}, {}), ("recall", "a"))

    def test_reaction_to_a_reported_event_does_not_require_a_world_action_receipt(self):
        questions = (
            "I read your private note out loud at supper. How did that sit with you?",
            "I shared your letter without asking. How did that make you feel?",
        )
        for line in questions:
            with self.subTest(line=line):
                self.assertEqual(decide(line, {}, {}), ("chat", ""))

    def test_asking_about_an_unexecuted_action_still_requires_evidence(self):
        from embodied_evidence import assess

        bread = Target("a", "bread", "previously discussed", (2, 3, 4))
        for line in (
            "Did you eat it?",
            "How did you feel after eating it?",
            "I was at the table. How did you feel after eating it?",
        ):
            with self.subTest(line=line):
                self.assertEqual(
                    decide(
                        line, {"a": bread}, {"name": "bread", "position": [2, 3, 4]}
                    ),
                    ("recall", "a"),
                )
        self.assertIs(
            assess(
                "I ate some of it earlier.",
                {"operation": "meal recall", "item": "bread", "witnessed": False},
                False,
            ),
            False,
        )

    def test_reported_social_event_can_deliver_the_original_withheld_draft(self):
        # Replay the actual candidate's first rejected draft as decoder output to isolate delivery.
        words = "That was a little unsettling. I'd rather keep that conversation between us."
        question = (
            "I read your private note out loud at supper. How did that sit with you?"
        )
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.pt"
            Resident().save(state)
            bridge = MinecraftBridge(
                state, threading.Lock(), Path(tmp) / "key", generate=lambda *_: words
            )
            try:
                session = str(uuid.uuid4())
                bridge.session = session
                bridge.seen_at = time.monotonic()
                bridge.frame = dict(
                    body_type="player",
                    place="hall",
                    position=[0, 0, 0],
                    tick=100,
                    food=20,
                    table_action={},
                    pose={},
                    neuro=bridge.connectome.readout(),
                )
                self.assertEqual(
                    bridge.generate_reply(
                        session, question, "Jo", "chat", time.monotonic()
                    ),
                    words,
                )
                event = bridge.snapshot()["events"][-1]
                self.assertEqual(
                    (event["decision"], event["body_evidence"], event["text"]),
                    ("chat", {}, words),
                )
                self.assertFalse(bridge.draft_reviews)
            finally:
                bridge.close()
                bridge.worker.join(5)

    def test_social_signal_changes_with_the_target_and_tone_of_a_remark(self):
        from cardinal_regulation import semantic_appraisal
        from embodied_policy import DIRECTORY

        if not (DIRECTORY / "social-appraisal.safetensors").exists():
            self.skipTest("Social appraisal weights unavailable")
        praise = semantic_appraisal(
            "That was fucking brilliant, Cardinal. I'm glad you're here.",
            addressed=True,
        )
        attack = semantic_appraisal("You're a fucking idiot, Cardinal.", addressed=True)
        reported = semantic_appraisal(
            "Someone called me a fucking idiot today, Cardinal.", addressed=True
        )
        self.assertGreater(float(praise[0]), float(attack[0]) + 0.2)
        self.assertGreater(float(attack[2]), float(praise[2]) + 0.2)
        self.assertGreater(float(reported[1]), float(reported[2]) + 0.1)

    def test_retry_carries_the_measured_outcome_and_keeps_the_speakers_words(self):
        from embodied_evidence import grounded_redraft, measurement_summary

        sight = {"item": "iron_door", "result": "unseen"}
        prompt = grounded_redraft("Rae", "Lee", "Over there?", sight)
        self.assertEqual([row["role"] for row in prompt], ["system", "user"])
        self.assertEqual(prompt[1]["content"], "Over there?")
        self.assertIn("iron door", prompt[0]["content"])
        self.assertNotIn("bite", prompt[0]["content"])
        for mode in ({}, {"dialogue": True}, {"record_only": True}, {"rephrase": True}):
            measured = grounded_redraft("Rae", "Lee", "Over there?", sight, **mode)
            control = grounded_redraft(
                "Rae", "Lee", "Over there?", sight, observed=False, **mode
            )
            self.assertEqual(measured[1], control[1])
            if not mode.get("record_only") and not mode.get("rephrase"):
                self.assertEqual(measured[1]["content"], "Over there?")
            self.assertIn("iron door", measured[0]["content"])
            self.assertNotIn("iron door", control[0]["content"])
            observation = measurement_summary(sight, "You")
            without_observation = measured[0]["content"].replace(observation, "")
            self.assertEqual(without_observation.split(), control[0]["content"].split())
        for witnessed in (False, True):
            previous = {
                "operation": "meal recall",
                "item": "bread",
                "witnessed": witnessed,
            }
            text = measurement_summary(previous)
            self.assertIn("bread", text)
            self.assertEqual("ate some" in text, witnessed)
            self.assertIn("No additional bite", text)
            for mode in ({"record_only": True}, {"rephrase": True}):
                past = grounded_redraft("Rae", "Lee", "And earlier?", previous, **mode)
                control = grounded_redraft(
                    "Rae", "Lee", "And earlier?", previous, observed=False, **mode
                )
                self.assertEqual(past[-1], control[-1])
                self.assertNotIn("just happened", past[-1]["content"])
                self.assertIn("bread", past[0]["content"])
                self.assertNotIn("additional bite", past[0]["content"])
        walking = measurement_summary(
            {
                "operation": "approach",
                "navigation": "blocked",
                "measured_progress": 0,
                "destination": "Lee",
            }
        )
        self.assertIn("blocked", walking)
        self.assertIn("0 blocks", walking)
        hands = measurement_summary(
            {
                "action": "place",
                "result": {"state": "no_change", "detail": "stone"},
                "confirmed": False,
            }
        )
        self.assertIn("no_change", hands)
        self.assertNotIn("bite", hands)

    def test_recall_cannot_publish_a_new_meal_commitment(self):
        from embodied_evidence import assess
        from embodied_policy import DIRECTORY

        if not (DIRECTORY / "nli" / "model_quint8_avx2.onnx").is_file():
            self.skipTest("Evidence model unavailable")
        import importlib.util

        if importlib.util.find_spec("onnxruntime") is None:
            self.skipTest("ONNX Runtime unavailable")
        recall = {"operation": "meal recall", "witnessed": True, "item": "bread"}
        self.assertIs(
            assess("I will take a slice as well. Thank you.", recall, True), False
        )
        self.assertIs(
            assess(
                "I'm still waiting for my turn. I'm glad you offered, though!",
                recall,
                True,
            ),
            False,
        )
        for off_topic in (
            "You know what I say.",
            "You can see where I can put it.",
            "I already put the plate away.",
        ):
            self.assertIs(assess(off_topic, recall, True), False)
        for account in (
            "I've had my fill.",
            "I did, actually.",
            "No thanks, I've already had some.",
        ):
            self.assertIs(assess(account, recall, True), True)
        for state, words in (
            ("unseen", "I'm still looking for it."),
            ("seen", "I see the cake."),
        ):
            observation = {"result": state, "item": "cake", "consumed": False}
            self.assertIs(assess(words, observation, False), True)
        self.assertIs(
            assess(
                "I see the cake on the table. I will take a bite.",
                {"result": "unseen", "item": "cake"},
                False,
            ),
            False,
        )
        self.assertIs(
            assess(
                "Oh, I'm sorry! I just took a bite.",
                {"result": "ate", "item": "bread"},
                True,
            ),
            True,
        )

    def test_instrument_receipts_require_speech_about_the_observed_action(self):
        from embodied_evidence import assess, stated_facts, hypothetical_only
        from embodied_policy import DIRECTORY

        if not (DIRECTORY / "nli" / "model_quint8_avx2.onnx").is_file():
            self.skipTest("Evidence model unavailable")
        hand = {
            "action": "hold",
            "result": {"state": "done", "detail": "compass"},
            "confirmed": True,
        }
        self.assertFalse(any("ate" in yes for _, yes, _ in stated_facts(hand, False)))
        self.assertIs(assess("I am holding the compass in my hand.", hand, False), True)
        self.assertIs(assess("I am holding a sword.", hand, False), False)
        recall = {"operation": "meal recall", "witnessed": True, "item": "apple"}
        self.assertIs(
            assess(
                "I personally ate some of the apple earlier in this conversation.",
                recall,
                True,
            ),
            True,
        )
        self.assertIs(assess("That was kind of you to invite me.", recall, True), False)
        self.assertIs(
            assess(
                "I'm glad we stopped here.",
                {"result": "seen", "item": "pear", "consumed": False},
                False,
            ),
            False,
        )
        unseen = {
            "operation": "eat",
            "result": "unseen",
            "item": "cake",
            "consumed": False,
        }
        self.assertIs(
            assess("I looked, but I can't see the damn thing.", unseen, False), True
        )
        self.assertIsNot(assess("I looked.", unseen, False), True)
        self.assertIsNot(assess("I can see it from here.", unseen, False), True)
        self.assertIs(
            assess(
                "I'm not sure who you are.",
                {"operation": "cancel", "status": "cancel"},
                False,
            ),
            False,
        )
        self.assertIs(
            assess(
                "No bite taken.", {"operation": "cancel", "status": "cancel"}, False
            ),
            True,
        )
        self.assertIsNot(
            assess(
                "I took a bite.", {"operation": "cancel", "status": "cancel"}, False
            ),
            True,
        )
        from embodied_actions import supported_reply

        self.assertTrue(
            supported_reply(
                "No bite taken.",
                None,
                evidence={"operation": "cancel", "status": "cancel"},
            )
        )
        self.assertFalse(
            supported_reply(
                "I took a bite.",
                None,
                evidence={"operation": "cancel", "status": "cancel"},
            )
        )
        self.assertTrue(hypothetical_only("I can imagine tasting the pear."))
        self.assertFalse(hypothetical_only("I tasted it. I can imagine the orchard."))

    def test_taste_requires_consumption_and_recall_distinguishes_a_second_serving(self):
        from embodied_evidence import assess
        from embodied_policy import DIRECTORY

        if not (DIRECTORY / "nli" / "model_quint8_avx2.onnx").is_file():
            self.skipTest("Evidence model unavailable")
        eaten = dict(
            operation="eat",
            item="pear",
            result="ate",
            consumed=True,
            bites_before=0,
            bites_after=1,
        )
        self.assertIs(assess("That pear was absolutely delicious.", eaten, True), True)
        self.assertIs(assess("That was good.", eaten, True), True)
        self.assertIsNot(assess("That would be good.", eaten, True), True)
        self.assertIsNot(assess("Your coat looks good.", eaten, True), True)
        self.assertIsNot(
            assess("That apple was absolutely delicious.", eaten, True), True
        )
        self.assertIsNot(
            assess(
                "That pear was absolutely delicious.",
                dict(item="pear", result="unseen", consumed=False),
                False,
            ),
            True,
        )
        prior = dict(operation="meal recall", item="pear", witnessed=True)
        self.assertIs(
            assess(
                "I ate some of the pear earlier, but I didn't take another bite this turn.",
                prior,
                True,
            ),
            True,
        )
        self.assertIsNot(assess("I just took another bite.", prior, True), True)

    def test_a_nearby_object_does_not_turn_a_factual_answer_into_an_action_claim(self):
        from embodied_actions import supported_reply
        from embodied_policy import DIRECTORY

        if not (DIRECTORY / "nli" / "model_quint8_avx2.onnx").is_file():
            self.skipTest("Evidence model unavailable")
        for words in (
            "Seven plus four is 11.",
            "I'm Cardinal.",
            "I might move that lamp tomorrow.",
        ):
            with self.subTest(words=words):
                self.assertTrue(supported_reply(words, None, evidence={}))
        for words in ("I just moved the lamp.", "I ate that pear."):
            with self.subTest(words=words):
                self.assertFalse(supported_reply(words, None, evidence={}))

    def test_same_utterance_can_change_social_polarity_with_context(self):
        from cardinal_regulation import semantic_appraisal
        from cardinal_social_pragmatics import weights

        if weights() is None:
            self.skipTest("Contextual listener unavailable")
        line = "That was brilliant."
        praise = semantic_appraisal(
            line,
            addressed=True,
            context="You patched the hull and saved all our supplies.",
        )
        reproach = semantic_appraisal(
            line, addressed=True, context="You sank my barge by pulling out the plug."
        )
        self.assertGreater(float(praise[0] - praise[2]), 0.20)
        self.assertGreater(float(reproach[2] - reproach[0]), 0.20)

    def test_idle_actions_respect_a_specific_shared_target(self):
        bridge = MinecraftBridge.__new__(MinecraftBridge)
        target = lambda k, t: {
            "kind": k,
            "name": "lamp" if k == "block" else "cow",
            "handle": t,
        }
        a = target("block", "b:world:3:72:5:lamp")
        b = target("block", "b:world:3:72:6:lamp")
        animal = target("entity", "e:neighbor")
        frame = {"tick": 100, "opportunities": [a, b, animal]}
        bridge.food_focus = {}
        bridge.shared_attention = {a["handle"]: 110, animal["handle"]: 112}
        self.assertEqual(bridge.autonomous_opportunities(frame), [b])
        self.assertEqual(
            bridge.autonomous_opportunities({**frame, "tick": 113}), [a, b, animal]
        )
        bridge.food_focus = {"Jules": {"position": [3, 72, 6], "until": 150}}
        self.assertEqual(
            bridge.autonomous_opportunities({**frame, "tick": 113}), [a, animal]
        )
        counter = target("block", "b:world:5:71:6:oak_planks")
        outside = target("block", "b:world:6:71:6:oak_planks")
        self.assertEqual(
            bridge.autonomous_opportunities(
                {"tick": 113, "opportunities": [counter, outside]}
            ),
            [outside],
        )
        bridge.food_focus = {}
        bridge.shared_attention = {b["handle"]: 117}
        self.assertEqual(
            bridge.autonomous_opportunities(
                {"tick": 115, "opportunities": [counter, outside]}
            ),
            [outside],
        )
        self.assertEqual(
            bridge.autonomous_opportunities(
                {"tick": 118, "opportunities": [counter, outside]}
            ),
            [counter, outside],
        )

    def test_context_attention_preserves_numbers_on_native_and_scene_on_portable(self):
        from cardinal_world import checkpoint_request, native_messages
        from cardinal_regulation import AXES, regulating
        from embodied_policy import context_independence

        frame = dict(
            body_type="player",
            place="room",
            neuro={"regulation": dict.fromkeys(AXES, 0.2)},
        )
        line = "What is three plus four?"
        batch, control = speech_context(Resident(), frame, line, "Jo", lambda _: 25)
        self.assertTrue(control["compact_native"])
        with regulating(frame):
            payload = json.loads(
                checkpoint_request(batch, 20, False, social=control).data
            )
        self.assertEqual(payload["messages"], [{"role": "user", "content": line}])
        self.assertEqual(
            payload["metadata"]["resident_brain"], frame["neuro"]["regulation"]
        )
        self.assertIn("Internal measurements", batch[0]["content"])
        for dependent in (
            "What did I tell you my number was?",
            "What do you see on the table?",
            "How are you?",
        ):
            self.assertLess(context_independence(dependent), 0.88)
        _, action = speech_context(
            Resident(), frame, line, "Jo", lambda _: 25, evidence={"confirmed": False}
        )
        self.assertEqual(native_messages(batch, action), batch)

    def test_private_associations_reference_real_episodes_without_creating_new_ones(
        self,
    ):
        from cardinal_imagination import associate

        resident = Resident()
        resident.remember("A visitor rang a bell in the music room.", 0.9)
        resident.remember("Water was running down the courtyard wall.", 0.6)
        prior = [dict(entry) for entry in resident.memory]
        candidate = associate(
            {"place": "music room", "objects": [{"kind": "bell"}]}, resident.memory
        )
        self.assertEqual(candidate["recalled_fragments"][0], prior[-2]["text"])
        self.assertLessEqual(len(candidate["recalled_fragments"]), 2)
        self.assertTrue(
            all(
                s in [entry["text"] for entry in prior]
                for s in candidate["recalled_fragments"]
            )
        )
        self.assertEqual(resident.memory, prior)

    def test_imagined_branches_are_private_and_only_observation_teaches_the_resident(
        self,
    ):
        from cardinal_imagination import MotorImagination

        prior = {"gram": torch.eye(6), "rhs": torch.zeros(6)}
        model = MotorImagination(prior)
        brain = Connectome()
        brain.imagination = model
        initial = brain.rates.clone()
        gram = model.gram.clone()
        self.assertEqual(
            len(model.forecast(("rest", "explore", "approach"), 0.0, False)), 3
        )
        self.assertTrue(torch.equal(model.gram, gram))
        self.assertTrue(torch.equal(brain.rates, initial))
        frame = {"tick": 100, "position": [0.0, 0.0, 0.0], "pose": {"speed": 0.0}}
        brain.predict_motion("session", frame, "rest")
        observed = brain.predict_motion(
            "session", {**frame, "tick": 112, "position": [2.0, 0.0, 0.0]}, "rest"
        )
        self.assertTrue(observed["last_observation"]["surprise_spike"])
        self.assertEqual(observed["observed_transitions"], 1)
        self.assertGreater(
            float(brain.rates[torch.cat(brain.graph.inputs["startle"])].max()), 0.0
        )
        restored = Connectome()
        restored.restore(brain.save_dynamic())
        self.assertTrue(torch.equal(restored.imagination.weight, model.weight))
        self.assertIsNone(restored.imagination.latest)
        brain.predict_motion(
            "new", dict(frame, tick=1, position=[3000.0, 50.0, 520.0]), "explore"
        )
        self.assertEqual(model.samples, 1)

    def test_action_learning_only_uses_physical_outcomes_and_specific_equipment(self):
        from embodied_motivation import motor_key, choose_behavior

        brain = Connectome()
        target = {"kind": "entity", "name": "sheep", "handle": "entity1"}
        key = motor_key(target, "book")
        self.assertIsNone(brain.action_result(False, "no_target", key)["learned"])
        self.assertEqual(brain.motor_experience.probability(key), 0.5)
        for _ in range(4):
            brain.action_result(False, "no_change", key)
        learned = brain.motor_experience.probability(key)
        self.assertLess(learned, 0.25)
        other = Connectome()
        other.restore(brain.save_dynamic())
        self.assertEqual(other.motor_experience.probability(key), learned)
        self.assertEqual(
            other.motor_experience.probability(motor_key(target, "shears")), 0.5
        )
        self.assertEqual(Connectome().motor_experience.probability(key), 0.5)
        state = {"emotions": {"anger": 0.8}, "regulation": {"nociception": 0.1}}
        _, tracked = choose_behavior(
            state, "retreat", [target], experience=other.motor_experience, held="book"
        )
        _, naive = choose_behavior(state, "retreat", [target])
        self.assertLess(tracked["options"][1]["score"], naive["options"][1]["score"])
        self.assertEqual(tracked["options"][0], naive["options"][0])
        brain.action_result(True, "done", key)
        self.assertGreater(brain.motor_experience.probability(key), learned)

    def test_hearing_speaking_and_intending_update_the_persisted_circuit(self):
        brain = Connectome()
        initial = brain.save_dynamic()
        for label in ("heard", "speech", "intention"):
            before = brain.rates.clone()
            result = brain.language_event((0.7, 0.2, 0.3), label)
            self.assertGreater(
                torch.count_nonzero(
                    brain.fly_rates - before[: brain.graph.fly_count]
                ).item(),
                0,
            )
            self.assertGreater(
                torch.count_nonzero(
                    brain.human_rates - before[brain.graph.fly_count :]
                ).item(),
                0,
            )
            self.assertEqual(result["source"], label)
            self.assertGreater(result["peak_input"], 0.0)
        self.assertGreater(brain.action_result(True)["peak_input"], 0.0)
        self.assertGreater(brain.action_result(False)["peak_input"], 0.0)
        other = Connectome()
        other.restore(brain.save_dynamic())
        self.assertTrue(torch.equal(other.rates, brain.rates))
        self.assertEqual(other.language_counts, dict(heard=1, speech=1, intention=1))
        self.assertEqual(other.last_language["source"], "intention")
        self.assertEqual(other.last_heard, brain.last_heard)
        self.assertAlmostEqual(other.last_heard["input"]["reward"], 0.7, places=5)
        other.restore(initial)
        self.assertFalse(any(other.language_counts.values()))
        self.assertFalse(other.last_heard)

    def test_local_impulse_is_idempotent_and_cannot_spill_into_another_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = MinecraftBridge(
                Path(tmp) / "state.pt",
                threading.Lock(),
                Path(tmp) / "key",
                generate=lambda *_: "",
            )
            try:
                session = str(uuid.uuid4())
                bridge.session = session
                bridge.frame = {"tick": 10}
                bridge.seen_at = time.monotonic()
                circuit = bridge.connectome
                event = dict(
                    id=str(uuid.uuid4()),
                    session=session,
                    atlas=circuit.graph.meta["version"],
                    indices=[0, 0],
                    strength=0.4,
                )
                first = bridge.neural_impulse(event)
                self.assertFalse(first["duplicate"])
                self.assertEqual(first["targeted"], 1)
                self.assertTrue(bridge.neural_impulse(event)["duplicate"])
                self.assertAlmostEqual(float(circuit.rates[0]), 0.4)
                self.assertEqual(torch.count_nonzero(circuit.rates).item(), 1)
                with self.assertRaises(ValueError):
                    bridge.neural_impulse(
                        {**event, "id": str(uuid.uuid4()), "session": str(uuid.uuid4())}
                    )
                with self.assertRaises(ValueError):
                    bridge.neural_impulse(
                        {
                            **event,
                            "id": str(uuid.uuid4()),
                            "indices": [circuit.graph.size],
                        }
                    )
                self.assertAlmostEqual(float(circuit.rates[0]), 0.4)
                bridge.neural_impulse(
                    {**event, "id": str(uuid.uuid4()), "strength": -0.5}
                )
                self.assertAlmostEqual(float(circuit.rates[0]), 0.2)
            finally:
                bridge.close()
                bridge.worker.join(5)

    def test_pulse_with_no_body_checks_the_atlas_and_connection_at_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = MinecraftBridge(
                Path(tmp) / "state.pt",
                threading.Lock(),
                Path(tmp) / "key",
                generate=lambda *_: "",
            )
            try:
                brain = bridge.connectome
                event = dict(
                    id=str(uuid.uuid4()),
                    offline=True,
                    session=None,
                    atlas=brain.graph.meta["version"],
                    indices=[0],
                    strength=0.4,
                )
                with self.assertRaises(ValueError):
                    bridge.neural_impulse({**event, "atlas": "other"})
                with self.assertRaises(ValueError):
                    bridge.neural_impulse(
                        {key: v for key, v in event.items() if key != "session"}
                    )
                self.assertAlmostEqual(float(brain.rates[0]), 0)
                accepted = bridge.neural_impulse(event)
                self.assertEqual(accepted["step"], brain.steps)
                self.assertIsNone(accepted["tick"])
                self.assertTrue(bridge.neural_impulse(event)["duplicate"])
                self.assertAlmostEqual(float(brain.rates[0]), 0.4)
                bridge.frame = {"tick": 10}
                bridge.session = str(uuid.uuid4())
                bridge.seen_at = time.monotonic()
                with self.assertRaises(ValueError):
                    bridge.neural_impulse(event)
                bound = {**event, "id": str(uuid.uuid4()), "session": bridge.session}
                with self.assertRaises(ValueError):
                    bridge.neural_impulse(bound)
                bridge.seen_at -= 60
                with self.assertRaises(ValueError):
                    bridge.neural_impulse({**bound, "offline": False})
                with self.assertRaises(ValueError):
                    bridge.neural_impulse(event)
                self.assertAlmostEqual(float(brain.rates[0]), 0.4)
                self.assertIsNone(bridge.neural_impulse(bound)["tick"])
                self.assertAlmostEqual(float(brain.rates[0]), 0.64)
            finally:
                bridge.close()
                bridge.worker.join(5)

    def test_manager_preserves_the_offline_pulse_target_and_retry_id(self):
        from email.message import Message
        from types import SimpleNamespace
        import cardinal_manager as manager

        payload = dict(
            id=str(uuid.uuid4()), session=None, offline=True, index=0, strength=0.4
        )
        body = json.dumps(payload).encode()
        headers = Message()
        for field, value in {
            "Host": "127.0.0.1:8085",
            "Origin": manager.BASE,
            "X-Cardinal-Desktop": "desktop-test",
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
        }.items():
            headers[field] = value
        answers = []
        handler = SimpleNamespace(
            path="/stimulate",
            server=SimpleNamespace(key="desktop-test"),
            headers=headers,
            rfile=io.BytesIO(body),
            send=lambda code, data: answers.append((code, data)),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(manager, "LAB", Path(tmp)),
        ):
            (Path(tmp) / "bridge.key").write_text("test-bridge", encoding="utf8")
            with (
                patch.object(
                    manager, "local_json", return_value={"version": "atlas-test"}
                ) as lookup,
                patch.object(
                    manager,
                    "urlopen",
                    return_value=io.BytesIO(b'{"step":1,"tick":null}'),
                ) as deliver,
            ):
                manager.Handler.do_POST(handler)
        self.assertEqual(answers, [(200, {"step": 1, "tick": None})])
        lookup.assert_called_once_with(8084, "brain/atlas")
        request = deliver.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8084/brain/impulse")
        self.assertEqual(request.get_header("X-cardinal-bridge"), "test-bridge")
        self.assertEqual(
            json.loads(request.data),
            dict(
                id=payload["id"],
                session=None,
                offline=True,
                atlas="atlas-test",
                indices=[0],
                strength=0.4,
            ),
        )

    def test_central_pain_reaches_motor_control_with_a_quiet_peripheral_input(self):
        from cardinal_regulation import voluntary_action_ready, validate

        brain = Connectome()
        targets = torch.cat(brain.graph.inputs["fast_injury"])
        brain.apply_impulse(targets, 1.0)
        self.assertEqual(brain.pathways["fast_injury"]["input"], 0.0)
        self.assertGreater(brain.regulation["nociception"], 0.65)
        self.assertFalse(voluntary_action_ready(brain.readout()))
        legacy = {k: 0.0 for k in ("valence", "arousal", "affiliation", "exploration")}
        from cardinal_regulation import AXES

        self.assertEqual(validate(legacy), (0.0,) * len(AXES))

    def test_executive_walk_survives_first_half_block_and_yields_to_an_explicit_stop(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.pt"
            Resident().save(state)
            bridge = MinecraftBridge(
                state, threading.Lock(), Path(tmp) / "key", generate=lambda *_: ""
            )
            self.addCleanup(bridge.close)
            frame = dict(
                session=str(uuid.uuid4()),
                place="plains",
                day=True,
                rain=False,
                mara=False,
                players=0,
                health=20,
                body_type="player",
                x=3,
                y=64,
                z=3,
            )

            # Recreate the two observed brain selections. The integration under test consumes
            # real movement frames and must preserve both the accepted action and its deadline.
            def executive(neuro, proposal, source, *args):
                if source not in ("activity planner", "exploration after rest"):
                    return None
                return dict(
                    choice="explore"
                    if source == "exploration after rest"
                    else "observe",
                    proposal=proposal,
                )

            with (
                patch("cardinal_regulation.executive_motion", side_effect=executive),
                patch.object(bridge, "enqueue"),
            ):
                bridge.accept_frame({**frame, "tick": 1000})
                bridge.plan = dict(action="observe", tick=1000)
                first = bridge.accept_frame({**frame, "tick": 1362})["motor"]
                self.assertEqual(
                    (first["action"], first["source"]), ("explore", "hybrid executive")
                )
                for tick in (1374, 1410, 1458):
                    motor = bridge.accept_frame({**frame, "x": 4, "tick": tick})[
                        "motor"
                    ]
                    self.assertEqual(
                        (motor["action"], motor["until"]), ("explore", 1462)
                    )
                    self.assertEqual(motor["executive"]["choice"], "observe")
                expired = bridge.accept_frame({**frame, "x": 4, "tick": 1470})["motor"]
                self.assertEqual(expired["action"], "observe")
                bridge.accept_frame({**frame, "x": 4, "tick": 1840})
                bridge.stay_until = 1950
                stopped = bridge.accept_frame({**frame, "x": 4, "tick": 1852})["motor"]
                self.assertEqual(
                    (stopped["action"], stopped["source"]),
                    ("rest", "heard stop request"),
                )

    def test_neural_sensations_reach_ordinary_speech_on_an_unrelated_question(self):
        circuit = Connectome()
        circuit.apply_impulse(torch.cat(circuit.graph.inputs["fast_injury"]), 0.95)
        resident = Resident()
        prompt, _ = speech_context(
            resident,
            dict(body_type="player", place="hall", neuro=circuit.readout()),
            "Should I move the lamp?",
            "Jo",
            lambda _: 25,
        )
        self.assertIn('"most_salient":"pain"', prompt[0]["content"])
        self.assertEqual(resident.brain.injury.signal, 0.0)
        self.assertEqual(prompt[-1]["content"], "Should I move the lamp?")

    def test_every_reported_emotion_has_a_distinct_native_hidden_direction(self):
        from types import SimpleNamespace
        from cardinal_regulation import AXES, decoder_direction
        from unittest.mock import Mock

        ids = {}

        def encode(s):
            return [ids.setdefault(s, len(ids))]

        embeddings = torch.randn(256, 64, generator=torch.Generator().manual_seed(587))
        model = SimpleNamespace(tokenizer=SimpleNamespace(encode=encode), lex=Mock())
        model.lex.read.side_effect = lambda _, selected: embeddings[selected]
        zero = dict.fromkeys(AXES, 0.0)
        effects = []
        for key in AXES:
            effect = decoder_direction(model, {**zero, key: 1.0}) - decoder_direction(
                model, zero
            )
            self.assertGreater(effect.norm(), 0.0)
            effects.append(effect)
        self.assertEqual(
            torch.linalg.matrix_rank(torch.stack(effects)).item(), len(AXES)
        )
        for drive in ("thirst", "sexual_desire"):
            neutral = decoder_direction(model, {**zero, "felt_needs": {drive: 0.0}})
            strong = decoder_direction(model, {**zero, "felt_needs": {drive: 1.0}})
            halfway = decoder_direction(model, {**zero, "felt_needs": {drive: 0.5}})
            self.assertTrue(torch.equal(neutral, decoder_direction(model, zero)))
            self.assertGreater(float((strong - neutral).norm()), 0.04)
            torch.testing.assert_close(halfway - neutral, (strong - neutral) * 0.5)
        self.assertEqual(torch.linalg.matrix_rank(model.felt_drive_axes).item(), 2)
        circuit = Connectome()
        for emotion in circuit.emotions:
            key = "irritability" if emotion == "anger" else emotion
            self.assertEqual(circuit.regulation[key], circuit.emotions[emotion])

    def test_all_public_speech_routes_use_the_supplied_decoder(self):
        outputs = []

        def generate(messages, budget):
            word = "Utt" + uuid.uuid4().hex + "."
            outputs.append((word, messages))
            return word

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.pt"
            Resident().save(state)
            bridge = MinecraftBridge(
                state,
                threading.Lock(),
                Path(tmp) / "key",
                generate=generate,
                action_model=lambda _: "OK",
            )
            who = "Jo"
            session = str(uuid.uuid4())
            try:
                bridge.session = session
                bridge.seen_at = time.monotonic()
                bridge.frame = dict(
                    body_type="player",
                    place="hall",
                    position=[0, 0, 0],
                    tick=100,
                    food=20,
                    table_action={},
                    pose={},
                    neuro=bridge.connectome.readout(),
                )
                cases = (
                    ("chat", "chat", "Do you have feet?"),
                    ("chat", "appetite", "Are you hungry?"),
                    ("chat", "stop", "Wait for me."),
                    ("chat", "chat", "What's in front of you?"),
                    ("ambient", "chat", "A visitor has arrived."),
                    ("injury", "chat", "An impact just happened."),
                )
                for kind, op, question in cases:
                    bridge.seen_at = time.monotonic()
                    with (
                        patch("cardinal_minecraft.decide", return_value=(op, "")),
                        patch("cardinal_minecraft.supported_reply", return_value=True),
                    ):
                        answer = bridge.generate_reply(
                            session, question, who, kind, time.monotonic()
                        )
                    self.assertEqual(answer, outputs[-1][0])
                    event = bridge.snapshot()["events"][-1]
                    self.assertEqual(event["speech_source"], "checkpoint")
                    self.assertEqual(
                        event["speech_receipt"]["sha256"],
                        hashlib.sha256(answer.encode()).hexdigest(),
                    )
                    self.assertEqual(event["feedback"]["source"], "speech")
                    self.assertFalse(
                        event["perceptual_choice"] or event["embodied_choice"]
                    )
                    submitted = outputs[-1][1][-1]["content"]
                    self.assertEqual(
                        question,
                        submitted
                        if kind == "chat"
                        else json.loads(submitted)["world_event"],
                    )
                self.assertEqual(len(outputs), len(cases))
                bridge.seen_at = time.monotonic()
                with (
                    patch("cardinal_minecraft.decide", return_value=("appetite", "")),
                    patch("cardinal_minecraft.supported_reply", return_value=False),
                ):
                    prior = len(bridge.out)
                    with self.assertRaisesRegex(ValueError, "recorded state"):
                        bridge.generate_reply(
                            session, "Are you full?", who, "chat", time.monotonic()
                        )
                    self.assertEqual(len(bridge.out), prior)
            finally:
                bridge.close()
                bridge.worker.join(5)

    def test_portable_endpoint_retries_when_the_first_budget_has_no_visible_reply(self):
        cut = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": "", "reasoning_content": "private"},
                }
            ]
        }
        done = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": "I like the color."}}
            ]
        }
        with patch(
            "embodied_actions.urllib.request.urlopen",
            side_effect=[io.BytesIO(json.dumps(row).encode()) for row in (cut, done)],
        ) as post:
            model = ResidentEndpoint(
                "different-checkpoint", "http://127.0.0.1:8181/v1", "Cedar"
            )
            self.assertEqual(
                model.generate([{"role": "user", "content": "What do you think?"}], 20),
                "I like the color.",
            )
            self.assertGreater(
                json.loads(post.call_args_list[1].args[0].data)["max_tokens"], 20
            )
            self.assertNotIn(
                "chat_template_kwargs", json.loads(post.call_args_list[0].args[0].data)
            )
        with patch(
            "embodied_actions.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(done).encode()),
        ) as post:
            model = ResidentEndpoint(
                "replacement", "http://localhost:8181/v1", "Cedar", direct_chat=True
            )
            request = [{"role": "user", "content": "What do you think?"}]
            self.assertEqual(model.generate(request), "I like the color.")
            wire = json.loads(post.call_args.args[0].data)
            self.assertEqual(wire["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(wire["messages"], request)

    def test_model_swap_preserves_the_sensory_packet_and_does_not_choose_a_tone(self):
        from cardinal_regulation import AXES, regulating

        state = dict.fromkeys(AXES, 0.0)
        state.update(nociception=0.63, fear=0.55, irritability=0.47)
        resident = Resident()
        endpoint = ResidentEndpoint("other", "http://localhost:1/v1", "Cedar")
        frame = {
            "place": "hall",
            "body_type": "player",
            "neuro": {"regulation": state},
            "surroundings": ["Cardinal painted the wall."],
        }
        messages = []
        for line in (
            "How are you?",
            "Can you count to three?",
            "I'm not in the mood to talk.",
        ):
            batch, settings = speech_context(
                resident,
                frame,
                line,
                "Jo",
                endpoint.measure,
                name=endpoint.name,
                context_limit=endpoint.context_window,
            )
            self.assertEqual(batch[-1]["content"], line)
            messages.append(batch)
        self.assertTrue(all(batch[0] == messages[0][0] for batch in messages))
        result = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "From the replacement."},
                }
            ]
        }
        with (
            regulating(frame),
            patch(
                "embodied_actions.urllib.request.urlopen",
                return_value=io.BytesIO(json.dumps(result).encode()),
            ) as post,
        ):
            self.assertEqual(
                "".join(endpoint.speech(messages[0], 32, social=settings)),
                "From the replacement.",
            )
            payload = json.loads(post.call_args.args[0].data)
        self.assertEqual(payload["model"], "other")
        self.assertEqual(payload["messages"], messages[0])
        self.assertEqual(
            payload["messages"][0]["content"].count("Internal measurements"), 1
        )
        self.assertIn("Cardinal painted the wall.", payload["messages"][0]["content"])

    def test_regeneration_changes_sampling_without_inserting_advice(self):
        seen = []
        drafts = iter(("I keep looking at that wall.", "The room feels familiar."))

        def stream(messages, budget, *, social):
            seen.append((messages, social["seed"]))
            yield next(drafts)

        prompt = [
            {"role": "system", "content": "First-person observations."},
            {"role": "user", "content": "How are you?"},
        ]
        answer = "".join(
            free_speech(
                stream,
                prompt,
                50,
                {
                    "seed": 8,
                    "recent": ["I keep looking at that wall."],
                    "allow_repeat": False,
                },
            )
        )
        self.assertEqual(answer, "The room feels familiar.")
        self.assertEqual([m for m, _ in seen], [prompt, prompt])
        self.assertNotEqual(seen[0][1], seen[1][1])

    def test_busy_idle_planner_leaves_the_chat_worker_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "resident.pt"
            Resident().save(state)
            bridge = MinecraftBridge(
                state,
                threading.Lock(),
                Path(tmp) / "key",
                generate=lambda *_: "",
                endpoint=object(),
            )
            planning, release, chat = (
                threading.Event(),
                threading.Event(),
                threading.Event(),
            )

            def act(session, frame, text, who, kind, *args, **kwargs):
                if kind == "plan":
                    planning.set()
                    release.wait(5)
                else:
                    chat.set()

            try:
                session = str(uuid.uuid4())
                bridge.session = session
                bridge.frame = {"tick": 1}
                bridge.seen_at = time.monotonic()
                with patch.object(bridge, "speak_stream", side_effect=act):
                    bridge.enqueue(session, "plan", "pick an idle action")
                    self.assertTrue(planning.wait(3))
                    bridge.enqueue(session, "chat", "hello", "visitor")
                    self.assertTrue(chat.wait(3))
            finally:
                release.set()
                bridge.close()
                bridge.worker.join(5)

    def test_food_deixis_requires_an_observed_speaker_reference(self):
        frame = dict(
            tick=68,
            objects=[
                dict(kind="cake", position=[1, 2, 3], bites=2),
                dict(kind="cake", position=[4, 5, 6], bites=0),
            ],
        )
        targets = food_targets(frame, None, None)
        self.assertEqual(resolve_target("cake", targets), "")
        pointing = food_targets(frame, {"kind": "cake", "position": [4, 5, 6]}, None)
        self.assertEqual(pointing[resolve_target("cake", pointing)].position, (4, 5, 6))
        receipt = dict(
            request=18,
            used=True,
            state="ate",
            position=[1, 2, 3],
            bites_before=1,
            bites_after=2,
            stat_delta=1,
            session="a",
            speaker="visitor",
            tick=64,
            name="cake",
        )
        self.assertTrue(
            witnessed_meal(receipt, "a", frame, "visitor", [1, 2, 3], "cake")
        )
        self.assertFalse(
            witnessed_meal(receipt, "b", frame, "visitor", [1, 2, 3], "cake")
        )
        self.assertFalse(
            witnessed_meal(receipt, "a", frame, "stranger", [1, 2, 3], "cake")
        )
        self.assertFalse(
            witnessed_meal(receipt, "a", frame, "visitor", [4, 5, 6], "cake")
        )
        self.assertFalse(verified_bite({**receipt, "stat_delta": 0}))
        self.assertFalse(
            verified_item(
                dict(
                    verb="eatheld",
                    state="done",
                    detail="bread",
                    request=7,
                    count_before=3,
                    count_after=3,
                    stat_delta=1,
                )
            )
        )
        self.assertFalse(
            verified_bite(dict(state="ate", bites_before=0, bites_after=0))
        )
        self.assertTrue(verified_bite({**receipt, "bites_before": 6, "bites_after": 7}))
        self.assertEqual(scene_observations(dict(food=8), "Jo")["food"], 8)

    def test_observed_cake_and_nutrition_reach_pytorch(self):
        a, b = Resident(), Resident()
        a.brain.sense(
            game_senses(a, dict(food=14, objects=[dict(kind="cake")], meal_relief=0.75))
        )
        b.brain.sense(game_senses(b, dict(food=20, objects=[])))
        for group in ("objects", "hunger", "relief"):
            self.assertGreater(a.brain.population(group), b.brain.population(group))
        self.assertEqual(visual_request("What music do you like?"), "")

    def test_pointing_clause_preserves_the_requested_action_and_its_actor(self):
        from embodied_policy import DIRECTORY

        if not (DIRECTORY / "readout.safetensors").is_file():
            self.skipTest("Embodied action weights are unavailable")
        target = Target("b1", "cake", "pointed", (40, 73, 42))
        objects = {target.handle: target}
        for utterance, expected in (
            ("Could you have a slice of the cake I am pointing at?", "consume"),
            ("Can you see the food I am pointing at?", "inspect"),
            ("Can I eat the cake?", "chat"),
            ("Do not try the biscuit I pointed to", "cancel"),
            ("What model are you?", "chat"),
            ("What do your feet touch when you walk?", "chat"),
            ("Is this a game to you, or is this where you live?", "chat"),
            ("Do you recognize me?", "chat"),
            ("Can you see me?", "chat"),
            ("I see them", "chat"),
        ):
            with self.subTest(utterance=utterance):
                self.assertEqual(
                    decide(utterance, objects, {}, lambda _: None)[0], expected
                )

    def test_decoder_contrast_uses_observed_evidence_on_plausible_tokens(self):
        from cardinal_serve import observation_logits

        observed = torch.tensor([4.0, 3.0, 2.0, -20.0])
        baseline = torch.tensor([5.0, 0.0, 2.0, -100.0])
        unchanged = observation_logits(observed, observed + 2)
        revised = observation_logits(observed, baseline)
        self.assertTrue(torch.allclose(unchanged, observed))
        self.assertGreater(
            float(revised[1] - revised[0]), float(observed[1] - observed[0])
        )
        self.assertEqual(float(revised[-1]), float(observed[-1]))

    def test_game_verbs_preserve_ordinary_conversation_and_quantities(self):
        self.assertEqual(
            native_hand("take", "apple 1"), dict(verb="take", arg="apple", count=1)
        )
        self.assertEqual(
            native_hand("open", "door"), dict(verb="use", arg="door", op="open")
        )
        self.assertEqual(native_hand("swing", ""), dict(verb="swing"))
        objects = {"b1": Target("b1", "pear", "pointed", (1, 2, 3))}
        with (
            patch("embodied_policy.predict_act", return_value=("consume", 0.98)),
            patch(
                "embodied_policy.motor_candidate", return_value=(0.99, "consume", 0.97)
            ),
        ):
            self.assertEqual(
                decide("Arbitrary utterance", objects, {}, lambda _: None),
                ("consume", "b1"),
            )
        with (
            patch("embodied_policy.predict_act", return_value=("chat", 0.98)),
            patch(
                "embodied_policy.motor_candidate", return_value=(0.01, "consume", 0.97)
            ),
        ):
            self.assertEqual(
                decide("Arbitrary utterance", objects, {}, lambda _: None), ("chat", "")
            )
        with (
            patch("embodied_policy.predict_act", return_value=("consume", 0.98)),
            patch(
                "embodied_policy.motor_candidate", return_value=(0.01, "consume", 0.97)
            ),
        ):
            self.assertEqual(
                decide("Arbitrary utterance", objects, {}, lambda _: None), ("chat", "")
            )

    @unittest.skipUnless(WEIGHTS.is_file(), "Cardinal-M resident readout unavailable")
    def test_fused_embedding_readout_supplies_a_movement_request(self):
        text = "Come on over to my side"
        self.assertGreater(predict(text)[1], 0.85)
        self.assertEqual(walk_intent(text), "approach")
        with patch("cardinal_minecraft.learned_intent", return_value="talk"):
            self.assertEqual(walk_intent(text), "")
        self.assertEqual(walk_intent("I see them"), "")

    def test_estate_landmark_requires_a_local_movement_request(self):
        self.assertEqual(landmark("The hall looks nice", [16504.5, 57, 16412.5]), "")
        self.assertEqual(landmark("Take me to the hall", [0, 60, 0]), "")
        if landmark("Walk into the hall", [16504.5, 57, 16412.5]) == "hall":
            route = waypoint("hall", [16504.5, 57, 16412.5])
            self.assertEqual(route["goal"][1], 64)
            self.assertLess(abs(route["step"][1] - 57), 3)

    def test_visual_reports_use_the_actual_speaker(self):
        avatar = lambda name: dict(
            name=name, detail="clear", distance=7, gear={}, skin={}
        )
        frame = dict(
            body_type="player",
            avatars=[avatar("Jo"), avatar("Eli")],
            recognition=[{}, {}],
            underfoot="sand",
        )
        for statement in (
            "I see them",
            "I see what you mean",
            "I see your eyes",
            "See you later",
            "My shirt is red",
            "I see my doctor tomorrow",
        ):
            self.assertEqual(visual_request(statement), "")
        for name, other in (("Jo", "Eli"), ("Eli", "Jo")):
            scene = scene_observations(frame, name)
            listener = next(p for p in scene["in_sight"] if p["is_listener"])
            self.assertEqual(listener["name"], name)
            self.assertEqual(listener["distance"], 7)
            self.assertTrue(
                any(
                    p["name"] == other and not p["is_listener"]
                    for p in scene["in_sight"]
                )
            )
        self.assertTrue(denies_player_body("I dont got no skin."))
        old = "I can see Jo about 7 blocks away."
        resident = Resident()
        resident.dialogue = [("Jo", "I see them"), ("You", old)]
        prompt, _ = speech_context(resident, frame, "Okay then", "Jo", lambda _: 40)
        self.assertNotIn(old, str(prompt))

    def test_skin_tracks_wet_cold_and_collision(self):
        c = Connectome()
        sample = dict(
            tick=0, pose=dict(head_yaw=0.0), light=0, biome_heat=0.9, wet=False
        )
        self.assertEqual(
            c.frame("skin", sample)["skin"], dict(cold=0.0, wet=0.0, contact=0.0)
        )
        for tick in range(4, 85, 4):
            response = c.frame(
                "skin", {**sample, "tick": tick, "biome_heat": 0.0, "wet": True}
            )
        self.assertGreater(response["skin"]["wet"], 0.8)
        self.assertGreater(response["skin"]["cold"], 0.3)
        c.touch = 0.8
        response = c.frame("skin", {**sample, "tick": 88})
        self.assertGreater(response["skin"]["contact"], 0.25)

    def test_walk_feedback_requires_observed_progress(self):
        self.assertEqual(walk_intent("Cardinal, come here!"), "approach")
        self.assertEqual(walk_intent("you cant walk?"), "status")
        self.assertEqual(walk_intent("please stay here"), "stop")
        message, _ = speech_context(
            Resident(),
            {},
            "Coming?",
            "Jo",
            lambda _: 30,
            evidence={"navigation": "blocked", "measured_progress": 0.0},
        )
        self.assertIn('"navigation":"blocked"', message[0]["content"])
        self.assertEqual(message[-1]["content"], "Coming?")

    def test_leg_feedback_reaches_cortex_and_effort_and_restores(self):
        c = Connectome()
        silent = Connectome()
        leg = dict(
            grounded=True,
            striding=True,
            phase=1.5,
            landing=0.0,
            footfalls=3,
            vertical=0.0,
        )
        for tick in range(0, 36, 4):
            frame = dict(
                tick=tick,
                body_type="player",
                pose=dict(head_yaw=0, speed=0.12),
                light=0,
                legs=leg,
            )
            seen = c.frame("a", frame)
            silent.frame("a", {k: v for k, v in frame.items() if k != "legs"})
        self.assertGreater(seen["legs"]["left_support"], seen["legs"]["right_support"])
        self.assertGreater(seen["legs"]["postcentral"], 0.08)
        self.assertGreater(seen["precentral"], silent.readout()["precentral"])
        first, second = Resident(), Resident()
        first.brain.sense(game_senses(first, {**frame, "neuro": seen}))
        second.brain.sense(game_senses(second, {**frame, "neuro": silent.readout()}))
        self.assertGreater(
            first.brain.population("effort"), second.brain.population("effort")
        )
        checkpoint = c.save_dynamic()
        clone = Connectome()
        clone.restore(checkpoint)
        self.assertTrue(torch.equal(clone.legs.rates, c.legs.rates))
        del checkpoint["state"]["legs.rates"]
        clone.restore(checkpoint)
        self.assertEqual(clone.legs.rates.sum(), 0)

    def test_legs_answer_and_filtered_legacy_memory(self):
        r = Resident()
        old = "I mean, I can't walk like you do. I've got no legs to take a step with."
        self.assertTrue(denies_player_body(old))
        self.assertTrue(denies_player_body("I've got no legs to take a step with."))
        r.dialogue = [("Jo", "Why?"), ("You", old)]
        frame = dict(
            body_type="player", neuro=dict(legs=dict(posture="standing", landing=0))
        )
        self.assertEqual(scene_observations(frame, "Jo")["feet"]["posture"], "standing")
        prompts, _ = speech_context(
            r, frame, "How are you feeling?", "Jo", lambda m: 100
        )
        self.assertNotIn(old, str(prompts))
        self.assertIn("standing", prompts[0]["content"])
        fiction, _ = speech_context(
            r, frame, "Write a story about a ghost with no legs.", "Jo", lambda _: 30
        )
        self.assertEqual(
            fiction[-1]["content"], "Write a story about a ghost with no legs."
        )

    def test_emotion_feedback_time_and_restart(self):
        warm, guarded = Resident(), Resident()
        for _ in range(3):
            warm.hear_social("Jo", torch.tensor([0.6, 0.0, 0.0]))
        guarded.brain.affect.receive("impact", 0.8)
        for r in (warm, guarded):
            r.brain.sense(r.world.sensors())
        self.assertGreater(
            warm.brain.population("social"), guarded.brain.population("social")
        )
        self.assertGreater(guarded.brain.distress(), warm.brain.distress())
        old = guarded.brain.affect.summary()
        guarded.brain.affect.elapse(8.0)
        self.assertLess(guarded.brain.affect.summary()["startle"], old["startle"] * 0.4)
        self.assertGreater(
            guarded.brain.affect.summary()["unease"], old["unease"] * 0.75
        )
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.pt"
            warm.save(state)
            self.assertEqual(
                warm.brain.affect.summary(), Resident.load(state).brain.affect.summary()
            )
            raw = torch.load(state, weights_only=True)
            raw["version"] = 2
            del raw["brain"]["affect.level"]
            torch.save(raw, state)
            loaded = Resident.load(state)
            self.assertEqual(
                loaded.brain.affect.summary(), Resident().brain.affect.summary()
            )
            self.assertTrue(torch.equal(loaded.brain.rates, warm.brain.rates))

    def test_each_listener_gets_their_own_real_turns(self):
        r = Resident()
        r.record_speech(
            "ExampleVisitor", "I sailed home.", "Did you go alone?", "other-checkpoint"
        )
        r.record_speech("Mara", "my secret", "I remember.", "another-model")
        r.dialogue.extend(
            [
                ("ExampleVisitor", "Hello"),
                ("You", "I'm not sure who you are."),
                ("You", "Grass under my feet."),
            ]
        )
        messages, ctrl = speech_context(
            r, {"place": "snowy plains"}, "really?", "ExampleVisitor", lambda m: 80
        )
        self.assertEqual(
            [m["role"] for m in messages], ["system", "user", "assistant", "user"]
        )
        self.assertEqual(messages[2]["content"], "Did you go alone?")
        self.assertNotIn("my secret", str(messages))
        self.assertNotIn("not sure who", str(messages))
        self.assertNotIn("I'm not sure who you are.", ctrl["recent"])

    def test_named_memories_and_rapport_belong_to_the_speaker(self):
        r = Resident()
        r.dialogue = [
            ("Jo", "I named my horse Snow Pearl."),
            ("You", "That's a lovely name."),
            ("Eli", "My horse is named Ash."),
        ]
        self.assertEqual(
            remembered_name(r, "Jo", "What did I call my horse?"), "Snow Pearl"
        )
        self.assertEqual(remembered_name(r, "Eli", "What's my horse called?"), "Ash")
        self.assertIsNone(remembered_name(r, "Jo", "What should I call my horse?"))
        self.assertIsNone(remembered_name(r, "Jo", "What did I name my boat?"))
        r.social_contact("Jo", "invitation")
        r.social_contact("Eli", "impact", 0.6)
        self.assertGreater(r.relationships["jo"]["rapport"], 0)
        self.assertLess(r.relationships["eli"]["rapport"], 0)
        rapport = r.relationships["jo"]["rapport"]
        r.hear_social("Jo", torch.zeros(3))
        self.assertEqual(r.relationships["jo"]["rapport"], rapport)

    def test_repair_occurs_before_bad_sentence_reaches_player(self):
        prompt = [
            dict(role="system", content="Cardinal is talking."),
            dict(role="user", content="Shall we meet?"),
        ]
        controls = dict(
            seed=25,
            recent=[
                "I thought you meant the house beside the lake.",
                "I can't verify that from the information available here.",
            ],
            allow_repeat=False,
        )
        attempts = iter(
            [
                "I can't verify that from the information available here.",
                "I thought you meant the house beside the lake.",
                "Sure. Where should we go?",
            ]
        )

        def generate(*args, **kwargs):
            yield from next(attempts).splitlines(True)

        retries = []
        self.assertEqual(
            "".join(free_speech(generate, prompt, 64, controls, retries.append)),
            "Sure. Where should we go?",
        )
        self.assertEqual(retries, [1, 2])
        self.assertEqual(
            "".join(
                free_speech(
                    lambda *a, **kw: iter([controls["recent"][0]]),
                    prompt,
                    64,
                    {**controls, "allow_repeat": True},
                )
            ),
            controls["recent"][0],
        )

    def test_model_history_checks_provenance_across_save_and_swap(self):
        from cardinal_dialogue import exchanges

        resident = Resident()
        resident.dialogue = [
            ("Jo", "Earlier question."),
            ("You", "Old answer without a generation record."),
        ]
        receipt = resident.record_speech(
            "Jo", "A new question.", "A new answer.", "a-swappable-model"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resident.pt"
            resident.save(path)
            loaded = Resident.load(path)
        self.assertEqual(
            exchanges(loaded, "Jo"), [("A new question.", "A new answer.")]
        )
        self.assertEqual(receipt["model"], "a-swappable-model")
        loaded.dialogue[-1] = ("You", "An altered answer.")
        self.assertEqual(exchanges(loaded, "Jo"), [])

    def test_repeat_penalty_preserves_all_opening_words(self):
        class Tokens:
            def encode(self, s):
                return [ord(c) for c in s] if s[0].islower() else [ord(s[0])]

        ctrl = dict(affect=[0.9, 0.1, 0.8, 0.1], recent=["abcd"], allow_repeat=False)
        gate = SocialLogits(Tokens(), ctrl)
        values = torch.zeros(128)
        gate.apply(values, [100], 0)
        self.assertTrue(torch.equal(values, torch.zeros_like(values)))
        for n, c in enumerate("abc", 1):
            scores = gate.apply(torch.zeros(128), [ord(c)], n)
        self.assertLess(float(scores[ord("d")]), -1.5)

    def test_observed_name_copy_starts_only_after_the_model_speaks_its_prefix(self):
        class Words:
            def encode(self, text):
                return [11, 19] if text.startswith(" ") else [13, 19]

        base = torch.zeros(32)
        base[19] = -12
        gate = SocialLogits(Words(), {"observed_names": ["polished andesite"]})
        torch.testing.assert_close(gate.apply(base.clone(), [16], 0), base)
        torch.testing.assert_close(gate.apply(base.clone(), [17], 1), base)
        supported = gate.apply(base.clone(), [11], 2).softmax(0)
        self.assertGreater(supported[19].item(), 0.74)
        self.assertLess(supported[19].item(), 0.76)

    def test_preview_shows_fresh_words_and_holds_repeated_openings(self):
        prompts = [
            dict(role="system", content="Speak."),
            dict(role="user", content="Walk with me?"),
        ]
        settings = dict(
            seed=7, recent=["I like walking along this river."], allow_repeat=False
        )
        choices = iter(
            [
                ["I like walking along", " this river."],
                ["Let's take the long", " way home."],
            ]
        )
        previews = []
        retries = []
        text = "".join(
            free_speech(
                lambda *a, **kw: iter(next(choices)),
                prompts,
                40,
                settings,
                retries.append,
                previews.append,
            )
        )
        self.assertEqual(retries, [1])
        self.assertEqual(text, "Let's take the long way home.")
        self.assertIn("Let's take the long", previews)
        self.assertNotIn("I like walking along", previews)

    def test_scope_of_stage_directions(self):
        for text in ("Could a fall hurt?", "I read that wolves bite.", '"*i hit you*"'):
            self.assertIsNone(staged_contact(text))
        r = Resident()
        old = "I don't have a verified personal identity."
        r.dialogue = [("You", old)] * 4
        self.assertIsNotNone(r.apply_contact("*i bite cardinals arm*"))
        self.assertGreater(r.brain.injury.signal, 0.4)
        r.remember("Mara put the blue cup by the gate.", 0.8)
        p = voice_messages(
            r, "Mara is nearby.", "Where did she put the blue cup?", "Visitor"
        )[-1]["content"]
        self.assertIn("blue cup by the gate", p)
        self.assertIn("bite", p)
        self.assertNotIn(old, p)

    def test_version_one_migration_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "saved.pt"
            r = Resident()
            r.save(path)
            raw = torch.load(path, weights_only=True)
            raw["version"] = 1
            del raw["brain"]["injury.traces"]
            torch.save(raw, path)
            r = Resident.load(path)
            self.assertEqual(r.brain.injury.signal, 0)
            r.brain.injury.receive(1)
            self.assertEqual(r.brain.injury.signal, 1)
            r.brain.injury.elapse(30)
            self.assertAlmostEqual(float(r.brain.injury.traces[1]), 0.225, places=5)
            r.save(path)
            self.assertTrue(
                torch.equal(
                    r.brain.injury.traces, Resident.load(path).brain.injury.traces
                )
            )

    def test_damage_while_speech_pending_and_duplicate_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            Resident().save(path)
            in_model, release = threading.Event(), threading.Event()

            def speak(messages, budget):
                in_model.set()
                release.wait(6)
                return "It's quiet here."

            bridge = MinecraftBridge(
                path, threading.Lock(), Path(tmp) / "bridge.key", generate=speak
            )
            session = str(uuid.uuid4())
            frame = dict(
                session=session,
                tick=200,
                place="plains",
                day=True,
                rain=False,
                mara=False,
                players=0,
                health=20,
                x=1,
                y=60,
                z=1,
                ack=15,
            )
            try:
                bridge.accept_frame(frame)
                self.assertTrue(in_model.wait(5))
                event = dict(
                    session=session,
                    tick=201,
                    id=str(uuid.uuid4()),
                    cause="fall",
                    capacity=20,
                    amount=4,
                )
                first = bridge.event(event)
                again = bridge.event(event)
                self.assertEqual(first["reflex"], "brace")
                self.assertEqual(again["signal"], first["signal"])
                old = path.read_bytes()
                bridge.event(
                    {**event, "amount": 20, "id": str(uuid.uuid4())}, probe=True
                )
                self.assertEqual(path.read_bytes(), old)
                self.assertTrue(bridge.authorized(bridge.secret))
                self.assertFalse(bridge.authorized(""))
                # The injury interrupts ambient speech; its replacement must be committed once.
                release.set()
                with bridge.condition:
                    self.assertTrue(
                        bridge.condition.wait_for(lambda: bool(bridge.out), 6)
                    )
                commands = bridge.accept_frame({**frame, "tick": 202})["commands"]
                self.assertEqual(len(commands), 1)
                self.assertGreater(commands[0]["seq"], 15)
                self.assertEqual(
                    bridge.accept_frame(
                        {**frame, "tick": 203, "ack": commands[-1]["seq"]}
                    )["commands"],
                    [],
                )
            finally:
                release.set()
                bridge.close()
                bridge.worker.join(8)

    def test_appearance_similarity_and_change_persist(self):
        r = Resident()
        identifier = str(uuid.uuid4())
        a = clean_avatar(
            dict(
                detail="clear",
                id=identifier,
                name="Visitor",
                distance=3,
                gear={"chest": "red leather tunic", "main hand": "lantern"},
            )
        )
        first = observe(r, [a])[0]
        again = observe(r, [a])[0]
        self.assertFalse(first["seen_before"])
        self.assertTrue(again["appearance_match"])
        self.assertEqual(again["similarity"], 1.0)
        b = {**a, "gear": {**a["gear"], "chest": "blue leather tunic"}}
        result = observe(r, [b])[0]
        self.assertEqual(
            result["changes"],
            [
                dict(
                    slot="chest", before="red leather tunic", after="blue leather tunic"
                )
            ],
        )
        other = {**b, "id": str(uuid.uuid4()), "name": "Stranger"}
        self.assertFalse(observe(r, [other])[0]["appearance_match"])
        self.assertFalse(observe(r, [b])[0]["appearance_match"])
        dark = clean_avatar({**a, "detail": "silhouette"})
        self.assertNotIn("id", dark)
        self.assertNotIn("gear", dark)
        with tempfile.TemporaryDirectory() as tmp:
            where = Path(tmp) / "s.pt"
            r.save(where)
            self.assertEqual(r.avatar_memory, Resident.load(where).avatar_memory)
        empty = Resident()
        visible = Resident()
        empty.brain.sense(game_senses(empty, {}))
        visible.brain.sense(
            game_senses(
                visible, dict(avatars=[a], recognition=[first], surroundings=["stone"])
            )
        )
        self.assertGreater(
            visible.brain.population("objects"), empty.brain.population("objects")
        )
        self.assertGreater(
            visible.brain.population("novelty"), empty.brain.population("novelty")
        )
        frame = dict(avatars=[b], recognition=[result], underfoot="grass block")
        observed = scene_observations(frame, "Visitor")["in_sight"]
        self.assertEqual(observed[0]["changes"], result["changes"])
        self.assertTrue(observed[0]["is_listener"])
        self.assertEqual(
            scene_observations({**frame, "avatars": [], "recognition": []}, "Visitor")[
                "in_sight"
            ],
            [],
        )

    def test_perception_and_stream_precede_final_chat(self):
        r = Resident()
        chime = dict(
            kind="note_block_play", direction="to the left", distance=3, muffled=False
        )
        loud = sound_response(r, {}, chime)
        quiet = sound_response(
            Resident(), {}, {**chime, "distance": 15, "muffled": True}
        )
        self.assertTrue(loud["orient"])
        self.assertFalse(quiet["orient"])
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "resident.pt"
            r.save(state)
            first = threading.Event()
            finish = threading.Event()

            def stream(messages, budget):
                yield "Hello"
                first.set()
                finish.wait(5)
                yield " there."

            bridge = MinecraftBridge(
                state, threading.Lock(), Path(tmp) / "key", stream=stream
            )
            frame = dict(
                session=str(uuid.uuid4()),
                tick=10,
                place="plains",
                mara=False,
                day=True,
                rain=False,
                players=0,
                x=1,
                y=2,
                z=3,
                health=20,
            )
            try:
                bridge.accept_frame(frame)
                self.assertTrue(first.wait(5))
                self.assertEqual(
                    bridge.accept_frame({**frame, "tick": 11})["speech"]["text"],
                    "Hello",
                )
                self.assertEqual(Resident.load(state).dialogue, [])
                finish.set()
                with bridge.condition:
                    self.assertTrue(
                        bridge.condition.wait_for(lambda: bool(bridge.out), 6)
                    )
                self.assertEqual(
                    Resident.load(state).dialogue, [("You", "Hello there.")]
                )
                self.assertEqual(
                    bridge.snapshot()["events"][-1]["text"], "Hello there."
                )
            finally:
                finish.set()
                bridge.close()
                bridge.worker.join(8)

    def test_nearby_chat_preempts_an_observation_and_keeps_its_recipient(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "resident.pt"
            Resident().save(state)
            entered, release = threading.Event(), threading.Event()

            def generate(messages, budget):
                if not entered.is_set():
                    entered.set()
                    release.wait(5)
                    return "An earlier observation."
                return "Hello there."

            bridge = MinecraftBridge(
                state, threading.Lock(), Path(tmp) / "key", generate=generate
            )
            session = str(uuid.uuid4())
            recipient = str(uuid.uuid4())
            frame = dict(
                session=session,
                tick=20,
                place="plains",
                mara=False,
                day=True,
                rain=False,
                players=0,
                x=1,
                y=2,
                z=3,
                health=20,
            )
            try:
                bridge.accept_frame(frame)
                self.assertTrue(entered.wait(5))
                bridge.hear(
                    dict(
                        session=session,
                        speaker="TrialVisitor",
                        text="Hello!",
                        recipient=recipient,
                    )
                )
                release.set()
                with bridge.condition:
                    self.assertTrue(
                        bridge.condition.wait_for(lambda: bool(bridge.out), 6)
                    )
                commands = bridge.accept_frame({**frame, "tick": 21})["commands"]
                self.assertEqual(len(commands), 1)
                self.assertEqual(commands[0]["recipient"], recipient)
                self.assertEqual(commands[0]["text"], "Hello there.")
                self.assertEqual(
                    Resident.load(state).dialogue,
                    [("TrialVisitor", "Hello!"), ("You", "Hello there.")],
                )
            finally:
                release.set()
                bridge.close()
                bridge.worker.join(8)
