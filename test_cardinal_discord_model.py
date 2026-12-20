import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cardinal_discord_model import (
    DiscordResidentModel,
    _fit_dialogue,
    _local_address,
    _visible_reply,
    body_evidence,
    clean_fired_synapses,
    clean_trace,
    local_discord_profile,
)


VECTOR = {
    "valence": 0.2,
    "arousal": 0.4,
    "affiliation": 0.3,
    "exploration": 0.6,
    "warmth": 0.5,
    "felt_needs": {"private": "private game thought"},
}


class ModelFixture:
    def __init__(self, answer, profile=None):
        self.answer = answer
        self.profile = profile or local_discord_profile(None, VECTOR)
        self.calls = []
        self.stimuli = []

    def __call__(self, url, data=None, *, timeout):
        if url.endswith("/health"):
            return {}
        if url.endswith("/brain/control?view=discord"):
            return self.profile
        if url.endswith("/brain/discord/turn"):
            self.stimuli.append(data)
            return self.profile
        self.calls.append((url, data, timeout))
        text = self.answer(data) if callable(self.answer) else self.answer
        return {"model": data["model"], "choices": [{"message": {"content": text}}]}


class DiscordLocalModelTests(unittest.TestCase):
    def test_self_model_follows_resident_turns_and_room_choices_but_keeps_personal_drafts_private(
        self,
    ):
        from cardinal_world import MODEL_DIR, chat_length

        profile = local_discord_profile(None, VECTOR)
        profile["self_identity"] = {
            "bio": "I restore antique clocks.",
            "has_portrait": True,
            "portrait_impression": "Amber near the center.",
            "image_url": "secret file",
        }
        fixture = ModelFixture("I like the sound of their escapements.", profile)

        def request(url, data=None, *, timeout):
            if url.endswith("/health"):
                return {"directories": {"Cardinal-M": str(MODEL_DIR)}}
            return fixture(url, data, timeout=timeout)

        model = DiscordResidentModel(request=request)
        rows = [
            {"id": "10", "author": "Pat", "text": "We were discussing escapements."},
            {"id": "11", "author": "Pat", "text": "What do you repair?"},
        ]
        _, trace = model.speak_with_trace({"direct": True, "messages": rows})
        model(
            "choose",
            {
                "channels": [
                    {"id": "1", "name": "clockmakers"},
                    {"id": "2", "name": "tavern"},
                ]
            },
        )
        for _, wire, _ in fixture.calls[-2:]:
            self.assertIn("I restore antique clocks.", wire["messages"][0]["content"])
            self.assertIn("Amber near the center.", wire["messages"][0]["content"])
            self.assertNotIn("secret file", repr(wire))
            self.assertLessEqual(
                chat_length(wire["messages"]) + wire["max_tokens"], profile["context"]
            )
        self.assertEqual(
            fixture.calls[-2][1]["messages"][-1]["content"], rows[-1]["text"]
        )
        self.assertNotIn("antique clocks", repr(trace))
        profile["self_identity"]["bio"] = "I make stained glass."
        profile["self_identity"]["has_portrait"] = False
        model.speak_with_trace({"direct": True, "venue": "dm", "messages": rows})
        updated = fixture.calls[-1][1]["messages"][0]["content"]
        self.assertIn("stained glass", updated)
        self.assertNotIn("antique clocks", updated)
        self.assertNotIn("Amber", updated)
        model("draft", {"conversation": "See you there."})
        self.assertNotIn("stained glass", repr(fixture.calls[-1]))

    def test_presence_contacts_only_the_local_controller_without_a_message(self):
        calls = []
        model = DiscordResidentModel(
            request=lambda url, payload, *, timeout: calls.append(
                (url, payload, timeout)
            )
        )
        model.renew_presence()
        self.assertEqual(
            calls, [(model.control_base + "/brain/discord/presence", {}, 2)]
        )
        model.renew_presence(
            {
                "channels": 3,
                "active_channels": 2,
                "pending_inputs": 1,
                "text": "private",
            }
        )
        self.assertEqual(
            calls[-1][1], {"channels": 3, "active_channels": 2, "pending_inputs": 1}
        )

    def test_offline_xyz_question_and_spontaneous_rehearsal_reach_the_decoder(self):
        from cardinal_motor_output import motor_output

        drive = motor_output(73, -0.6, 0.1, 0.2)
        fixture = ModelFixture(
            "I feel like turning left.",
            {
                **local_discord_profile(None, VECTOR),
                "neuro_step": 73,
                "motor_output": drive,
                "body_connected": False,
                "resident_plan": {"first_step": "rehearse", "revision": 4, "step": 73},
            },
        )
        model = DiscordResidentModel(request=fixture)
        for payload in (
            {
                "direct": True,
                "messages": [{"author": "Pat", "text": "What are your XYZ axes?"}],
            },
            {"purpose": "channel_opener", "recurring_opener": True, "channel": "gym"},
        ):
            answer, trace = model.speak_with_trace(payload)
            self.assertEqual(answer, fixture.answer)
            self.assertEqual(trace["motor_output"], drive)
            prompt = fixture.calls[-1][1]["messages"][0]["content"]
            self.assertIn("relative to your body: left", prompt)
            self.assertIn("Minecraft is offline", prompt)
            if payload.get("direct"):
                self.assertIn("X -0.600", prompt)

    def test_background_plan_influences_room_choice_and_spontaneous_speech_but_keeps_direct_turns(
        self,
    ):
        profile = local_discord_profile(None, VECTOR)
        plan = {"first_step": "listen", "revision": 7, "step": 42}
        profile["resident_plan"] = {**plan, "thought": "private subject"}
        fixture = ModelFixture(
            lambda body: body["metadata"].get("observation_choices", ["Here's why."])[
                0
            ],
            profile,
        )
        model = DiscordResidentModel(request=fixture)
        model(
            "choose",
            {
                "channels": [
                    {
                        "id": "1",
                        "name": "one",
                        "discussion": {"people": 3, "posts": 5, "questions": 2},
                    },
                    {"id": "2", "name": "two"},
                ]
            },
        )
        choice = fixture.calls[-1][1]["messages"]
        self.assertIn("intention is to listen", choice[0]["content"])
        self.assertIn("3 participants, 2 questions", choice[-1]["content"])
        n = len(fixture.calls)
        reply, _ = model.speak_with_trace({"initiative": "channel_opener"})
        self.assertIsNone(reply)
        self.assertEqual(len(fixture.calls), n)
        opening, trace = model.speak_with_trace(
            {
                "initiative": "channel_opener",
                "recurring_opener": True,
                "channel": "sketches",
            }
        )
        self.assertTrue(opening)
        self.assertEqual(trace["resident_plan"], plan)
        self.assertIn("PASS to listen", fixture.calls[-1][1]["messages"][0]["content"])
        reply, trace = model.speak_with_trace(
            {
                "direct": True,
                "messages": [{"id": "41", "author": "Sam", "text": "Why?"}],
            }
        )
        self.assertTrue(reply)
        self.assertEqual(trace["resident_plan"], plan)
        self.assertIn(
            "Answer the speaker", fixture.calls[-1][1]["messages"][0]["content"]
        )
        profile["resident_plan"]["first_step"] = "converse"
        reply, trace = model.speak_with_trace({"initiative": "channel_opener"})
        self.assertTrue(reply)
        self.assertEqual(trace["resident_plan"]["first_step"], "converse")
        self.assertNotIn("private subject", repr(fixture.calls) + repr(trace))

    def test_selected_human_message_is_prioritized_in_an_app_command(self):
        fixture = ModelFixture("The shells were blue.")
        model = DiscordResidentModel(request=fixture)
        rows = [{"id": "10", "author": "Mira", "text": "I found blue shells."}]
        rows += [
            {"id": str(i), "author": "Kai", "text": "About the market again."}
            for i in range(11, 28)
        ]
        rows.append({"id": "28", "author": "Sam", "text": "What did Mira find?"})
        model.speak_with_trace(
            {
                "messages": rows,
                "direct": True,
                "selected_message_id": "10",
                "addressed_message_id": "28",
            }
        )
        turns = fixture.calls[-1][1]["messages"]
        self.assertTrue(
            any(
                t["role"] == "user" and "Mira: I found blue shells." in t["content"]
                for t in turns
            )
        )
        self.assertEqual(turns[-1]["content"], "What did Mira find?")

    def test_personal_app_summon_grounds_shorthand_without_room_access(self):
        from cardinal_world import MODEL_DIR, chat_length

        profile = local_discord_profile(None, VECTOR)
        profile["self_identity"] = {
            "bio": "I live in a big house.",
            "has_portrait": False,
        }
        fixture = ModelFixture(
            "Death opens a transition, the Four of Cups invites reflection, and The World suggests closure.",
            profile,
        )

        def request(url, data=None, *, timeout):
            if url.endswith("/health"):
                return {"directories": {"Cardinal-M": str(MODEL_DIR)}}
            return fixture(url, data, timeout=timeout)

        model = DiscordResidentModel(request=request)
        question = "so death 4 of cups and the world for my future"
        rows = [
            {
                "id": "1",
                "author": "Cardinal",
                "is_self": True,
                "text": "I'm Cardinal. Nice to meet you.",
            },
            {"id": "2", "author": "Harpo", "text": "nice to meet you too fren"},
            {"id": "3", "author": "Alex", "text": question},
        ]
        model.speak_with_trace(
            {
                "direct": True,
                "addressed_message_id": "3",
                "messages": rows,
                "channel_context": {
                    "status": "unavailable",
                    "source": "none",
                    "readable": 0,
                },
            }
        )
        wire = fixture.calls[-1][1]
        for name in ("Death", "Four of Cups", "The World"):
            self.assertIn(name, wire["messages"][0]["content"])
        self.assertEqual(wire["messages"][-1]["content"], question)
        self.assertNotIn("Nice to meet", repr(wire["messages"]))
        self.assertNotIn("live in a big house", repr(wire["messages"]))
        self.assertEqual(
            wire["metadata"]["resident_brain"]["valence"], VECTOR["valence"]
        )
        self.assertLessEqual(
            chat_length(wire["messages"]) + wire["max_tokens"], profile["context"]
        )

    def test_personal_app_summon_marks_its_selected_post_and_retains_the_instruction(
        self,
    ):
        fixture = ModelFixture("The planetarium opens at six.")
        model = DiscordResidentModel(request=fixture)
        selected = {
            "id": "2",
            "author": "Harpo",
            "text": "The planetarium opens at six.",
        }
        question = {
            "id": "3",
            "author": "Alex",
            "text": "Write an invitation using that detail.",
        }
        model.speak_with_trace(
            {
                "messages": [selected, question],
                "direct": True,
                "addressed_message_id": "3",
                "selected_message_id": "2",
                "channel_context": {
                    "status": "unavailable",
                    "source": "selected",
                    "readable": 0,
                },
            }
        )
        turns = fixture.calls[-1][1]["messages"]
        self.assertEqual(turns[-1]["content"], question["text"])
        self.assertTrue(
            any(
                "Selected post by Harpo" in t["content"] and "at six" in t["content"]
                for t in turns
            )
        )
        self.assertIn(selected["text"], fixture.stimuli[-1]["text"])
        self.assertTrue(fixture.stimuli[-1]["text"].endswith(question["text"]))

    def test_incomplete_reading_includes_only_missing_card_measures(self):
        from cardinal_discord_model import _finish_reading
        from cardinal_tarot import tarot_symbols

        cards = tarot_symbols("so death 4 of cups and the world for my future")
        sentence = (
            "Death suggests a change, and 4 of Cups asks what you might be overlooking."
        )
        self.assertEqual(
            _finish_reading(sentence, cards),
            sentence + "\n\nCard reference\n**The World** — " + cards[-1][1],
        )
        unrelated = _finish_reading("I'm Cardinal. Nice to meet you.", cards)
        self.assertNotIn("Nice to meet", unrelated)
        for name, themes in cards:
            self.assertIn(name, unrelated)
            self.assertIn(themes, unrelated)

    def test_activity_and_side_comparisons_belong_to_the_verified_reply(self):
        live = local_discord_profile(None, VECTOR)
        vector = live["regulation"]
        effect = {
            "method": "readout_ablation_tv_v1",
            "positions": [1, 4],
            "without_fly": 0.0,
            "without_human": 0.02,
        }
        region = {"units": 12, "firing": 2, "mean_rate": 0.15}
        population = {**region, "regions": [{**region, "name": "Left medulla"}]}
        profile = {
            **live,
            "neuro_step": 21,
            "face_state": {"step": 21, "emotions": {"fear": 0.3}},
            "region_activity": {"step": 21, "window_ms": 50, "fly": population},
            "regulation_ablations": {
                s: dict.fromkeys(vector, 0.0) for s in ("without_fly", "without_human")
            },
        }

        def provider(url, data=None, *, timeout):
            if url.endswith("/health"):
                return {}
            if url.endswith("/brain/discord/turn"):
                return profile
            self.assertEqual(
                data["metadata"]["brain_probe_sides"], profile["regulation_ablations"]
            )
            return {
                "model": live["model"],
                "choices": [{"message": {"content": "I hear you."}}],
                "resident_brain": {
                    "state": vector,
                    "passes": 4,
                    "peak_hidden_shift": 0.1,
                    "reply_effect": effect,
                },
            }

        _, result = DiscordResidentModel(request=provider).speak_with_trace(
            {"direct": True, "messages": []}
        )
        self.assertEqual(result["region_activity"]["fly"], population)
        self.assertEqual(result["reply_effect"], effect)
        self.assertEqual(result["face_state"]["emotions"], {"fear": 0.3})
        self.assertEqual(clean_trace(result), result)
        mismatch = clean_trace({**result, "neuro_step": 22, "conditioning": "prompt"})
        for field in ("face_state", "region_activity", "reply_effect"):
            self.assertNotIn(field, mismatch)

    def test_live_motor_and_tissue_evidence_comes_only_from_bounded_body_fields(self):
        circuit = SimpleNamespace(
            steps=123,
            graph=SimpleNamespace(fly_count=140, labels=["x", "y"]),
            pathways={
                "warmth": {"fly": 0.18, "human": 0.3, "h01": 0.6, "target": "secret"}
            },
        )
        bridge = SimpleNamespace(
            connectome=circuit,
            frame={
                "tick": 90,
                "neuro": {
                    "steps": 126,
                    "legs": {"posture": "walking", "effort": 0.4},
                    "last_heard": "secret",
                },
            },
            motor={
                "action": "explore",
                "tick": 86,
                "until": 95,
                "source": "hybrid executive",
                "target": "secret",
            },
        )
        fresh = body_evidence(bridge, True)
        self.assertEqual(
            fresh["motor"],
            {
                "action": "explore",
                "posture": "walking",
                "source": "hybrid executive",
                "tick": 86,
                "effort": 0.4,
            },
        )
        self.assertEqual(fresh["pathways"]["warmth"]["fly"], 0.18)
        self.assertEqual(
            (fresh["neuro_step"], fresh["fly_cells"], fresh["human_regions"]),
            (123, 140, 2),
        )
        self.assertNotIn("secret", str(fresh))
        bridge.frame["tick"] = 96
        self.assertNotIn("action", body_evidence(bridge, True)["motor"])
        self.assertEqual(body_evidence(bridge, False)["motor"], {})
        self.assertEqual(body_evidence(bridge, False)["neuro_step"], 123)

    def test_decoder_receipt_requires_matching_state_and_real_measurements(self):
        profile = {
            **local_discord_profile(None, VECTOR),
            "body_connected": True,
            "neuro_step": 227,
            "brain_source": "controller",
            "fly_cells": 140,
            "human_regions": 2,
            "pathways": {"warmth": {"fly": 0.3, "human": 0.41}},
            "motor": {
                "action": "explore",
                "tick": 80,
                "source": "secret person",
                "posture": "standing",
                "target": "secret",
            },
        }
        sent = []

        def provider(url, req=None, *, timeout):
            if url.endswith("/health"):
                return {}
            if req is None or url.endswith("/brain/discord/turn"):
                return profile
            sent.append(req)
            return {
                "model": profile["model"],
                "choices": [{"message": {"content": "That sounds good."}}],
                "resident_brain": {
                    "state": req["metadata"]["resident_brain"],
                    "passes": 9,
                    "peak_hidden_shift": 0.24,
                    "first_logits": ["secret"],
                },
            }

        model = DiscordResidentModel(request=provider)
        text, trace = model.speak_with_trace(
            {"channel": "art", "messages": [], "direct": True}
        )
        self.assertEqual(text, "That sounds good.")
        self.assertEqual(trace["conditioning"], "numeric")
        self.assertTrue(trace["motor_used"])
        self.assertEqual(
            (trace["decoder_passes"], trace["peak_hidden_shift"]), (9, 0.24)
        )
        self.assertIn("observed posture: standing", str(sent[-1]["messages"]))
        self.assertNotIn("secret", str(sent))
        self.assertNotIn("secret", str(trace))
        self.assertEqual(
            trace,
            clean_trace({**trace, "private": "secret", "nodes": [{"id": "forged"}]}),
        )
        self.assertIn(
            ("motor", "decoder"), [(e["from"], e["to"]) for e in trace["edges"]]
        )
        profile["body_connected"] = False
        fixture = ModelFixture("Okay", profile)
        _, no_probe = DiscordResidentModel(request=fixture).speak_with_trace(
            {"channel": "art", "messages": []}
        )
        self.assertEqual(no_probe["conditioning"], "numeric_requested")
        self.assertNotIn("decoder_passes", no_probe)
        self.assertFalse(no_probe["motor_used"])
        self.assertNotIn("observed posture", str(fixture.calls[-1][1]))
        model("draft", {"conversation": "How about Thursday?"})
        self.assertNotIn("standing", str(sent[-1]))
        self.assertNotIn("brain_probe", sent[-1]["metadata"])

    def test_discord_preserves_measured_imagery_effects_but_not_the_private_cue(self):
        path = {
            "step": 23,
            "confidence": 0.625,
            "peak_rate_change": 0.06,
            "peak_regulation_change": 0.015,
        }
        snapshot = {
            "id": 41,
            "scene_attention": {
                "episode": 41,
                "paths": {
                    "thought": {**path, "recalled": "operator private cue"},
                    "image": {**path, "step": 25},
                },
            },
        }
        circuit = SimpleNamespace(
            steps=24,
            direct_imagery=True,
            open_imagination=SimpleNamespace(snapshot=lambda: snapshot),
            graph=SimpleNamespace(fly_count=2, labels=[]),
            pathways={},
        )
        bridge = SimpleNamespace(connectome=circuit, frame=None, motor={})
        profile = {
            **local_discord_profile(None, VECTOR),
            **body_evidence(bridge, False),
        }
        expected = {"episode": 41, "paths": {"thought": path}}
        self.assertEqual(profile["imagery_feedback"], expected)
        fixture = ModelFixture("I prefer the dark green one.", profile)
        _, trace = DiscordResidentModel(request=fixture).speak_with_trace(
            {
                "direct": True,
                "messages": [
                    {"id": "1", "author": "Rae", "text": "Which color do you prefer?"}
                ],
            }
        )
        self.assertEqual(trace["imagery_feedback"], expected)
        self.assertNotIn("operator private cue", str((profile, fixture.calls, trace)))
        self.assertNotIn("imagery_feedback", str(fixture.calls))
        self.assertNotIn("imagery_feedback", clean_trace({**trace, "neuro_step": 0}))
        snapshot["id"] += 1
        self.assertNotIn("imagery_feedback", body_evidence(bridge, False))

    def test_dm_addressed_turn_and_connection_intro_have_distinct_roles(self):
        fixture = ModelFixture("Hello there.")
        m = DiscordResidentModel(request=fixture)
        dialogue = [
            {"id": "1", "author": "Fin", "text": "Want to join my team?"},
            {"id": "2", "author": "Rana", "text": "Later unrelated interjection."},
        ]
        m.speak_with_trace(
            {
                "channel": "guild-name-should-be-absent",
                "messages": dialogue,
                "venue": "dm",
                "direct": True,
                "addressed_message_id": "1",
            }
        )
        turns = fixture.calls[-1][1]["messages"]
        self.assertIn("private Discord", turns[0]["content"])
        self.assertNotIn("guild-name", str(turns))
        self.assertIn("join my team", turns[-1]["content"])
        self.assertNotIn("interjection", str(turns))
        self.assertEqual(
            fixture.stimuli, [{"text": "Want to join my team?", "addressed": True}]
        )
        self.assertEqual(
            m.speak_with_trace(
                {"messages": dialogue, "addressed_message_id": "absent"}
            ),
            (None, {}),
        )
        m.speak_with_trace(
            {"channel": "hall", "initiative": "connection_test", "messages": dialogue}
        )
        turns = fixture.calls[-1][1]["messages"]
        self.assertIn("first person", turns[0]["content"])
        self.assertNotIn("Fin", str(turns))
        self.assertNotIn("Operator", str(turns))
        self.assertEqual(fixture.stimuli[-1], {"text": "", "addressed": False})

    def test_measured_edge_sample_validation_preserves_only_same_step_numeric_data(
        self,
    ):
        sample = dict(
            available=True,
            stale=False,
            step=500,
            captured_at=1234567890,
            window_ms=10,
            node_count=100,
            fly_nodes=80,
            sample_limit=32,
            sampled_count=1,
            candidate_count=17,
            eligible_in_sample=2,
            scope="sampled recurrent graph",
            sampling="stratified CSR",
            source="snntorch.Leaky",
            edges=[
                dict(
                    source=17,
                    target=88,
                    weight=-1.5,
                    current=-0.45,
                    release=0.3,
                    source_spikes=2,
                    source_xyz=[10.0, 5.0, -1.0],
                    target_xyz=[5.0, 6.0, 7.0],
                    private="private",
                )
            ],
            coordinate_bounds={"fly": {"min": [-10, -10, -10], "max": [50, 50, 50]}},
            private="private",
        )
        clean = clean_fired_synapses(sample, expected_step=500)
        self.assertEqual(clean["edges"][0]["target_xyz"], [5.0, 6.0, 7.0])
        self.assertEqual(clean["coordinate_bounds"], sample["coordinate_bounds"])
        self.assertNotIn("private", repr(clean))
        for mutated in (
            {**sample, "step": 9},
            {**sample, "stale": True},
            {**sample, "sampled_count": 0},
            {**sample, "edges": [{**sample["edges"][0], "current": float("nan")}]},
        ):
            self.assertFalse(
                clean_fired_synapses(mutated, expected_step=500)["available"]
            )
        empty = clean_fired_synapses(
            {**sample, "edges": [], "sampled_count": 0, "eligible_in_sample": 0}
        )
        self.assertTrue(empty["available"])
        self.assertEqual(empty["edges"], [])

    def test_retry_does_not_stimulate_twice_or_copy_technical_graph_into_speech(self):
        old = "I'm Cardinal. What do you need?"
        answers = iter([old, "Red light has the longer wavelength."])
        fixture = ModelFixture(lambda req: next(answers))
        model = DiscordResidentModel(request=fixture)
        payload = {
            "direct": True,
            "bot_id": "1234",
            "messages": [
                {"id": "a", "author": "Sam", "text": "Hello?"},
                {
                    "id": "b",
                    "is_self": True,
                    "text": old + "\n\nSignal graph\n" + "tech " * 400,
                },
                {
                    "id": "c",
                    "author": "Jo",
                    "text": "<@1234> Which has a longer wavelength, red or blue light?",
                },
                {"id": "d", "author": "Lee", "text": "Unrelated new message."},
            ],
            "addressed_message_id": "c",
        }
        text, _ = model.speak_with_trace(payload)
        self.assertEqual(text, "Red light has the longer wavelength.")
        self.assertEqual(
            fixture.stimuli,
            [
                {
                    "text": "Which has a longer wavelength, red or blue light?",
                    "addressed": True,
                }
            ],
        )
        self.assertEqual(
            fixture.calls[0][1]["metadata"]["resident_speech"]["recent"], [old]
        )
        for _, req, _ in fixture.calls:
            self.assertNotIn("Signal graph", str(req))
            self.assertNotIn("Unrelated", str(req))
            self.assertNotIn("<@1234>", str(req))
            self.assertEqual(req["messages"][-1]["content"], fixture.stimuli[0]["text"])
        fixture.answer = old
        self.assertEqual(model.speak_with_trace(payload), (None, {}))
        payload["messages"][2]["text"] = "Please repeat your exact words."
        self.assertEqual(model.speak_with_trace(payload)[0], old)
        self.assertTrue(
            fixture.calls[-1][1]["metadata"]["resident_speech"]["allow_repeat"]
        )

    def test_earlier_unrelated_side_conversation_is_excluded_from_an_explicit_reply_thread(
        self,
    ):
        fixture = ModelFixture("The same lighting would let us compare pots.")
        model = DiscordResidentModel(request=fixture)
        turns = [
            {
                "id": "1",
                "author": "Lia",
                "author_id": "11111",
                "text": "One plant grew taller.",
            },
            {"id": "2", "is_self": True, "text": "What else changed?"},
            {
                "id": "3",
                "author": "Lia",
                "author_id": "22222",
                "text": "I lost my keys.",
            },
            {
                "id": "4",
                "author": "Lia",
                "author_id": "11111",
                "text": "What if they had the same light?",
            },
        ]
        model.speak_with_trace(
            {
                "channel": "garden",
                "direct": True,
                "messages": turns,
                "reference_message_id": "2",
                "addressed_message_id": "4",
            }
        )
        prompt = fixture.calls[-1][1]["messages"]
        self.assertIn("grew taller", str(prompt))
        self.assertNotIn("keys", str(prompt))
        self.assertNotIn("11111", str(prompt))
        self.assertEqual(prompt[-1]["content"], "What if they had the same light?")

    def test_identical_previous_posts_are_negative_examples_and_references_survive_busy_channels(
        self,
    ):
        fixture = ModelFixture("Let’s go with the second color.")
        model = DiscordResidentModel(request=fixture)
        old = "I'm Cardinal. What do you need?"
        dialogue = [
            {"id": "1", "is_self": True, "text": "I suggested saffron or indigo."},
            {"id": "2", "author": "Ana", "text": "hi"},
            {"id": "3", "is_self": True, "text": old},
            {"id": "4", "author": "Bo", "text": "hello"},
            {"id": "5", "is_self": True, "text": old},
            {"id": "6", "author": "Ana", "text": "Which one should I pick?"},
        ]
        payload = {"direct": True, "messages": dialogue, "addressed_message_id": "6"}
        model.speak_with_trace(payload)
        request = fixture.calls[-1][1]
        self.assertNotIn(old, str(request["messages"]))
        self.assertIn(old, request["metadata"]["resident_speech"]["recent"])
        dialogue[1:1] = [
            {"id": str(100 + i), "author": "C", "text": "Long side conversation " * 6}
            for i in range(13)
        ]
        model.speak_with_trace({**payload, "reference_message_id": "1"})
        messages = fixture.calls[-1][1]["messages"]
        self.assertIn(
            {"role": "assistant", "content": "I suggested saffron or indigo."}, messages
        )
        self.assertEqual(
            messages[-1], {"role": "user", "content": "Which one should I pick?"}
        )

    def test_open_channel_chooses_a_topic_or_silence_without_a_fictitious_sender(self):
        fixture = ModelFixture("PASS")
        model = DiscordResidentModel(request=fixture)
        out = model.speak_with_trace(
            {
                "purpose": "channel_opener",
                "channel": "the-library",
                "messages": [
                    {"text": "private earlier comment", "author": "Old Speaker"}
                ],
            }
        )
        self.assertEqual(out, (None, {}))
        req = fixture.calls[-1][1]
        self.assertEqual(fixture.stimuli, [{"text": "", "addressed": False}])
        self.assertEqual([m["role"] for m in req["messages"]], ["system"])
        self.assertNotIn("private earlier", str(req))
        self.assertIn("the-library", req["messages"][0]["content"])
        self.assertEqual(req["metadata"]["brain_probe_detail"], "conditioning")
        fixture.answer = "Which book has changed your mind recently?"
        self.assertEqual(
            model.speak_with_trace(
                {"initiative": "channel_opener", "channel": "the-library"}
            )[0],
            fixture.answer,
        )

    def test_recurring_opener_remembers_its_own_topics_without_replying_to_history(
        self,
    ):
        fixture = ModelFixture(
            "A map can make two nearby places look far apart. What does yours exaggerate?"
        )
        model = DiscordResidentModel(request=fixture)
        recent = [
            "Why collect stamps?",
            "What makes a good puzzle?",
            "Blue shadows.\n\nSignal graph\nold graph",
        ]
        payload = {
            "purpose": "channel_opener",
            "recurring_opener": True,
            "channel": "library",
            "recent_openings": ["outside the three-post window", *recent],
            "messages": [{"author": "Visitor", "text": "an archived request"}],
        }
        self.assertEqual(model.speak_with_trace(payload)[0], fixture.answer)
        request = fixture.calls[-1][1]
        self.assertEqual(
            [turn["role"] for turn in request["messages"]], ["system", "user"]
        )
        self.assertIn("specific question", request["messages"][-1]["content"])
        prompt = request["messages"][0]["content"]
        self.assertIn("What makes a good puzzle?", prompt)
        self.assertIn("Blue shadows.", prompt)
        self.assertNotIn("outside the three-post window", str(request))
        self.assertNotIn("archived request", str(request))
        self.assertNotIn("old graph", str(request))
        self.assertEqual(
            request["metadata"]["resident_speech"]["recent"],
            [*recent[:2], "Blue shadows."],
        )
        self.assertEqual(fixture.stimuli, [{"text": "", "addressed": False}])
        fixture.answer = "Blue shadows."
        self.assertEqual(model.speak_with_trace(payload), (None, {}))
        fixture.answer = "PASS"
        self.assertEqual(model.speak_with_trace(payload), (None, {}))
        model.speak_with_trace({**payload, "recurring_opener": False})
        self.assertNotIn("good puzzle", str(fixture.calls[-1][1]))

    def test_listening_and_bio_are_redrafted_without_losing_brain_conditioning(self):
        profile = local_discord_profile(None, VECTOR)
        bio = "I'm Rowan. I live by the river. I restore clocks in my spare time."
        profile["self_identity"] = {"bio": bio}
        for filler in (
            "I'm ready to listen.",
            "I'm looking to start a thread here.",
            bio,
        ):
            replies = iter((filler, "Does a bell sound different in a narrow street?"))
            fixture = ModelFixture(lambda _: next(replies), profile)
            reply, _ = DiscordResidentModel(request=fixture).speak_with_trace(
                {
                    "purpose": "channel_opener",
                    "recurring_opener": True,
                    "channel": "music",
                    "channel_topic": "How places sound",
                }
            )
            wire = fixture.calls[-1][1]
            self.assertEqual(reply, "Does a bell sound different in a narrow street?")
            self.assertNotIn(bio, repr(wire["messages"]))
            self.assertIn("How places sound", wire["messages"][-1]["content"])
            self.assertEqual(wire["metadata"]["resident_brain"], profile["regulation"])
            self.assertTrue(wire["metadata"]["yield_to_player"])
            self.assertGreater(fixture.calls[-1][2], 35)

    def test_context_budget_prioritizes_reference_original_speaker_and_end_of_long_question(
        self,
    ):
        reference = {
            "id": "1",
            "is_self": True,
            "text": "The key variable was the pot material.",
        }
        chatter = [
            {"id": str(i), "author": "B", "text": "dust " * 30} for i in range(2, 15)
        ]
        latest = {
            "id": "15",
            "author": "A",
            "text": "START " + "background " * 100 + "DISTINCT FINAL QUESTION?",
        }
        turns = _fit_dialogue(
            [*chatter, latest], latest, reference, 270, lambda role, text: len(text) + 4
        )
        self.assertIn({"role": "assistant", "content": reference["text"]}, turns)
        self.assertTrue(turns[-1]["content"].startswith("START"))
        self.assertTrue(turns[-1]["content"].endswith("DISTINCT FINAL QUESTION?"))
        self.assertLessEqual(sum(len(t["content"]) + 4 for t in turns), 270)

    def test_publishes_complete_generated_sentence_at_length_boundary(self):
        self.assertEqual(
            _visible_reply("Yes. We can test it here. Then you would", "length"),
            "Yes. We can test it here.",
        )
        self.assertEqual(_visible_reply("Olá!", "stop"), "Olá!")
        self.assertEqual(
            _visible_reply("Perhaps we could", "length"), "Perhaps we could…"
        )

    def test_choose_sends_only_channel_metadata_and_resolves_exact_result(self):
        fixture = ModelFixture(lambda body: body["metadata"]["observation_choices"][2])
        model = DiscordResidentModel(request=fixture)
        channels = [
            {
                "id": "bob",
                "guild": "Book club",
                "name": "meeting",
                "last_active": 2,
                "text": "secret message in metadata",
            },
            {
                "id": "betty",
                "guild": "Gardeners",
                "name": "meeting",
                "last_active": 1,
                "messages": [{"text": "do not send"}],
            },
        ]
        self.assertEqual(
            "betty",
            model("choose", {"channels": channels, "current_channel_id": "bob"}),
        )
        _, request, timeout = fixture.calls[0]
        self.assertLessEqual(timeout, 35)
        self.assertTrue(request["metadata"]["yield_to_player"])
        wire = json.dumps(request)
        for private in ("secret message", "do not send", "private game thought"):
            self.assertNotIn(private, wire)
        for unavailable in ("Wait", "made-up channel"):
            fixture.answer = unavailable
            self.assertIsNone(
                model("choose", {"channels": channels, "current_channel_id": "bob"})
            )

    def test_first_visit_inspects_a_channel_without_generating_speech(self):
        fixture = ModelFixture(lambda body: body["metadata"]["observation_choices"][0])
        model = DiscordResidentModel(request=fixture)
        channels = [
            {"id": "x", "name": "gardening", "last_active": 12},
            {"id": "y", "name": "music"},
        ]
        for current in ("", "removed-channel"):
            self.assertEqual(
                "x",
                model("choose", {"channels": channels, "current_channel_id": current}),
            )
            self.assertNotIn(
                "Wait", fixture.calls[-1][1]["metadata"]["observation_choices"]
            )
        requests = len(fixture.calls)
        self.assertEqual("y", model("choose", {"channels": channels[1:]}))
        self.assertEqual(len(fixture.calls), requests)
        fixture.answer = "Wait"
        self.assertIsNone(
            model("choose", {"channels": channels, "current_channel_id": "x"})
        )
        self.assertIn("Wait", fixture.calls[-1][1]["metadata"]["observation_choices"])

    def test_speaking_uses_channel_history_and_numeric_affect_only(self):
        fixture = ModelFixture("Blue would go well with lavender.")
        model = DiscordResidentModel(request=fixture)
        payload = {
            "channel": "garden",
            "messages": [
                {"author": "Jules", "text": "How about blue?"},
                {"author": "Cardinal", "is_self": True, "text": "Tell me more."},
                {"author": "Jules", "text": "Which pot suits lavender?"},
            ],
            "direct": True,
            "other_channels": [{"text": "secret from elsewhere"}],
        }
        self.assertEqual(model("speak", payload), fixture.answer)
        _, req, _ = fixture.calls[0]
        self.assertEqual(
            [m["role"] for m in req["messages"]],
            ["system", "user", "assistant", "user"],
        )
        self.assertIn("Which pot", req["messages"][-1]["content"])
        self.assertEqual(req["metadata"]["resident_brain"]["warmth"], 0.5)
        self.assertNotIn("secret", json.dumps(req))
        self.assertNotIn("felt_needs", json.dumps(req))
        fixture.answer = "PASS"
        self.assertIsNone(model("speak", {"channel": "music", "messages": []}))
        self.assertNotIn("lavender", json.dumps(fixture.calls[-1][1]))

    def test_personal_draft_uses_only_user_context_and_neutral_regulation(self):
        fixture = ModelFixture("Saturday afternoon works.")
        model = DiscordResidentModel(request=fixture)
        result = model(
            "draft",
            {"conversation": "Mira: Saturday?", "direction": "Afternoon works for me"},
        )
        self.assertEqual(result, fixture.answer)
        req = fixture.calls[-1][1]
        turns = str(req["messages"])
        self.assertIn("Saturday?", turns)
        self.assertIn("Afternoon works", turns)
        self.assertNotIn("Cardinal", turns)
        self.assertEqual(fixture.stimuli, [])
        self.assertEqual(set(req["metadata"]["resident_brain"].values()), {0.0})
        with self.assertRaises(ValueError):
            model("draft", {"conversation": " "})

    def test_long_multilingual_inputs_fit_the_native_context(self):
        fixture = ModelFixture("OK")
        model = DiscordResidentModel(request=fixture)
        conversations = [{"author": "A" * 100, "text": "中" * 1500} for _ in range(20)]
        model("speak", {"channel": "f" * 90, "messages": conversations})
        model("draft", {"conversation": "中" * 1600, "direction": "中" * 300})
        for _, req, _ in fixture.calls:
            budget = sum(
                len(m["content"].encode("utf-8")) + 10 for m in req["messages"]
            )
            self.assertLess(budget + req["max_tokens"], 1024)

    def test_external_endpoints_and_credentials_are_rejected(self):
        for base in (
            "https://example.com/v1",
            "http://example.com/v1",
            "http://127.0.0.2.bad.test",
            "http://user:password@127.0.0.1:8083/v1",
            "http://127.0.0.1/v1?token=secret",
        ):
            with self.subTest(base=base), self.assertRaises(ValueError):
                _local_address(base)
        with self.assertRaises(ValueError):
            local_discord_profile(
                SimpleNamespace(base_url="http://example.com/v1"), VECTOR
            )

    def test_unconfigured_or_wrong_model_does_not_fall_back(self):
        class OlderController:
            def __call__(self, url, data=None, *, timeout):
                if url.endswith("/health"):
                    return {"service": "cardinal-courtyard", "model": "other"}
                return {"regulation": VECTOR}

        model = DiscordResidentModel(request=OlderController())
        with self.assertRaisesRegex(RuntimeError, "Reload"):
            model("speak", {"channel": "garden"})
        fixture = ModelFixture("reply")
        model = DiscordResidentModel(request=fixture)
        with patch.object(
            model, "request", side_effect=[fixture.profile, {}, {"model": "wrong"}]
        ):
            with self.assertRaisesRegex(RuntimeError, "different"):
                model("speak", {"channel": "garden"})

    def test_replacement_uses_its_own_model_and_local_endpoint(self):
        endpoint = SimpleNamespace(
            name="Ari",
            model="m2",
            base_url="http://127.0.0.1:9123/v1",
            context_window=1024,
            numeric_brain=False,
            direct_chat=True,
        )
        fixture = ModelFixture("0", local_discord_profile(endpoint, VECTOR))
        model = DiscordResidentModel(request=fixture)
        self.assertEqual(
            model(
                "choose",
                {
                    "channels": [
                        {"id": "one", "name": "art"},
                        {"id": "two", "name": "books"},
                    ]
                },
            ),
            "one",
        )
        url, req, _ = fixture.calls[-1]
        self.assertEqual(url, "http://127.0.0.1:9123/v1/chat/completions")
        self.assertEqual(req["model"], "m2")
        self.assertIn("Current mood", req["messages"][0]["content"])
        self.assertNotIn("private game thought", json.dumps(req))


if __name__ == "__main__":
    unittest.main()
