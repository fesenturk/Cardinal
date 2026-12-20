import http.client
import json
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from cardinal_connectome import Connectome
from cardinal_world_serve import Handler


class MeasuredMovementTests(unittest.TestCase):
    def test_measured_axes_reach_trace_without_locations(self):
        from cardinal_discord_model import body_evidence, clean_trace
        from cardinal_minecraft import MinecraftBridge
        from cardinal_world import Resident
        from minecraft.remote_body import GameBodies

        with TemporaryDirectory() as folder:
            state = Path(folder) / "resident.pt"
            Resident().save(state)
            bridge = MinecraftBridge(
                state, threading.Lock(), Path(folder) / "key", generate=lambda *_: ""
            )
            try:
                game = GameBodies(bridge)
                session = str(uuid4())
                game.dispatch(
                    "claim",
                    dict(session=session, account="Fixture", profile_id=str(uuid4())),
                    remote=True,
                )
                initial = dict(
                    session=session,
                    world_id=str(uuid4()),
                    place="test",
                    day=True,
                    rain=False,
                    mara=False,
                    players=0,
                    health=20,
                    body_type="player",
                    x=101.0,
                    y=64.0,
                    z=-289.0,
                    tick=100,
                )

                def frame(**changes):
                    game.dispatch("frame", {**initial, **changes}, remote=True)
                    return body_evidence(bridge, True)["motor"].get("movement")

                self.assertIsNone(frame())
                expected = dict(
                    x=0.25,
                    y=-0.125,
                    z=-0.5,
                    unit="blocks/tick",
                    from_tick=100,
                    to_tick=104,
                )
                self.assertEqual(frame(tick=104, x=102.0, y=63.5, z=-291.0), expected)
                trace = clean_trace(
                    {
                        **body_evidence(bridge, True),
                        "conditioning": "numeric",
                        "regulation": bridge.connectome.regulation,
                    }
                )
                self.assertEqual(trace["motor"]["movement"], expected)
                self.assertNotIn("101.", json.dumps(trace["motor"]))
                self.assertFalse(body_evidence(bridge, False)["motor"])
                with patch(
                    "cardinal_discord_model.time.monotonic",
                    return_value=bridge.seen_at + 3,
                ):
                    self.assertNotIn("movement", body_evidence(bridge, True)["motor"])
                self.assertIsNone(frame(tick=108, x=4000.0))
                self.assertIsNone(frame(tick=112, x=4000.0, respawned=True))
                self.assertIsNone(frame(tick=113, x=4000.0, health=0))
                self.assertIsNone(frame(tick=114, x=4000.0))
                self.assertEqual(frame(tick=118, x=4000.0)["x"], 0.0)
                game.dispatch("release", {"session": session}, remote=True)
                self.assertNotIn("measured_movement", bridge.frame)
                self.assertEqual(bridge.seen_at, 0.0)
            finally:
                bridge.close()
                bridge.worker.join(5)


class DiscordCircuitTests(unittest.TestCase):
    def test_bilateral_cortical_activity_changes_lateral_motor_intent_without_a_body(
        self,
    ):
        from cardinal_motor_output import checked_output

        circuit = Connectome()
        for side, sign in ((0, 1), (1, -1)):
            drive = torch.zeros_like(circuit.rates)
            drive[circuit.graph.fly_count + circuit.precentral_lr[side]] = 1.0
            circuit.advance(drive, 0.15)
            self.assertGreater(sign * circuit.motor_output["x"], 0.0)
            self.assertIsNotNone(checked_output(circuit.motor_output, circuit.steps))
        circuit.advance(torch.zeros_like(drive), 0.0)
        self.assertIsNone(circuit.motor_output)

    @classmethod
    def setUpClass(cls):
        original_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        cls.circuit = Connectome()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.minecraft = SimpleNamespace(
            connectome=cls.circuit,
            frame=None,
            motor={},
            endpoint=None,
            seen_at=0.0,
            condition=threading.Condition(),
            authorized=lambda token: token == "test-local",
        )
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def request(self, text, addressed, key="test-local"):
        return self.post(
            "/brain/discord/turn", {"text": text, "addressed": addressed}, key
        )

    def post(self, path, data, key="test-local"):
        client = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_port, timeout=20
        )
        try:
            client.request(
                "POST",
                path,
                json.dumps(data),
                {"Content-Type": "application/json", "X-Cardinal-Bridge": key},
            )
            reply = client.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            client.close()

    def test_live_regions_follow_idle_tissue_and_freeze_the_reply_sample(self):
        from concurrent.futures import ThreadPoolExecutor
        from cardinal_region_activity import region_activity

        def read():
            client = http.client.HTTPConnection(
                "127.0.0.1", self.server.server_port, timeout=5
            )
            try:
                client.request("GET", "/brain/regions")
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                return json.loads(response.read())
            finally:
                client.close()

        circuit = Connectome()
        bridge = self.server.minecraft
        with (
            patch.object(bridge, "connectome", circuit),
            patch(
                "cardinal_region_activity.region_activity", wraps=region_activity
            ) as measure,
        ):
            self.assertEqual(
                read(),
                dict(available=False, step=0, sampled_at=None, region_activity=None),
            )
            self.assertEqual(measure.call_count, 0)
            self.assertIsNone(bridge.frame)
            with bridge.condition:
                circuit.advance(
                    torch.full_like(circuit.rates, 0.2), circuit.spiking.microstep
                )
            with ThreadPoolExecutor(max_workers=4) as pool:
                samples = [f.result() for f in [pool.submit(read) for _ in range(4)]]
            first = samples[0]
            self.assertTrue(all(sample == first for sample in samples))
            self.assertTrue(first["available"])
            self.assertEqual(first["sampled_at"], circuit.regional_sample_at)
            self.assertEqual(circuit.steps, 1)
            self.assertEqual(first["region_activity"]["step"], 1)
            self.assertEqual(first["motor_output"]["step"], 1)
            self.assertTrue(
                all(
                    first["region_activity"][region]["units"] > 0
                    for region in ("fly", "human", "h01")
                )
            )
            self.assertEqual(measure.call_count, 1)
            status, turn = self.request("hello", True)
            self.assertEqual(status, 200)
            self.assertEqual(read()["region_activity"], turn["region_activity"])
            self.assertEqual(read()["motor_output"], turn["motor_output"])
            self.assertFalse(turn["body_connected"])
            self.assertEqual(measure.call_count, 2)
            with bridge.condition:
                circuit.advance(
                    torch.zeros_like(circuit.rates), circuit.spiking.microstep
                )
            self.assertEqual(read()["region_activity"]["step"], 3)
            self.assertEqual(turn["region_activity"]["step"], 2)
            self.assertEqual(turn["motor_output"]["step"], 2)
            self.assertEqual(read()["motor_output"]["step"], 3)
            with bridge.condition:
                circuit.reset_frame_inputs()
            self.assertIsNone(read()["region_activity"])
            self.assertEqual(measure.call_count, 3)

    def test_private_presence_advertises_only_discord_opportunities(self):
        from cardinal_resident_plan import ResidentPlanner

        before = self.circuit.steps
        planner = ResidentPlanner(self.circuit)
        with (
            patch.object(self.server, "resident_planner", planner, create=True),
            patch.object(self.server, "planning_wake", threading.Event(), create=True),
        ):
            self.assertEqual(self.post("/brain/discord/presence", {}, "wrong")[0], 403)
            self.assertEqual(
                self.post("/brain/discord/presence", {"text": "unwanted"})[0], 400
            )
            self.assertEqual(planner.discord_until, 0.0)
            now = time.monotonic()
            self.assertEqual(self.post("/brain/discord/presence", {}), (200, {}))
            self.assertGreaterEqual(planner.discord_until, now + 179)
            self.assertTrue(self.server.planning_wake.is_set())
            self.assertEqual(
                self.post(
                    "/brain/discord/presence", {"channels": 3, "active_channels": 1}
                ),
                (200, {}),
            )
            self.assertEqual(planner.discord, {"channels": 3, "active_channels": 1})
            self.assertEqual(self.circuit.steps, before)

    def test_face_reads_current_emotion_without_advancing_the_brain(self):
        before = self.circuit.steps
        client = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_port, timeout=5
        )
        try:
            client.request("GET", "/brain/face")
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(
                json.loads(response.read()),
                {
                    "available": bool(self.circuit.emotions),
                    "step": before,
                    "emotions": self.circuit.emotions,
                    "regulation": self.circuit.regulation,
                },
            )
            self.assertEqual(self.circuit.steps, before)
        finally:
            client.close()

    def test_private_imagery_reaches_discord_regulation_without_a_camera(self):
        from cardinal_neural_imagination import NeuralImagination

        optic = NeuralImagination(self.circuit.graph, self.circuit.visual.population)
        self.addCleanup(optic.close)
        with (
            patch.object(self.circuit, "open_imagination", optic),
            patch.object(self.server, "use_imagination", create=True),
        ):
            subject = "A blue heron waiting beneath a willow tree."
            job = optic.request(subject, "controller suggestion", "private-test")
            deadline = time.monotonic() + 20
            while (
                optic.cue is None
                and optic.info.get("status") != "Unavailable"
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            self.assertIsNotNone(optic.cue, optic.info.get("error"))
            for _ in range(job["total_updates"]):
                code, profile = self.request("", False)
                self.assertEqual(code, 200)
            self.assertFalse(profile["body_connected"])
            self.assertEqual(profile["regulation"], self.circuit.regulation)
            self.assertEqual(optic.info["status"], "Ready")
            feedback = profile["imagery_feedback"]
            self.assertEqual(feedback["episode"], job["id"])
            self.assertEqual(set(feedback["paths"]), {"thought", "image"})
            for route, effect in feedback["paths"].items():
                self.assertEqual(
                    effect["step"], optic.attention.receipts[route]["step"]
                )
                self.assertGreater(effect["peak_rate_change"], 0.0)
            self.assertNotIn(subject, json.dumps(profile))
            optic.resume()
            code, released = self.request("", False)
            self.assertEqual(code, 200)
            self.assertNotIn("imagery_feedback", released)

    def test_private_utterance_advances_live_tissue_once_and_reads_its_weights(self):
        from cardinal_regulation import social_probabilities
        from cardinal_social_pragmatics import clause_tone, probability
        from embodied_evidence import entailment_pair
        from embodied_policy import vector

        step = self.circuit.steps
        self.assertEqual(self.request("hello", True, key="wrong")[0], 403)
        self.assertEqual(self.request("", True)[0], 400)
        self.assertEqual(self.request("x" * 2001, False)[0], 400)
        self.assertEqual(step, self.circuit.steps)
        # Warm constant model/template caches before checking per-message caches.
        from cardinal_regulation import appraisal_templates

        appraisal_templates()
        text_caches = (
            vector,
            probability,
            social_probabilities,
            clause_tone,
            entailment_pair,
        )
        before = [fn.cache_info() for fn in text_caches]
        message = "My friend is coming home and I am so happy."
        before_happiness = self.circuit.happiness.clone()
        code, profile = self.request(message, True)
        self.assertEqual(code, 200)
        self.assertEqual(before, [fn.cache_info() for fn in text_caches])
        self.assertNotIn(message, json.dumps(profile))
        self.assertFalse(profile["body_connected"])
        self.assertEqual(step + 1, profile["neuro_step"])
        regions = profile["region_activity"]
        self.assertEqual(regions["step"], profile["neuro_step"])
        self.assertEqual(regions["window_ms"], 50.0)
        face = profile["face_state"]
        self.assertEqual(
            face,
            dict(
                step=regions["step"],
                emotions=self.circuit.emotions,
                regulation=self.circuit.regulation,
            ),
        )
        from cardinal_region_activity import _registers

        split = self.circuit.graph.fly_count
        for key, rates, events, register in zip(
            ("fly", "human", "h01"),
            (self.circuit.fly_rates, self.circuit.human_rates, self.circuit.h01.rates),
            (
                self.circuit.spiking.events[:split],
                self.circuit.spiking.events[split:],
                self.circuit.h01.spikes.events,
            ),
            _registers(self.circuit.graph),
            strict=True,
        ):
            group = regions[key]
            self.assertEqual(group["units"], len(rates))
            self.assertEqual(group["firing"], int(events.count_nonzero()))
            self.assertAlmostEqual(
                group["mean_rate"], float(rates.double().mean()), places=6
            )
            self.assertGreater(len(group["regions"]), 0)
            names, ids, _ = register
            prior = float("inf")
            for row in group["regions"]:
                selected = ids == names.index(row["name"])
                self.assertEqual(row["units"], int(selected.sum()))
                self.assertEqual(row["firing"], int(events[selected].count_nonzero()))
                self.assertAlmostEqual(
                    row["mean_rate"], float(rates[selected].double().mean()), places=6
                )
                self.assertLessEqual(row["mean_rate"], prior)
                prior = row["mean_rate"]
        from cardinal_regulation import regulate
        import math

        for mode, fields in (
            ("without_fly", ("fly",)),
            ("without_human", ("human", "h01")),
            ("full", ()),
        ):
            paths = {
                k: {**values, **dict.fromkeys(fields, 0.0)}
                for k, values in profile["pathways"].items()
            }
            physical = [
                min(
                    1.0,
                    0.5 * (paths[k]["fly"] + paths[k]["human"])
                    + 0.38 * paths[k]["h01"],
                )
                for k in ("reward", "loss", "aversion")
            ]
            emotions, expected = regulate(paths, before_happiness, physical)
            expected["happiness"] = round(
                float(
                    before_happiness.lerp(
                        before_happiness.new_tensor(emotions["joy"]),
                        -math.expm1(-0.05 / 22),
                    )
                ),
                5,
            )
            expected["cortical_salience"] = (
                0.0
                if mode == "without_human"
                else self.circuit.regulation["cortical_salience"]
            )
            measured = (
                profile["regulation"]
                if mode == "full"
                else profile["regulation_ablations"][mode]
            )
            self.assertEqual(measured, expected)
        window = profile["fired_synapses"]
        self.assertTrue(window["available"])
        self.assertFalse(window["stale"])
        self.assertEqual(window["step"], profile["neuro_step"])
        self.assertAlmostEqual(window["window_ms"], 50.0)
        self.assertEqual(window, self.circuit.fired_synapses())
        self.assertGreater(window["sampled_count"], 0)
        self.assertLessEqual(window["sampled_count"], window["sample_limit"])
        _, _, _, _, matrix, release, spikes = self.circuit._spike_window
        columns = matrix.col_indices().numpy()
        self.assertEqual(
            window["coordinate_bounds"], self.circuit.graph.coordinate_bounds
        )
        for edge in window["edges"]:
            source, target = edge["source"], edge["target"]
            for node, key in ((source, "source_xyz"), (target, "target_xyz")):
                np.testing.assert_array_equal(
                    edge[key], self.circuit.graph.position[node]
                )
                bounds = window["coordinate_bounds"][
                    "fly" if node < window["fly_nodes"] else "human"
                ]
                self.assertTrue(np.all(np.asarray(edge[key]) >= bounds["min"]))
                self.assertTrue(np.all(np.asarray(edge[key]) <= bounds["max"]))
            start, end = matrix.crow_indices()[target : target + 2].tolist()
            offsets = np.flatnonzero(columns[start:end] == source)
            self.assertTrue(
                any(
                    float(matrix.values()[start + int(i)]) == edge["weight"]
                    for i in offsets
                )
            )
            self.assertGreater(int(spikes[source]), 0)
            self.assertEqual(int(spikes[source]), edge["source_spikes"])
            self.assertEqual(float(release[source]), edge["release"])
            self.assertEqual(float(release[source] * edge["weight"]), edge["current"])
        heard = self.circuit.language_counts["heard"]
        self.assertEqual(self.request("", False)[1]["neuro_step"], step + 2)
        self.assertEqual(self.circuit.language_counts["heard"], heard)
        with patch(
            "cardinal_connectome.time.monotonic", return_value=time.monotonic() + 13
        ):
            self.assertTrue(self.circuit.fired_synapses()["stale"])
            self.assertEqual(self.circuit.fired_synapses()["edges"], [])
        self.circuit.spiking.projection_enabled = False
        try:
            inactive = self.request("", False)[1]["fired_synapses"]
            self.assertFalse(inactive["available"])
            self.assertEqual(inactive["edges"], [])
        finally:
            self.circuit.spiking.projection_enabled = True
