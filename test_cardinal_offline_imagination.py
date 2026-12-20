import http.client
import json
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from cardinal_denoising import CHECKPOINT
from cardinal_visual_circuit import png_bytes
from cardinal_world import Resident
from cardinal_world_serve import CourtyardServer


@unittest.skipUnless(
    CHECKPOINT.exists(), "Requires the resident's trained visual circuit"
)
class OfflineImaginationTests(unittest.TestCase):
    def test_independent_plans_without_clients_and_discard_a_superseded_decision(self):
        calls = []
        second_started = threading.Event()
        finish_second = threading.Event()

        def propose(messages, budget):
            calls.append(messages)
            if len(calls) == 1:
                return "Sketch a sailing boat"
            if len(calls) == 2:
                second_started.set()
                finish_second.wait(12)
                return "Discard this obsolete idea"
            return "Consider the wings of the paper crane"

        class Stimulus:
            def generate_input(self, text, seed):
                return png_bytes(np.full((32, 32, 3), 90, dtype=np.uint8))

            def close(self):
                pass

        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, original_threads)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("cardinal_visual_worker.VisualWorker", Stimulus),
            patch("cardinal_visual_input.semantic_observer", return_value=None),
            patch("cardinal_whole_brain.WholeBrainGraph.accelerate"),
            patch("cardinal_world_serve.cardinal_chat", side_effect=propose),
            CourtyardServer(
                Path(folder) / "resident.pt",
                0,
                key_path=Path(folder) / "test.key",
                open_visual=True,
            ) as server,
        ):
            planner = server.resident_planner
            bridge = server.minecraft
            with bridge.condition:
                planner.interval = 0.75
            try:
                # No viewer, HTTP request, body or Discord heartbeat started this.
                self.assertTrue(second_started.wait(12))
                durable = Resident.load(server.state)
                saved = durable.connectome_state
                self.assertEqual(
                    saved["resident_plans"][-1]["activity"], "Sketch a sailing boat"
                )
                self.assertGreater(saved["steps"], 0)
                self.assertEqual(
                    saved["state"]["rates"].numel(), bridge.connectome.graph.size
                )
                with bridge.condition:
                    self.assertEqual(
                        planner.history[0]["activity"], "Sketch a sailing boat"
                    )
                    optic = bridge.connectome.open_imagination
                    self.assertEqual(optic.own_thought[1], "Sketch a sailing boat")
                    self.assertFalse(bridge.frame)
                    optic.request(
                        "a folded paper crane", "controller suggestion", optic.session
                    )
                    server.use_imagination(changed=True)
                finish_second.set()
                until = time.monotonic() + 15
                while time.monotonic() < until:
                    with bridge.condition:
                        if (
                            planner.history[-1]["activity"]
                            == "Consider the wings of the paper crane"
                        ):
                            break
                    time.sleep(0.1)
                with bridge.condition:
                    goal = planner.history[-1]
                    self.assertEqual(
                        goal["activity"], "Consider the wings of the paper crane"
                    )
                    self.assertIn("thought", goal["scene_routes"])
                    self.assertGreater(goal["peak_rate_change"], 0)
                    self.assertNotIn(
                        "Discard this obsolete idea",
                        [p["activity"] for p in planner.history],
                    )
                    self.assertEqual(
                        set(planner.snapshot(public=True)),
                        {"revision", "first_step", "step"},
                    )
                    self.assertEqual(optic.pinned["subject"], "a folded paper crane")
                self.assertIn("a folded paper crane", calls[-1][0]["content"])
                # A new plan exists in memory, but a fast cycle must not rewrite
                # a full personal checkpoint for every choice.
                self.assertEqual(
                    Resident.load(server.state).connectome_state["resident_plans"][-1][
                        "revision"
                    ],
                    saved["resident_plans"][-1]["revision"],
                )
                with bridge.condition:
                    planner.next_at = time.monotonic() + 60
                    bridge.frame = {"tick": 13}
                    bridge.seen_at = time.monotonic() - 60
                with patch(
                    "cardinal_minecraft.game_clock",
                    side_effect=AssertionError("stale body applied"),
                ):
                    self.assertTrue(bridge.checkpoint(offline_only=True)["saved"])
                fresh = Resident.load(server.state)
                self.assertEqual(fresh.minecraft_clock, durable.minecraft_clock)
                self.assertFalse(fresh.update_connectome(saved))
                current_revision = fresh.connectome_state["resident_plans"][-1][
                    "revision"
                ]
                self.assertGreater(
                    current_revision, saved["resident_plans"][-1]["revision"]
                )

                def reconnect(path):
                    bridge.seen_at = time.monotonic()
                    return fresh

                # Simulate the first new frame arriving after the offline
                # snapshot but while its writer was waiting for the file.
                with (
                    patch.object(Resident, "load", side_effect=reconnect),
                    patch.object(Resident, "save") as write,
                ):
                    self.assertFalse(bridge.checkpoint(offline_only=True)["saved"])
                    self.assertFalse(bridge.checkpoint(offline_only=True)["saved"])
                    write.assert_not_called()
            finally:
                finish_second.set()

    def test_manager_can_suggest_read_replace_and_release_without_game_or_discord_turns(
        self,
    ):
        calls = []

        class Stimulus:
            def generate_input(self, text, seed):
                calls.append(text)
                return png_bytes(np.full((32, 32, 3), (56, 74, 93), dtype=np.uint8))

            def close(self):
                pass

        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, original_threads)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("cardinal_visual_worker.VisualWorker", Stimulus),
            patch("cardinal_visual_input.semantic_observer", return_value=None),
            patch(
                "cardinal_world_serve.cardinal_chat",
                return_value="Imagine the river beyond the bridge",
            ),
            patch("cardinal_whole_brain.WholeBrainGraph.accelerate"),
            patch.object(CourtyardServer, "resting_interval", 0.5),
            CourtyardServer(
                Path(folder) / "resident.pt",
                0,
                key_path=Path(folder) / "test.key",
                open_visual=True,
            ) as server,
        ):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:

                def request(route, body=None):
                    client = http.client.HTTPConnection(
                        "127.0.0.1", server.server_port, timeout=20
                    )
                    try:
                        client.request(
                            "GET" if body is None else "POST",
                            route,
                            json.dumps(body) if body is not None else None,
                            {
                                "Content-Type": "application/json",
                                "Origin": f"http://127.0.0.1:{server.server_port}",
                            },
                        )
                        response = client.getresponse()
                        return response.status, response.read()
                    finally:
                        client.close()

                def activity():
                    status, packet = request("/brain/activity")
                    self.assertEqual(status, 200)
                    (size,) = struct.unpack_from("<I", packet)
                    return json.loads(packet[4 : 4 + size])

                status, response = request(
                    "/brain/imagine", {"subject": "A woodcut of a bridge"}
                )
                self.assertEqual(status, 202, response)
                job = json.loads(response)["request"]
                deadline = time.monotonic() + 45
                while True:
                    state = activity()
                    dream = state["open_imagination"]
                    if dream.get("status") == dream.get("sensory_status") == "Ready":
                        break
                    if time.monotonic() >= deadline:
                        self.fail(str(dream))
                    time.sleep(0.25)
                self.assertFalse(state["connected"])
                self.assertTrue(state["imagination_available"])
                self.assertTrue(dream["controller_focus"])
                self.assertEqual(calls, ["A woodcut of a bridge"])
                self.assertEqual(
                    set(dream["scene_attention"]["paths"]), {"thought", "image"}
                )
                self.assertFalse(server.minecraft.frame)
                self.assertIsNone(dream["resident_eye"])
                for path in (
                    "/brain/daydream.png",
                    "/brain/daydream-signal.npz",
                    "/brain/visual-exposure.png?kind=imagination",
                ):
                    status, blob = request(
                        path + ("&" if "?" in path else "?") + f"id={job}"
                    )
                    self.assertEqual(status, 200, path)
                    self.assertTrue(blob)
                self.assertEqual(request("/brain/visual-exposure.png?kind=eye")[0], 204)
                self.assertEqual(request("/brain/retina")[0], 204)
                self.assertEqual(
                    request("/brain/imagine", {"subject": "", "recall_view": True})[0],
                    400,
                )

                first_step = state["steps"]
                held_png = request(f"/brain/daydream.png?id={job}")[1]
                deadline = time.monotonic() + 8
                while activity()["steps"] == first_step:
                    if time.monotonic() >= deadline:
                        self.fail("The resting circuit stalled on a completed image")
                    time.sleep(0.1)
                self.assertEqual(held_png, request(f"/brain/daydream.png?id={job}")[1])
                self.assertEqual(calls, ["A woodcut of a bridge"])

                bridge = server.minecraft
                status, packet = request("/brain/regions")
                self.assertEqual(status, 200)
                initial_sample = json.loads(packet)
                self.assertTrue(initial_sample["available"])
                with bridge.condition:
                    parked_step = bridge.connectome.steps
                # Leave the controller completely unobserved; no application or
                # Minecraft frame is required to keep its resident thinking.
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    time.sleep(0.2)
                    with bridge.condition:
                        if (
                            bridge.connectome.steps > parked_step
                            and server.resident_planner.history
                        ):
                            break
                status, packet = request("/brain/regions")
                fresh_sample = json.loads(packet)
                self.assertEqual(status, 200)
                self.assertGreater(fresh_sample["step"], initial_sample["step"])
                self.assertGreater(
                    fresh_sample["sampled_at"], initial_sample["sampled_at"]
                )
                self.assertEqual(
                    fresh_sample["step"], fresh_sample["region_activity"]["step"]
                )
                self.assertEqual(
                    fresh_sample["step"], fresh_sample["motor_output"]["step"]
                )
                with bridge.condition:
                    self.assertGreater(bridge.connectome.steps, parked_step)
                    plan = server.resident_planner.snapshot()
                    self.assertEqual(
                        plan["activity"], "Imagine the river beyond the bridge"
                    )
                    self.assertIn("thought", plan["scene_routes"])
                    self.assertGreaterEqual(
                        bridge.connectome.language_counts["intention"], 1
                    )
                    self.assertEqual(
                        bridge.connectome.save_dynamic()["resident_plans"][-1][
                            "revision"
                        ],
                        plan["revision"],
                    )
                    parked_step = bridge.connectome.steps
                    bridge.frame = {"tick": 4}
                    bridge.seen_at = time.monotonic()
                    server.use_imagination(changed=True)
                deadline = time.monotonic() + 6
                while time.monotonic() < deadline:
                    time.sleep(0.15)
                    with bridge.condition:
                        if bridge.connectome.steps > parked_step:
                            break
                with server.minecraft.condition:
                    self.assertGreater(bridge.connectome.steps, parked_step)
                    self.assertEqual(
                        bridge.connectome.motor_output["step"], bridge.connectome.steps
                    )
                    optic = server.minecraft.connectome.open_imagination
                    optic.prepare("mansion-session", 4, None, world_id="mansion")
                    self.assertEqual(optic.serial, job)
                    self.assertEqual(optic.pinned["session"], "mansion-session")
                    bridge.frame = {}
                    bridge.seen_at = 0.0

                status, response = request(
                    "/brain/imagine", {"subject": "A distant lighthouse"}
                )
                self.assertEqual(status, 202, response)
                self.assertNotEqual(json.loads(response)["request"], job)
                self.assertEqual(request(f"/brain/daydream.png?id={job}")[0], 204)
                self.assertEqual(request("/brain/imagine", {"subject": ""})[0], 200)
                self.assertFalse(activity()["open_imagination"].get("controller_focus"))
                deadline = time.monotonic() + 25
                while True:
                    dream = activity()["open_imagination"]
                    if (
                        not dream.get("controller_focus")
                        and dream.get("sensory_status") == "Ready"
                    ):
                        break
                    if time.monotonic() >= deadline:
                        self.fail(str(dream))
                    time.sleep(0.25)
                self.assertNotEqual(dream["id"], job)
                self.assertEqual(dream["eye_updates"], 0)
                self.assertEqual(calls[-1], dream["subject"])
                self.assertFalse(server.minecraft.frame)

                circuit = server.minecraft.connectome
                advance = circuit.advance
                failed = threading.Event()

                def interrupt_once(*args):
                    if not failed.is_set():
                        failed.set()
                        raise RuntimeError("test interruption")
                    return advance(*args)

                with (
                    patch.object(circuit, "advance", side_effect=interrupt_once),
                    self.assertLogs("cardinal_world_serve", "ERROR"),
                ):
                    status, response = request(
                        "/brain/imagine", {"subject": "A red canoe"}
                    )
                    self.assertEqual(status, 202, response)
                    self.assertTrue(failed.wait(8))
                    deadline = time.monotonic() + 25
                    while True:
                        dream = activity()["open_imagination"]
                        if (
                            dream.get("status")
                            == dream.get("sensory_status")
                            == "Ready"
                        ):
                            break
                        if time.monotonic() >= deadline:
                            self.fail(str(dream))
                        time.sleep(0.25)
                    self.assertEqual(dream["subject"], "A red canoe")
                    self.assertTrue(dream["controller_focus"])
                    self.assertEqual(dream["failed_attempts"], 1)
            finally:
                server.shutdown()
                thread.join()
