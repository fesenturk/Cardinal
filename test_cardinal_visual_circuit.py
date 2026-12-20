"""Causal and signal-provenance checks on the actual hybrid neural graph."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from cardinal_visual_circuit import (
    SYNAPSES,
    PULSE,
    STEPS,
    cue_activity,
    integrate_currents,
    pixels,
)


class EyeRecognitionTests(unittest.TestCase):
    def test_idle_worker_releases_and_next_thought_produces_another_stimulus(self):
        from threading import Event
        from cardinal_visual_input import VisualInput
        from cardinal_visual_circuit import png_bytes

        workers = []

        class Worker:
            def __init__(self):
                self.released = Event()
                workers.append(self)

            def generate_input(self, thought, seed):
                return png_bytes(np.full((8, 8, 3), seed, dtype=np.uint8))

            def close(self):
                self.released.set()

        with (
            patch("cardinal_visual_input.RetinocorticalPath"),
            patch.object(VisualInput, "idle_worker_seconds", 0.02),
        ):
            visual = VisualInput(None, (), worker_factory=Worker)
            try:
                for seed in (20, 90):
                    visual.request(seed, "a new landscape", seed)
                    with visual.condition:
                        self.assertTrue(
                            visual.condition.wait_for(
                                lambda: (
                                    visual.stimulus is not None
                                    and visual.stimulus[0] == seed
                                ),
                                2,
                            )
                        )
                        self.assertEqual(int(visual.stimulus[1][0, 0, 0]), seed)
                    self.assertTrue(workers[-1].released.wait(2))
                self.assertEqual(len(workers), 2)
            finally:
                visual.close()
                visual.thread.join(2)

    def test_center_fixation_uses_native_pixels_independently_of_whole_view(self):
        from cardinal_visual_input import PictureUnderstanding

        class ChannelMeans:
            def run(self, outputs, inputs):
                return [inputs["pixel_values"].mean(axis=(2, 3))]

        observer = PictureUnderstanding.__new__(PictureUnderstanding)
        observer.vision = ChannelMeans()
        names = ("red", "green", "blue")
        observer.features = dict(zip(names, np.eye(3, dtype=np.float32)))
        first = np.full((720, 1280, 3), (180, 10, 10), dtype=np.uint8)
        second = np.full_like(first, (10, 10, 180))
        for frame in (first, second):
            frame[136:584, 416:864] = (10, 190, 10)
        scene_a, focus_a = observer.scores(first, names, fixation=True)
        scene_b, focus_b = observer.scores(second, names, fixation=True)
        self.assertEqual((scene_a.argmax().item(), scene_b.argmax().item()), (0, 2))
        torch.testing.assert_close(focus_a, focus_b)
        self.assertEqual(focus_a.argmax().item(), 1)


@unittest.skipUnless(SYNAPSES.exists(), "Requires trained visual synapses")
class DirectVisualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cardinal_connectome import Connectome
        from cardinal_internal_imagination import InternalImagination

        torch.set_num_threads(1)
        cls.brain = Connectome()
        cls.world = InternalImagination(cls.brain.graph, cls.brain.visual.population)
        cls.brain.open_imagination = cls.world
        cls.c = cls.world.circuit
        cls.drive = torch.zeros_like(cls.brain.rates)
        eyes = np.load(SYNAPSES.parent / "training/resident-eyes.npz")
        for i, image in enumerate(eyes["rgb"][-10:]):
            cls.c.receive("audit", dict(tick=i * 20, rgb=image.tobytes()))
            for _ in range(3):
                cls.brain.advance(cls.drive, 0.17)
        cls.base = {k: v.clone() for k, v in cls.brain.state_dict().items()}
        cls.cue = cue_activity("monkey", cls.c.data)[0]

    @classmethod
    def tearDownClass(cls):
        cls.world.close()

    def episode(self, mode="cue", *, intervention=None):
        b, c, w = self.brain, self.c, self.world
        b.load_state_dict(self.base)
        with w.condition:
            w.begin("private test cue", "lab", "audit", mode)
            c.start(mode, self.cue.clone() if mode == "cue" else None)
        with patch(
            "socket.socket.connect",
            side_effect=AssertionError("external service called during rollout"),
        ):
            for step in range(STEPS):
                if step == PULSE:
                    self.assertIsNone(c.cue)
                    self.assertIsNone(c.recall)
                    if intervention == "impulse":
                        b.apply_impulse(c.features[:36], 0.75)
                    if intervention == "colour impulse":
                        b.apply_impulse(c.rgb[0, :4, :].flatten(), 0.62)
                    if intervention == "replace camera":
                        c.eye = 1 - c.eye
                w.tick = step
                b.advance(self.drive, 0.17)
        return {k: v.copy() for k, v in w.signal.items()}

    def test_current_replay_includes_a_measured_phasic_input(self):
        data = self.episode(intervention="colour impulse")
        self.assertGreater(np.abs(data["phasic_input"]).sum(), 1.0)
        measured = data["rates"][data["rgb_indices"]]
        replay = integrate_currents(
            data["initial_rgb_rates"],
            data["postsynaptic_current"],
            data["integration_gain"],
            data["phasic_input"],
        )
        np.testing.assert_array_equal(pixels(measured), pixels(replay))
        self.assertLess(float(np.abs(replay - measured).max()), 1e-6)
        self.assertEqual(int(pixels(np.zeros_like(measured)).max()), 0)
        from cardinal_visual_readout import from_connections

        # A standalone readout cannot use stored pixels, postsynaptic sums or even the final graph.
        independent = {
            k: v
            for k, v in data.items()
            if k
            not in (
                "rates",
                "spike_trace",
                "frames",
                "postsynaptic_current",
                "anatomical_current",
                "learned_visual_current",
            )
        }
        via_edges = from_connections(independent)
        np.testing.assert_allclose(via_edges, data["frames"], atol=1.0e-6)
        np.testing.assert_array_equal(pixels(via_edges[-1]), pixels(measured))

    def test_internal_feature_stimulation_changes_the_scene_after_cue_removal(self):
        a = self.episode()
        b = self.episode(intervention="impulse")
        np.testing.assert_array_equal(a["frames"][:PULSE], b["frames"][:PULSE])
        self.assertGreater(
            np.abs(a["frames"][PULSE:] - b["frames"][PULSE:]).mean() * 255, 0.5
        )

    def test_uncued_activity_is_repeatable_and_disconnected_from_camera_and_text(self):
        with patch(
            "cardinal_internal_imagination.cue_activity",
            side_effect=AssertionError("unexpected words"),
        ):
            first = self.episode("autonomous")
            other = self.episode("autonomous", intervention="replace camera")
        np.testing.assert_array_equal(first["frames"], other["frames"])
        self.assertTrue((first["input_sources"] == "none").all())
        self.assertGreater(
            np.abs(first["frames"][-1] - first["frames"][0]).mean() * 255, 1.0
        )


if __name__ == "__main__":
    unittest.main()
