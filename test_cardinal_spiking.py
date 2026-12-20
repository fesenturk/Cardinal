import unittest

import torch

from cardinal_spiking import PopulationSpikes


class SpikingTransmissionTest(unittest.TestCase):
    def test_imagery_substeps_spend_the_same_game_time(self):
        from unittest.mock import patch, Mock
        from cardinal_connectome import Connectome
        from cardinal_whole_brain import ASSETS

        if not (ASSETS / "manifest.json").exists():
            self.skipTest("Requires the local anatomical graph")
        torch.set_num_threads(1)
        brain = Connectome()
        optic = Mock(direct_activity=True, info={})
        brain.open_imagination = optic
        for pending, dt, expected in (
            (9, 0.20, [0.05] * 4),
            (1, 0.20, [0.05, 0.15]),
            (0, 0.4, [0.20, 0.20]),
            (9, 0.0, [0.0]),
        ):
            optic.pending_updates.return_value = pending
            with patch.object(brain, "advance") as advance:
                brain.step(dt)
            steps = [args.args[1] for args in advance.call_args_list]
            self.assertEqual(len(steps), len(expected))
            for actual, want in zip(steps, expected):
                self.assertAlmostEqual(actual, want)
            self.assertAlmostEqual(sum(steps), dt)

    def test_no_events_no_spike_contribution_at_matched_graded_gain(self):
        tissue = PopulationSpikes(64, 48)
        tissue.advance(torch.zeros(64), 0.2)
        self.assertEqual(int(tissue.totals.sum()), 0)
        rates = torch.full((64,), 0.35)
        enabled = tissue.transmission(rates)
        tissue.projection_enabled = False
        torch.testing.assert_close(enabled, tissue.transmission(rates))
        tissue.advance(rates, 0.2)
        muted = tissue.transmission(rates)
        tissue.projection_enabled = True
        self.assertGreater(int(tissue.totals.min()), 0)
        self.assertTrue(torch.any(tissue.transmission(rates) > muted))

    def test_same_time_with_different_frame_boundaries(self):
        a, b = PopulationSpikes(100, 80), PopulationSpikes(100, 80)
        rates = torch.linspace(0, 1, 100)
        for _ in range(4):
            a.advance(rates, 0.05)
        b.advance(rates, 0.2)
        self.assertTrue(torch.equal(a.totals, b.totals))
        torch.testing.assert_close(a.trace, b.trace)
        torch.testing.assert_close(a.membrane, b.membrane)

    def test_legacy_upgrade_and_exact_resident_restart(self):
        from cardinal_connectome import Connectome
        from cardinal_whole_brain import ASSETS

        if not (ASSETS / "manifest.json").is_file():
            self.skipTest("Requires the local anatomical graph")
        torch.set_num_threads(1)
        brain = Connectome()
        old = brain.save_dynamic()
        old["state"] = {
            k: v for k, v in old["state"].items() if not k.startswith("spiking.")
        }
        old["state"]["rates"].fill_(0.08)
        brain.restore(old)
        torch.testing.assert_close(
            brain.spiking.transmission(brain.rates), old["state"]["rates"]
        )
        self.assertEqual(int(brain.spiking.ticks), 0)
        brain.remember_heard("Lee", "world", 20, "We fixed the roof.")
        self.assertEqual(brain.previous_heard("Rae", "world", 21), "")
        self.assertEqual(brain.previous_heard("Lee", "different", 21), "")
        self.assertEqual(brain.previous_heard("Lee", "world", 3000), "")
        for _ in range(3):
            brain.step(0.2, sensory=(0.6, 0.15, 0.2))
        saved = brain.save_dynamic()
        other = Connectome()
        other.restore(saved)
        self.assertEqual(other.previous_heard("lee", "world", 23), "We fixed the roof.")
        for b in (brain, other):
            b.step(0.2, sensory=(0.2, 0.3, 0.1))
        for key, value in brain.state_dict().items():
            self.assertTrue(torch.equal(value, other.state_dict()[key]), key)
        self.assertFalse(any(k.startswith("spiking.") for k in old["state"]))
