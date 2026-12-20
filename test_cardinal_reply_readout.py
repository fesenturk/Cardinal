import unittest
from unittest.mock import patch

import torch

from cardinal_serve import ReplyReadoutProbe


class TinyReadout:
    def __init__(self):
        self.physiology = torch.tensor([0.35])
        self.calls = 0

    def set_physiology(self, values):
        self.physiology = torch.tensor([values[0]])

    def readout(self, hidden, cache):
        self.calls += 1
        return hidden.flatten() + self.physiology * torch.tensor([1.0, -1.0])


class ReplyReadoutTests(unittest.TestCase):
    def test_matched_comparison_preserves_the_reply_and_uses_only_emitted_positions(
        self,
    ):
        from cardinal_regulation import AXES

        model = TinyReadout()
        full = dict.fromkeys(AXES, 0.0)
        full.update(valence=0.35, arousal=0.5)
        vectors = {
            "without_fly": full.copy(),
            "without_human": dict.fromkeys(AXES, 0.0),
        }

        def direction(_, vector):
            return torch.tensor([0.0, vector["arousal"]])

        original = model.physiology
        with patch("cardinal_regulation.decoder_direction", direction):
            probe = ReplyReadoutProbe(model, vectors, full)
        self.assertIs(model.physiology, original)
        hidden = torch.tensor([[1.0, 2.0]])
        logits = model.readout(hidden + hidden.norm() * direction(model, full), {})
        unchanged = logits.clone()
        stats = {}
        for seen in range(12):
            stats["completion_tokens"] = seen
            probe.observe(model, hidden, {}, logits, stats)
        # 11 tokens emitted: position 12 was an EOS prediction and must be omitted.
        report = probe.result()
        self.assertEqual(report["positions"], [1, 4])
        self.assertEqual(report["method"], "readout_ablation_tv_v1")
        self.assertEqual(report["without_fly"], 0.0)
        expected = (
            logits.softmax(-1) - hidden.flatten().softmax(-1)
        ).abs().sum().item() / 2
        self.assertAlmostEqual(report["without_human"], expected, places=6)
        self.assertEqual(model.calls, 7)
        self.assertIs(model.physiology, original)
        torch.testing.assert_close(logits, unchanged)

    def test_partial_configuration_error_restores_live_state(self):
        from cardinal_regulation import AXES

        model = TinyReadout()
        original = model.physiology
        full = dict.fromkeys(AXES, 0.0)
        with patch(
            "cardinal_regulation.decoder_direction", return_value=torch.zeros(2)
        ):
            with self.assertRaisesRegex(ValueError, "same axes"):
                ReplyReadoutProbe(
                    model, {"without_fly": full, "without_human": {}}, full
                )
        self.assertIs(model.physiology, original)


if __name__ == "__main__":
    unittest.main()
