"""Check native EOS projection and reference isolation with a real HF decoder."""

from pathlib import Path
import tempfile
import unittest

import torch
from simulation_training.hf_backend import Adapter, replay_distribution
from simulation_training.test_hf_backend import make_base


class LearnedBoundaryTests(unittest.TestCase):
    def test_only_end_logit_changes_and_reference_remains_exact(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path) / "base"
            make_base(root, "llama")
            adapter = Adapter(
                dict(model=str(root), device="cpu", max_length=40, rank=2)
            )
            prompt = [{"role": "user", "content": "at gate"}]
            before = adapter.next_logits(prompt)
            original = adapter.next_logits(prompt, adapted=False)
            end = adapter.tokenizer.eos_token_id
            width = adapter.embedding.weight.shape[-1]
            adapter.set_turn_boundary(
                dict(
                    ids=torch.tensor([end]),
                    weight=torch.zeros(1, width),
                    bias=torch.tensor([3.0]),
                )
            )
            expected = before.clone()
            expected[end] += 3.0
            torch.testing.assert_close(adapter.next_logits(prompt), expected)
            torch.testing.assert_close(
                adapter.next_logits(prompt, adapted=False), original, rtol=0, atol=0
            )
            adapter.retained_base = True
            torch.testing.assert_close(
                adapter.next_logits(prompt, {"joy": 0.8}), expected, rtol=0, atol=0
            )
            torch.testing.assert_close(
                adapter.next_logits(prompt, {"joy": 0.8}, adapted=False),
                original,
                rtol=0,
                atol=0,
            )
            adapter.set_turn_boundary(None)
            torch.testing.assert_close(
                adapter.next_logits(prompt), before, rtol=0, atol=0
            )

    def test_replay_distribution_detects_a_changed_opening(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path) / "base"
            make_base(root, "llama")
            adapter = Adapter(
                dict(model=str(root), device="cpu", max_length=40, rank=2)
            )
            row = dict(
                messages=[dict(role="user", content="at gate")],
                chosen="wait",
                rejected="approach",
            )
            pair = adapter.encode_pair(row)
            reference = replay_distribution(adapter, pair, adapted=False)
            with torch.no_grad():
                kl, flip = replay_distribution(adapter, pair, reference)
                self.assertLess(float(kl.abs()), 1e-6)
                self.assertEqual(float(flip), 0)
                end = adapter.tokenizer.eos_token_id
                adapter.set_turn_boundary(
                    dict(
                        ids=torch.tensor([end]),
                        weight=torch.zeros(1, 24),
                        bias=torch.tensor([50.0]),
                    )
                )
                kl, flip = replay_distribution(adapter, pair, reference)
                self.assertGreater(float(kl), 1)
                self.assertGreater(float(flip), 0)


if __name__ == "__main__":
    unittest.main()
