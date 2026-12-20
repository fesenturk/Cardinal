"""Unit tests for TopDownVisualProjector and SharedVisualCortex (CPU stubs)."""

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from cardinal_visual_cortex import LATENT_SCALE, SharedVisualCortex
from cardinal_visual_projector import TopDownVisualProjector


class _StubTokenizer:
    def encode(self, text):
        return [10 + (ord(c) % 50) for c in text[:16]] or [10]


class _StubLex:
    def __init__(self, width=7936):
        self.width = width

    def read(self, name, ids):
        torch.manual_seed(sum(ids))
        return torch.randn(len(ids), self.width)


class _StubCardinalModel:
    def __init__(self, width=7936):
        self.device = torch.device("cpu")
        self.tokenizer = _StubTokenizer()
        self.lex = _StubLex(width)
        self.on_inference_stage = None

    def new_cache(self, messages=None):
        return {}

    def features(self, ids, cache):
        torch.manual_seed(777 + len(ids))
        return torch.randn(1, self.lex.width)


class TestSharedVisualCortex(unittest.TestCase):
    def test_topdown_projector_streams_limbic_and_roundtrip(self):
        proj = TopDownVisualProjector(
            llm_dim=128,
            d_model=64,
            out_dim=1024,
            n_queries=77,
            max_tokens=32,
            n_enc_layers=1,
            n_cross_layers=1,
            heads=4,
            limbic_dim=14,
        )
        h_emb = torch.randn(2, 10, 128)
        h_ctx = torch.randn(2, 10, 128)
        mask = torch.ones(2, 10, dtype=torch.bool)
        reg = torch.linspace(-0.5, 0.8, 14)

        out_a = proj(h_emb, mask)
        self.assertEqual(tuple(out_a.shape), (2, 77, 1024))
        self.assertTrue(torch.isfinite(out_a).all())

        with torch.no_grad():
            proj.ctx_gate.fill_(0.5)
            proj.limbic_mlp[-1].weight.fill_(0.1)
        out_b = proj(h_emb, mask, h_ctx=h_ctx, regulation=reg)
        self.assertFalse(torch.allclose(out_a, out_b))

        with tempfile.TemporaryDirectory() as td:
            proj.save(Path(td), metadata={"test": True})
            loaded = TopDownVisualProjector.load(Path(td), device="cpu")
            out_c = loaded(h_emb, mask, h_ctx=h_ctx, regulation=reg)
            self.assertTrue(torch.allclose(out_b, out_c, atol=1e-5))

    def test_shared_visual_cortex_scaling_contracts_and_modes(self):
        with tempfile.TemporaryDirectory() as td:
            gen_dir = Path(td) / "gen"
            (gen_dir / "scheduler").mkdir(parents=True)
            (gen_dir / "scheduler/scheduler_config.json").write_text(
                '{"beta_start": 0.00085, "beta_end": 0.012, "num_train_timesteps": 1000}',
                encoding="utf-8",
            )
            proj_dir = Path(td) / "proj"
            proj = TopDownVisualProjector(
                llm_dim=128,
                d_model=64,
                out_dim=1024,
                n_queries=77,
                max_tokens=32,
                n_enc_layers=1,
                n_cross_layers=1,
                heads=4,
                limbic_dim=14,
            )
            proj.save(proj_dir)

            cortex = SharedVisualCortex(gen_dir=gen_dir, projector_dir=proj_dir)
            stage_calls = []
            raw_enc_values = []
            unet_timesteps = []

            def fake_run(comp, values, *, keep_sessions=False):
                stage_calls.append(comp)
                if comp == "vae_encoder":
                    x = values["sample"]
                    mean_val = float(np.mean(x))
                    raw_val = np.float16(mean_val * 2.0 + 0.5)
                    raw_enc_values.append(raw_val)
                    return np.full((1, 4, 64, 64), raw_val, dtype=np.float16)
                if comp == "unet":
                    unet_timesteps.append(float(values["timestep"][0]))
                    return np.zeros_like(values["sample"], dtype=np.float16)
                if comp == "vae_decoder":
                    self.assertIn("latent_sample", values)
                    self.assertNotIn("sample", values)
                    z = values["latent_sample"]
                    h, w = z.shape[-2] * 8, z.shape[-1] * 8
                    return np.zeros((1, 3, h, w), dtype=np.float16)
                raise AssertionError(comp)

            cortex._run_stage = fake_run

            def make_png(color):
                buf = io.BytesIO()
                Image.new("RGB", (64, 64), color).save(buf, format="PNG")
                return buf.getvalue()

            r1 = cortex.encode_eyesight(make_png((20, 40, 80)), tick=10, session="s1")
            self.assertTrue(r1["encoded"])
            self.assertEqual(r1["latent_shape"], [1, 4, 64, 64])
            self.assertEqual(r1["eye_novelty_l2"], 0.0)
            expected_z = np.float32(raw_enc_values[0]) * LATENT_SCALE
            self.assertTrue(np.allclose(cortex.eye_latent, expected_z, atol=1e-5))

            r2 = cortex.encode_eyesight(
                make_png((220, 200, 180)), tick=20, session="s1"
            )
            self.assertTrue(r2["encoded"])
            self.assertGreater(r2["eye_novelty_l2"], 0.1)

            model = _StubCardinalModel(width=128)
            field = (
                np.random.default_rng(7)
                .normal(0, 0.25, size=(4, 16, 16))
                .astype(np.float32)
            )
            reg = [0.2] * 14

            png_awake, m_awake = cortex.imagine_from_mind(
                model,
                "a glowing lantern",
                seed=12,
                regulation=reg,
                anatomical_field=field,
                mode="awake",
                size=512,
                executive_focus=0.2,
            )
            with Image.open(io.BytesIO(png_awake)) as img:
                self.assertEqual(img.mode, "RGB")
                self.assertEqual(img.size, (512, 512))
            self.assertTrue(m_awake["used_8stage_context"])
            self.assertTrue(m_awake["has_live_eye_latent"])
            self.assertGreater(m_awake["eye_coupling_alpha"], 0.0)
            self.assertIsNotNone(m_awake["latent_prediction_error"])
            self.assertGreater(m_awake["connectome_field_rms"], 0.0)

            _, m_rem = cortex.imagine_from_mind(
                model,
                "drifting through starlight",
                seed=13,
                regulation=reg,
                anatomical_field=field,
                mode="rem_dream",
                size=512,
            )
            self.assertLess(m_rem["eye_coupling_alpha"], m_awake["eye_coupling_alpha"])

            _, m_recall = cortex.imagine_from_mind(
                model,
                "remembered wooden room",
                seed=14,
                regulation=reg,
                anatomical_field=field,
                mode="recall",
                size=512,
            )
            self.assertGreater(m_recall["eye_coupling_alpha"], 0.5)
            self.assertEqual(unet_timesteps, [999.0, 999.0, 549.0])
            self.assertIn("vae_encoder", stage_calls)
            self.assertIn("unet", stage_calls)
            self.assertIn("vae_decoder", stage_calls)


if __name__ == "__main__":
    unittest.main()
