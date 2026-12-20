"""Shared-latent SD-Turbo ONNX encoder/decoder paired with TopDownVisualProjector.

Pathways sharing one 4-channel latent space (scaled by 0.18215):
1. `encode_eyesight`: RGB PNG -> VAE encoder -> exponential moving average `eye_latent_mem`.
2. `imagine_from_mind`: token embeddings + optional single pooled context vector (broadcast
   across tokens) + 14-element regulation vector -> TopDownVisualProjector -> (77, 1024)
   conditioning -> optional spatial noise rotation + latent blend -> UNet -> VAE decoder.
"""

from __future__ import annotations

import contextlib
import gc
import io
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
GEN_DIR = ROOT / "artifacts/cardinal-visual-generator"
PROJECTOR_DIR = ROOT / "artifacts/cardinal-visual-cortex"
LATENT_SCALE = 0.18215


def _import_ort_gpu():
    """Import CUDA-enabled onnxruntime from `.cardinal-accelerators` ahead of CPU deps."""
    acc_site = str(ROOT / ".cardinal-accelerators/Lib/site-packages")
    if Path(acc_site).is_dir() and acc_site not in sys.path:
        sys.path.insert(0, acc_site)
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        for mod_name in [
            k
            for k in list(sys.modules)
            if k == "onnxruntime" or k.startswith("onnxruntime.")
        ]:
            del sys.modules[mod_name]
        if acc_site in sys.path:
            sys.path.remove(acc_site)
        sys.path.insert(0, acc_site)
        import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))
        except (OSError, RuntimeError, AttributeError) as exc:
            logger.warning("onnxruntime DLL preload skipped: %s", exc)
    return ort


class SharedVisualCortex:
    """Manages ONNX VAE/UNet stages and TopDownVisualProjector under one lock."""

    def __init__(self, gen_dir: Path = GEN_DIR, projector_dir: Path = PROJECTOR_DIR):
        self.gen_dir = Path(gen_dir)
        self.projector_dir = Path(projector_dir)
        self.lock = threading.Lock()
        self.sessions: dict[str, object] = {}
        self.projector = None
        self._projector_loaded = False
        self._ort = None
        self._options = None

        config = json.loads(
            (self.gen_dir / "scheduler/scheduler_config.json").read_text(
                encoding="utf-8"
            )
        )
        self.last_step = int(config["num_train_timesteps"]) - 1
        betas = (
            np.linspace(
                math.sqrt(config["beta_start"]),
                math.sqrt(config["beta_end"]),
                self.last_step + 1,
            )
            ** 2
        )
        product = float(np.prod(1.0 - betas))
        self.sigma = np.float32(math.sqrt((1.0 - product) / product))

        self.eye_latent: np.ndarray | None = None
        self.eye_latent_mem: np.ndarray | None = None
        self.eye_updated_at: float = 0.0
        self.eye_tick: int = 0
        self.eye_session: str = ""
        self.eye_novelty: float = 0.0
        self.last_imagined_latent: np.ndarray | None = None
        self.last_metrics: dict = {}
        self.total_eye_encodes = 0
        self.total_imaginations = 0

    def _ensure_ort(self):
        if self._ort is None:
            ort = _import_ort_gpu()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._ort = ort
            self._options = opts
        return self._ort

    def _ensure_projector(self, device: torch.device):
        if not self._projector_loaded:
            self._projector_loaded = True
            weights = self.projector_dir / "topdown_projector.safetensors"
            if weights.is_file():
                from cardinal_visual_projector import TopDownVisualProjector

                proj = TopDownVisualProjector.load(self.projector_dir, device=device)
                if device.type == "cuda":
                    proj = proj.to(dtype=torch.bfloat16)
                self.projector = proj
        return self.projector

    def _session(self, component: str, *, keep_sessions: bool = False):
        ort = self._ensure_ort()
        if component not in self.sessions:
            if not keep_sessions and self.sessions:
                self._release_sessions(heavy_only=(component == "vae_encoder"))
            provider_opts = {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_use_max_workspace": "0",
                "cudnn_conv_algo_search": "HEURISTIC",
            }
            if torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    safe_limit = int(
                        max(
                            900 * 1024**2,
                            min(3200 * 1024**2, free_bytes - 512 * 1024**2),
                        )
                    )
                    provider_opts["gpu_mem_limit"] = str(safe_limit)
                except RuntimeError as exc:
                    logger.warning("Skipping gpu_mem_limit for %s: %s", component, exc)
            model_path = self.gen_dir / component / "model.onnx"
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing visual ONNX stage: {model_path}")
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=self._options,
                providers=[
                    ("CUDAExecutionProvider", provider_opts),
                    "CPUExecutionProvider",
                ],
            )
            self.sessions[component] = sess
        return self.sessions[component]

    def _run_stage(
        self,
        component: str,
        values: dict[str, np.ndarray],
        *,
        keep_sessions: bool = False,
    ) -> np.ndarray:
        sess = self._session(component, keep_sessions=keep_sessions)
        dtypes = {
            "tensor(float16)": np.float16,
            "tensor(float)": np.float32,
            "tensor(int64)": np.int64,
            "tensor(int32)": np.int32,
        }
        inputs = {}
        for arg in sess.get_inputs():
            val = np.asarray(values[arg.name], dtype=dtypes[arg.type])
            inputs[arg.name] = val.reshape(()) if arg.shape == [] else val
        return sess.run(None, inputs)[0]

    def _release_sessions(self, *, heavy_only: bool = False):
        if not self.sessions:
            return
        if heavy_only:
            removed = False
            for name in ("unet", "vae_decoder"):
                if name in self.sessions:
                    del self.sessions[name]
                    removed = True
            if not removed:
                return
        else:
            self.sessions.clear()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except RuntimeError as exc:
                logger.warning("torch.cuda.empty_cache failed: %s", exc)

    def _resize_latent(self, z: np.ndarray, side: int) -> np.ndarray:
        if z.shape[-1] == side and z.shape[-2] == side:
            return z
        t = torch.from_numpy(z.astype(np.float32))
        return F.interpolate(
            t, size=(side, side), mode="bilinear", align_corners=False
        ).numpy()

    def encode_eyesight(
        self,
        rgb_bytes: bytes,
        *,
        tick: int = 0,
        session: str = "",
        size: int = 512,
    ) -> dict:
        """Encode an RGB PNG frame into scaled latent coordinates and update the EMA trace."""
        start = time.perf_counter()
        with Image.open(io.BytesIO(rgb_bytes)) as im:
            im_rgb = im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
            arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
        x = (arr * 2.0 - 1.0).transpose(2, 0, 1)[None]

        with self.lock:
            free_mib = (
                torch.cuda.mem_get_info()[0] / (1024**2)
                if torch.cuda.is_available()
                else 4096.0
            )
            if free_mib < 1100:
                return {
                    "encoded": False,
                    "reason": f"Low free VRAM ({free_mib:.0f} MiB)",
                }
            keep_enc = free_mib > 2500
            z_raw = self._run_stage(
                "vae_encoder", {"sample": x}, keep_sessions=keep_enc
            ).astype(np.float32)
            z_eye = z_raw * LATENT_SCALE
            if not keep_enc:
                self._release_sessions(heavy_only=False)

            now = time.monotonic()
            novelty_l2 = 0.0
            novelty_cos = 0.0
            if self.eye_latent is not None and self.eye_session == session:
                prev = self._resize_latent(self.eye_latent, z_eye.shape[-1])
                diff = z_eye - prev
                novelty_l2 = float(np.sqrt(np.mean(diff * diff)))
                a, b = z_eye.ravel(), prev.ravel()
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                cos = float(np.dot(a, b) / max(denom, 1e-8))
                novelty_cos = max(0.0, min(2.0, 1.0 - cos))

            # Exponential moving average with tau = 15s (reset on new session or >45s gap).
            if (
                self.eye_latent_mem is None
                or self.eye_session != session
                or now - self.eye_updated_at > 45.0
            ):
                self.eye_latent_mem = z_eye.copy()
            else:
                dt = max(0.1, now - self.eye_updated_at)
                decay = math.exp(-dt / 15.0)
                prev_mem = self._resize_latent(self.eye_latent_mem, z_eye.shape[-1])
                self.eye_latent_mem = (decay * prev_mem + (1.0 - decay) * z_eye).astype(
                    np.float32
                )

            self.eye_latent = z_eye
            self.eye_updated_at = now
            self.eye_tick = int(tick)
            self.eye_session = str(session)
            self.eye_novelty = round(novelty_l2, 4)
            self.total_eye_encodes += 1

            eye_vs_imagery_cos = None
            if self.last_imagined_latent is not None:
                im_z = self._resize_latent(self.last_imagined_latent, z_eye.shape[-1])
                a, b = z_eye.ravel(), im_z.ravel()
                eye_vs_imagery_cos = round(
                    float(
                        np.dot(a, b)
                        / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8)
                    ),
                    4,
                )

        return {
            "encoded": True,
            "latent_shape": list(z_eye.shape),
            "eye_novelty_l2": round(novelty_l2, 4),
            "eye_novelty_cos": round(novelty_cos, 4),
            "eye_vs_imagery_cos": eye_vs_imagery_cos,
            "encode_ms": round((time.perf_counter() - start) * 1000.0, 1),
            "total_eye_encodes": self.total_eye_encodes,
        }

    @torch.inference_mode()
    def _encode_topdown_from_llm(
        self,
        model,
        text: str,
        regulation: list[float] | None,
        *,
        use_contextual: bool = True,
        player_waiting=None,
    ) -> tuple[np.ndarray, dict]:
        """Project token embeddings plus optional pooled `model.features` vector to (77, 1024)."""
        t0 = time.perf_counter()
        device = model.device
        projector = self._ensure_projector(device)
        if projector is None:
            raise RuntimeError(
                "TopDownVisualProjector weights not found; train topdown_projector.safetensors first."
            )

        target_dtype = next(projector.parameters()).dtype
        ids = model.tokenizer.encode(text.strip())[:48]
        if not ids:
            ids = model.tokenizer.encode("quiet light")[:8]
        h_emb = (
            model.lex.read("embedding", ids)
            .unsqueeze(0)
            .to(device=device, dtype=target_dtype)
        )
        mask = torch.ones((1, h_emb.shape[1]), dtype=torch.bool, device=device)

        # `model.features` returns a single pooled vector (1, llm_dim); broadcast across token slots.
        h_ctx = None
        used_ctx = False
        if use_contextual and (player_waiting is None or not player_waiting()):
            try:
                old_stage = getattr(model, "on_inference_stage", None)
                if player_waiting is not None:

                    def _abort_if_player():
                        if player_waiting():
                            raise InterruptedError("player_waiting")

                    model.on_inference_stage = _abort_if_player
                try:
                    cache = model.new_cache([{"role": "user", "content": text.strip()}])
                    ctx_vec = model.features(ids, cache)
                    h_ctx = (
                        ctx_vec.unsqueeze(1)
                        .expand(-1, h_emb.shape[1], -1)
                        .to(device=device, dtype=target_dtype)
                    )
                    used_ctx = True
                finally:
                    model.on_inference_stage = old_stage
            except InterruptedError:
                h_ctx = None
                used_ctx = False

        reg_t = None
        limbic_norm = 0.0
        if regulation is not None and len(regulation) == 14:
            reg_t = torch.tensor(regulation, dtype=torch.float32, device=device).clamp(
                -1.0, 1.0
            )
            limbic_norm = float(reg_t.norm().item())

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp_ctx:
            e_topdown = projector(h_emb, mask, h_ctx=h_ctx, regulation=reg_t)

        cond = e_topdown[0].float().cpu().numpy()
        info = {
            "pathway": "topdown_projector (contextual + lexical)"
            if used_ctx
            else "topdown_projector (lexical)",
            "used_8stage_context": used_ctx,
            "prompt_tokens": len(ids),
            "limbic_norm": round(limbic_norm, 4),
            "topdown_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return cond, info

    def imagine_from_mind(
        self,
        model,
        text: str,
        *,
        seed: int = 42,
        regulation: list[float] | None = None,
        anatomical_field: np.ndarray | None = None,
        mode: str = "awake",
        size: int | None = None,
        executive_focus: float = 0.0,
        use_contextual: bool = True,
        player_waiting=None,
    ) -> tuple[bytes, dict]:
        """Run one-step SD-Turbo synthesis conditioned on TopDownVisualProjector output."""
        t_all = time.perf_counter()
        if not text or not str(text).strip():
            raise ValueError("Visual thought text is required")

        cond, td_info = self._encode_topdown_from_llm(
            model,
            text,
            regulation,
            use_contextual=use_contextual,
            player_waiting=player_waiting,
        )

        with self.lock:
            free_mib = (
                torch.cuda.mem_get_info()[0] / (1024**2)
                if torch.cuda.is_available()
                else 4096.0
            )
            if free_mib < 1500:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    free_mib = torch.cuda.mem_get_info()[0] / (1024**2)
                if free_mib < 1400:
                    raise RuntimeError(
                        f"Insufficient free VRAM ({free_mib:.0f} MiB) for visual render"
                    )

            safe_vram = os.environ.get("CARDINAL_SAFE_VRAM") == "1"
            render_size = int(size or (512 if (safe_vram or free_mib < 5000) else 768))
            if render_size not in (512, 768):
                render_size = 512
            side = render_size // 8
            keep = (not safe_vram) and free_mib > 5800

            rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
            noise = rng.standard_normal((1, 4, side, side)).astype(np.float32)

            field_energy = 0.0
            if anatomical_field is not None:
                f_arr = np.asarray(anatomical_field, dtype=np.float32)
                if f_arr.shape == (4, 16, 16) and np.isfinite(f_arr).all():
                    field_energy = float(np.sqrt(np.mean(f_arr * f_arr)))
                    if field_energy > 1e-5:
                        ft = torch.from_numpy(f_arr)[None]
                        spatial = F.interpolate(
                            ft, size=(side, side), mode="bilinear", align_corners=False
                        )
                        spatial = spatial - spatial.mean(dim=(-1, -2), keepdim=True)
                        std = (
                            spatial.square()
                            .mean(dim=(-1, -2), keepdim=True)
                            .sqrt()
                            .clamp_min(0.005)
                        )
                        angle = (0.72 * (spatial / std).clamp(-3.0, 3.0)).numpy()
                        quad = rng.standard_normal(noise.shape).astype(np.float32)
                        noise = (noise * np.cos(angle) + quad * np.sin(angle)).astype(
                            np.float32
                        )

            now = time.monotonic()
            has_fresh_eye = (
                self.eye_latent_mem is not None and (now - self.eye_updated_at) <= 60.0
            )
            eye_alpha = 0.0
            z_eye_ref = None
            if has_fresh_eye:
                z_eye_ref = self._resize_latent(self.eye_latent_mem, side)
                if mode == "recall":
                    eye_alpha = 0.58
                elif mode == "rem_dream":
                    eye_alpha = 0.02
                else:
                    focus_damp = max(
                        0.25, 1.0 - 0.65 * max(0.0, min(1.0, float(executive_focus)))
                    )
                    eye_alpha = round(0.08 * focus_damp, 4)

            sig_f = float(self.sigma)
            if z_eye_ref is not None and eye_alpha > 0.0:
                if mode == "recall":
                    noise_scale = sig_f * 0.52
                    latent_init = z_eye_ref + noise * noise_scale
                    step_t = int(self.last_step * 0.55)
                else:
                    noise_scale = sig_f
                    latent_init = (
                        eye_alpha * z_eye_ref
                        + math.sqrt(max(0.0, 1.0 - eye_alpha**2)) * noise * sig_f
                    ).astype(np.float32)
                    step_t = self.last_step
            else:
                noise_scale = sig_f
                latent_init = (noise * sig_f).astype(np.float32)
                step_t = self.last_step

            sample = latent_init / math.sqrt(noise_scale**2 + 1.0)
            eps = self._run_stage(
                "unet",
                {
                    "sample": sample,
                    "timestep": np.asarray([step_t], dtype=np.float32),
                    "encoder_hidden_states": cond[None],
                },
                keep_sessions=keep,
            ).astype(np.float32)
            z_imagined = latent_init - noise_scale * eps

            rgb = self._run_stage(
                "vae_decoder",
                {"latent_sample": z_imagined / LATENT_SCALE},
                keep_sessions=keep,
            )
            if not keep:
                self._release_sessions(heavy_only=(free_mib > 2500))

        img_u8 = (
            np.clip(
                (rgb[0].astype(np.float32).transpose(1, 2, 0) * 0.5 + 0.5) * 255.0,
                0,
                255,
            )
            .round()
            .astype(np.uint8)
        )
        buf = io.BytesIO()
        Image.fromarray(img_u8).save(buf, format="PNG", compress_level=1)
        png_bytes = buf.getvalue()

        eye_imagery_cos = None
        latent_pred_error = None
        if z_eye_ref is not None:
            a, b = z_imagined.ravel(), z_eye_ref.ravel()
            eye_imagery_cos = round(
                float(
                    np.dot(a, b)
                    / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8)
                ),
                4,
            )
            latent_pred_error = round(float(np.mean(np.abs(z_imagined - z_eye_ref))), 4)

        self.last_imagined_latent = z_imagined.copy()
        self.total_imaginations += 1
        metrics = {
            **td_info,
            "mode": mode,
            "size": render_size,
            "shared_latent_shape": list(z_imagined.shape),
            "eye_coupling_alpha": eye_alpha,
            "has_live_eye_latent": has_fresh_eye,
            "eye_imagery_cosine": eye_imagery_cos,
            "latent_prediction_error": latent_pred_error,
            "connectome_field_rms": round(field_energy, 4),
            "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
            "total_imaginations": self.total_imaginations,
            "total_eye_encodes": self.total_eye_encodes,
        }
        self.last_metrics = metrics
        return png_bytes, metrics

    def status(self) -> dict:
        return {
            "projector_ready": (
                self.projector_dir / "topdown_projector.safetensors"
            ).is_file(),
            "vae_encoder_ready": (self.gen_dir / "vae_encoder/model.onnx").is_file(),
            "has_eye_latent": self.eye_latent_mem is not None,
            "eye_latent_age_s": round(time.monotonic() - self.eye_updated_at, 1)
            if self.eye_updated_at
            else None,
            "eye_novelty_l2": self.eye_novelty,
            "total_eye_encodes": self.total_eye_encodes,
            "total_imaginations": self.total_imaginations,
            "last": dict(self.last_metrics),
        }
