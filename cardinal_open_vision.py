"""Archived visual-language transmission and SD-Turbo rendering experiment."""

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

MODEL = Path(__file__).resolve().parent / "artifacts/cardinal-visual-generator"
WIDTH = 1024
SLOTS = 4


class AnatomicalField:
    """Pool ongoing activity outside the cue electrodes into four spatial maps."""

    side = 16

    def __init__(self, graph, electrodes):
        self.groups = []
        keep = torch.ones(graph.size, dtype=torch.bool)
        keep[electrodes] = False
        indices = torch.where(keep)[0]
        for cells in (
            indices[indices < graph.fly_count],
            indices[indices >= graph.fly_count],
        ):
            coords = torch.from_numpy(graph.position[cells.numpy()][:, [0, 2]].copy())
            lo, hi = torch.quantile(coords, torch.tensor([0.01, 0.99]), dim=0)
            xy = (
                ((coords - lo) / (hi - lo).clamp_min(1e-6) * self.side)
                .long()
                .clamp(0, self.side - 1)
            )
            bins = xy[:, 0] + self.side * xy[:, 1]
            count = torch.bincount(bins, minlength=self.side**2).clamp_min(1)
            self.groups.append((cells, bins, count))

    def sample(self, rates, spikes):
        planes = []
        for cells, bins, count in self.groups:
            for signal in (rates, spikes):
                pools = torch.bincount(
                    bins, weights=signal[cells], minlength=self.side**2
                )
                planes.append((pools / count).reshape(self.side, self.side))
        return torch.stack(planes)


class VisualTransmission:
    """Time-multiplex a sequence over 8,192 mapped fly visual neurons and 160 human visual parcels."""

    def __init__(self, graph, existing):
        rng = torch.Generator().manual_seed(271828)
        fly = graph.inputs["vision"][0]
        fly = fly[~torch.isin(fly, existing.fly.flatten())]
        self.fly = fly[
            torch.randperm(len(fly), generator=rng)[: 2 * SLOTS * WIDTH]
        ].reshape(2, SLOTS, WIDTH)
        self.human = existing.human.flatten()[:160].reshape(2, -1)
        self.human_regions = self.human.flatten() - graph.fly_count
        self.projection = torch.randperm(SLOTS * WIDTH, generator=rng)[
            : self.human.shape[1]
        ]
        self.indices = torch.cat((self.fly.flatten(), self.human.flatten()))
        self.spatial = AnatomicalField(graph, self.indices)
        self.language = None
        self.result = None

    def start(self, embedding):
        if tuple(embedding.shape) != (77, WIDTH) or not torch.isfinite(embedding).all():
            raise ValueError("Invalid visual-language activation")
        self.language = torch.tanh(embedding.float() / 4.0)
        self.rows = []
        self.row = 0
        self.phase = 0
        self.seed = None
        self.result = None
        self.previous = None
        self.contrast = None
        self.field_sum = torch.zeros(4, self.spatial.side, self.spatial.side)
        self.field_samples = 0

    def cancel(self):
        self.language = None
        self.result = None

    def inject(self, target, rates, spikes, seconds):
        if self.language is None or seconds <= 0:
            return
        if self.seed is None:
            state = (
                torch.cat((rates[self.indices], spikes[self.indices]))
                .mul(4096)
                .round()
                .to(torch.int32)
            )
            self.seed = int.from_bytes(
                hashlib.blake2s(state.numpy().tobytes(), digest_size=4).digest(),
                "little",
            )
        code = self.language[self.row : self.row + SLOTS]
        if len(code) < SLOTS:
            code = torch.nn.functional.pad(code, (0, 0, 0, SLOTS - len(code)))
        self.seconds = seconds
        self.previous = rates[self.indices].clone()
        human = code.flatten()[self.projection]
        direction = 1 if self.phase == 0 else -1
        for pair, sign in enumerate((1, -1)):
            target[self.fly[pair]] += 0.145 + direction * sign * 0.12 * code
            target[self.human[pair]] += 0.13 + direction * sign * 0.105 * human

    def observe(self, rates, spikes, graph_gain):
        if self.language is None or self.previous is None:
            return
        alpha = -math.expm1(-self.seconds / 0.52)
        index = self.indices
        field = self.previous + (rates[index] - self.previous) / max(alpha, 1e-5)
        self.previous = None
        n = self.fly.numel()
        fly = field[:n].reshape_as(self.fly).diff(dim=0)[0].neg() / 0.24
        human = (field[n:] / graph_gain[self.human_regions]).reshape_as(self.human)
        human = (human[0] - human[1]) / 0.21
        trace = spikes[self.fly[0]] - spikes[self.fly[1]]
        signal = fly.flatten()
        signal[self.projection] = torch.lerp(signal[self.projection], human, 0.35)
        signal = signal.reshape(SLOTS, WIDTH) + 0.035 * trace
        if self.phase == 0:
            self.contrast = signal
            self.phase = 1
            return
        self.field_sum += self.spatial.sample(rates, spikes)
        self.field_samples += 1
        recovered = (self.contrast - signal) * 0.5
        self.rows.append(recovered[: len(self.language) - self.row])
        self.row += SLOTS
        self.phase = 0
        if self.row >= len(self.language):
            code = torch.cat(self.rows)
            self.result = (
                4 * code.clamp(-0.998, 0.998).atanh(),
                self.seed,
                float(
                    torch.nn.functional.cosine_similarity(
                        code.flatten(), self.language.flatten(), dim=0
                    )
                ),
                self.field_sum / self.field_samples,
            )
            self.language = None


class DiffusionReadout:
    """A local learned image prior. The pixel function accepts measured activations and a neural seed."""

    def __init__(self, folder=MODEL):
        from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("This SD-Turbo export requires ONNX Runtime CUDA")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))
        self.folder = folder
        token_dir = folder / "tokenizer"
        bpe = models.BPE.from_file(
            str(token_dir / "vocab.json"),
            str(token_dir / "merges.txt"),
            unk_token="<|endoftext|>",
            end_of_word_suffix="</w>",
        )
        self.tokenizer = Tokenizer(bpe)
        self.tokenizer.normalizer = normalizers.Sequence(
            [normalizers.NFC(), normalizers.Lowercase()]
        )
        pattern = Regex(r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+")
        self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(pattern, behavior="removed", invert=True),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = 4
        self.options.inter_op_num_threads = 1
        self.options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sessions = {}
        self.keep_sessions = False
        config = json.loads((folder / "scheduler/scheduler_config.json").read_text())
        if (
            config["beta_schedule"],
            config["prediction_type"],
            config["timestep_spacing"],
        ) != ("scaled_linear", "epsilon", "trailing"):
            raise ValueError("Unsupported diffusion schedule")
        self.last_step = config["num_train_timesteps"] - 1
        betas = (
            np.linspace(
                math.sqrt(config["beta_start"]),
                math.sqrt(config["beta_end"]),
                self.last_step + 1,
            )
            ** 2
        )
        product = np.prod(1 - betas)
        self.sigma = np.float32(math.sqrt((1 - product) / product))

    def session(self, component):
        import onnxruntime as ort

        if component not in self.sessions:
            # One visual stage occupies VRAM at a time alongside the language checkpoint.
            if not self.keep_sessions:
                self.sessions.clear()
            self.sessions[component] = ort.InferenceSession(
                str(self.folder / component / "model.onnx"),
                sess_options=self.options,
                providers=[
                    (
                        "CUDAExecutionProvider",
                        {
                            "device_id": 0,
                            "arena_extend_strategy": "kSameAsRequested",
                            "cudnn_conv_use_max_workspace": "0",
                            "cudnn_conv_algo_search": "HEURISTIC",
                        },
                    ),
                    "CPUExecutionProvider",
                ],
            )
            if self.sessions[component].get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA initialization failed for the visual model")
        return self.sessions[component]

    def run(self, component, values):
        s = self.session(component)
        dtypes = {
            "tensor(float16)": np.float16,
            "tensor(float)": np.float32,
            "tensor(int64)": np.int64,
            "tensor(int32)": np.int32,
        }
        inputs = {}
        for arg in s.get_inputs():
            value = np.asarray(values[arg.name], dtype=dtypes[arg.type])
            inputs[arg.name] = value.reshape(()) if arg.shape == [] else value
        return s.run(None, inputs)[0]

    def encode(self, description, subject=""):
        scene = self.tokenizer.encode(description).ids
        request = self.tokenizer.encode(subject + ".").ids if subject else []
        budget = 75 - min(30, len(scene))
        cue = request[:budget]
        ids = [49406, *cue, *scene[: 75 - len(cue)], 49407]
        ids += [0] * (77 - len(ids))
        values = self.run("text_encoder", {"input_ids": [ids]})
        if not self.keep_sessions:
            self.sessions.clear()
        return torch.from_numpy(values[0].astype(np.float32))

    def render(self, measured, neural_seed, field, *, size=512):
        from PIL import Image

        if (
            tuple(measured.shape) != (77, WIDTH)
            or not torch.isfinite(measured).all()
            or measured.square().mean() < 1e-5
        ):
            raise ValueError("No measured visual signal to render")
        if tuple(field.shape) != (4, 16, 16) or not torch.isfinite(field).all():
            raise ValueError("The four anatomical activity maps are missing")
        if size not in (512, 768, 1024):
            raise ValueError("Unsupported visual stimulus resolution")
        rng = np.random.default_rng(neural_seed)
        side = size // 8
        noise = rng.standard_normal((1, 4, side, side), dtype=np.float32)
        spatial = torch.nn.functional.interpolate(
            field[None], size=(side, side), mode="bilinear", align_corners=False
        )
        spatial = spatial - spatial.mean(dim=(-1, -2), keepdim=True)
        scaled = (
            spatial
            / spatial.square().mean(dim=(-1, -2), keepdim=True).sqrt().clamp_min(0.005)
        ).clamp(-3, 3)
        # Local orthogonal rotations let the field alter composition while retaining
        # the independent Gaussian marginal that the denoiser learned at training time.
        angle = 0.72 * scaled.numpy()
        quadrature = rng.standard_normal(noise.shape, dtype=np.float32)
        latent = (noise * np.cos(angle) + quadrature * np.sin(angle)) * self.sigma
        step = np.asarray([self.last_step])
        sample = latent / np.sqrt(self.sigma**2 + 1)
        epsilon = self.run(
            "unet",
            {
                "sample": sample,
                "timestep": step,
                "encoder_hidden_states": measured.numpy()[None],
            },
        )
        latent = (latent - self.sigma * epsilon.astype(np.float32)) / 0.18215
        rgb = self.run("vae_decoder", {"latent_sample": latent, "sample": latent})
        if not self.keep_sessions:
            self.sessions.clear()
        image = (
            np.clip(
                (rgb[0].astype(np.float32).transpose(1, 2, 0) * 0.5 + 0.5) * 255, 0, 255
            )
            .round()
            .astype(np.uint8)
        )
        if image.shape != (size, size, 3):
            raise ValueError("The visual model returned the wrong stimulus dimensions")
        output = io.BytesIO()
        Image.fromarray(image).save(output, format="PNG", compress_level=1)
        return output.getvalue()
