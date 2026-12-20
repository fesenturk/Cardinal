"""The Quinella decoder, image encoder, and auxiliary prediction head."""

import base64
import codecs
from io import BytesIO
import json
import math

from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from balanced_tokenizer import ASSISTANT, BOS, EOS, IMAGE, SYSTEM, USER, Tokenizer
from fullsize_weights import QuantizedStore, QuantizedView


ROLE_ID = {
    "system": SYSTEM,
    "developer": SYSTEM,
    "user": USER,
    "assistant": ASSISTANT,
    "tool": USER,
}


def assistant_token_mask(tokens):
    positions = torch.arange(tokens.shape[-1], device=tokens.device).expand_as(tokens)
    control = (tokens >= BOS) & (tokens <= ASSISTANT)
    latest = positions.where(control, 0).cummax(dim=-1).values
    return tokens.gather(-1, latest) == ASSISTANT


def norm(tensor, weight):
    return F.rms_norm(tensor, (tensor.shape[-1],), weight, eps=1e-6)


def activate(value):
    return (F.gelu(value) + F.silu(value)) * 0.5


def rope(value, phase):
    even, odd = value[..., ::2], value[..., 1::2]
    sin, cos = phase.sin().to(value.dtype), phase.cos().to(value.dtype)
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


def frequencies(length, base, scale):
    index = torch.arange(length, device=scale.device, dtype=torch.float32) / length
    return (base**-index) * scale.float()


class WeightsView:
    def __init__(self, weights, prefix):
        self.values = {
            name.removeprefix(prefix): value
            for name, value in weights.items()
            if name.startswith(prefix)
        }

    def __getitem__(self, name):
        return self.values[name]

    def __contains__(self, name):
        return name in self.values

    def linear(self, name, inp):
        return F.linear(inp, self[name], self.values.get(name + "_bias"))

    def embedding(self, name, index):
        return self[name][index]

    def experts(self, name, indices):
        return self[name].index_select(0, indices)


class TextLayer(WeightsView):
    def native_feedforward(self, state, active=None):
        if "native_ffn_write" not in self:
            return state
        normalized = norm(state, None)
        results = []
        for parent, activation in (("qwen", F.silu), ("gemma", F.gelu)):
            prefix = f"native_{parent}_"
            value = self.linear(prefix + "input", normalized)
            gates = self.linear(prefix + "gate", value)
            activated = (
                F.gelu(gates, approximate="tanh")
                if parent == "gemma"
                else activation(gates)
            )
            gated = activated * self.linear(prefix + "up", value)
            output = self.linear(prefix + "down", gated)
            if prefix + "post_norm" in self:
                output = norm(output, self[prefix + "post_norm"])
            if prefix + "output_center" in self:
                output = output - self[prefix + "output_center"]
            projected = self.linear(prefix + "output", output)
            results.append(norm(projected, None))
        joint = 0.5 * (results[0] + results[1])
        scale = (
            (state.float().square().mean(dim=-1, keepdim=True) + 1e-6)
            .sqrt()
            .to(state.dtype)
        )
        result = state + self.linear("native_ffn_write", joint) * scale
        if getattr(self, "native_ffn_scope", "all") == "assistant":
            if active is None:
                raise ValueError(
                    "Assistant-scoped native FFN requires the matching token-role mask"
                )
            result = torch.where(active[..., None], result, state)
        return result

    def feedforward_activation(self, value):
        partition = getattr(self, "ffn_partition", None)
        if partition is None:
            return activate(value)
        return torch.cat(
            (F.silu(value[..., :partition]), F.gelu(value[..., partition:])), dim=-1
        )

    def grouped_queries_keys(self, query, keys):
        # The recurrent blocks already normalize Q and K in their own update.
        if getattr(self, "qk_rms_norm", False):
            query = norm(query, None)
            keys = norm(keys, None)
        temperature = getattr(self, "attention_temperature", 1.0)
        if temperature != 1.0:
            query = query / temperature
        return query, keys

    def add_branch(self, state, update, branch):
        target = getattr(self, branch + "_rms", None)
        if target is not None:
            # Keep part of the original amplitude modulation. Match the typical
            # branch magnitude observed on the child's own calibration prompts.
            update = torch.lerp(update, norm(update, None) * target, 0.5)
        return state + getattr(self, branch + "_gain", 1.0) * update

    def recurrent_write_gate(self, logits, gate, heads):
        if getattr(self, "recurrent_write_per_head", False):
            return (
                logits.unflatten(-1, (heads, -1)).mean(dim=-1, keepdim=True).sigmoid()
            )
        return gate.unflatten(-1, (heads, -1))

    def recurrent_controls(self, value, logits, gate, decay, heads):
        if "recurrent_write_delta" in self:
            delta = self.linear("recurrent_write_delta", value)
            logits = logits + delta.repeat_interleave(logits.shape[-1] // heads, dim=-1)
            gate = logits.sigmoid()
        write = self.recurrent_write_gate(logits, gate, heads)
        retention_log = -decay.clamp(0.005, 2.0).unsqueeze(-1)
        if "recurrent_decay_delta" in self:
            # A zero projection reproduces the inherited per-head retention.
            change = F.softplus(self.linear("recurrent_decay_delta", value)) / math.log(
                2
            )
            retention_log = retention_log * change[..., None, None]
        retention = retention_log.exp().expand(*logits.shape[:-1], *decay.shape, 1)
        return write, retention

    def finish_block(self, state, attention, routed):
        state = self.add_branch(
            state, self.linear("attention_out", attention), "attention"
        )
        return self.add_branch(state, self.feedforward(state, routed), "ffn")

    def feedforward(self, state, routed):
        hidden = norm(state, self["ffn_norm"])
        dense = self.linear(
            "ffn_down",
            self.feedforward_activation(self.linear("ffn_gate", hidden))
            * self.linear("ffn_up", hidden),
        )
        if not routed:
            return dense
        scores, indices = self.linear("router", hidden).float().topk(routed)
        probability = scores.softmax(dim=-1).to(hidden.dtype)
        if hidden.ndim == 2:
            result = torch.zeros_like(hidden)
            for expert in indices.unique():
                tokens, choices = (indices == expert).nonzero(as_tuple=True)
                selected = hidden.index_select(0, tokens)
                gates, ups, downs = [
                    self.experts(name, expert[None])[0]
                    for name in ("expert_gate", "expert_up", "expert_down")
                ]
                value = F.linear(
                    activate(F.linear(selected, gates)) * F.linear(selected, ups), downs
                )
                result.index_add_(0, tokens, value * probability[tokens, choices, None])
            return 0.5 * (dense + result)
        gates, ups, downs = [
            self.experts(name, indices)
            for name in ("expert_gate", "expert_up", "expert_down")
        ]
        activated = activate(gates @ hidden) * (ups @ hidden)
        experts = torch.bmm(downs, activated.unsqueeze(-1)).squeeze(-1)
        return 0.5 * (dense + probability @ experts)

    def step(
        self,
        state,
        previous,
        position,
        heads,
        phase,
        window,
        routed,
        *,
        native_mask=None,
    ):
        state = self.native_feedforward(state, native_mask)
        value = norm(state, self["attention_norm"])
        gate_logits = self.linear("temporal_gate", value)
        gate = gate_logits.sigmoid()
        convolution = previous.get("convolution")
        if convolution is None:
            convolution = torch.zeros_like(self["temporal_filter"].T)
        convolution = torch.cat((convolution[1:], value[None]), dim=0)
        previous["convolution"] = convolution
        filtered = value + (convolution * self["temporal_filter"].T).sum(dim=0)
        q, k, v = (
            self.linear(name, filtered).reshape(heads, -1)
            for name in ("query", "key", "value")
        )
        decay = self["temporal_decay"].abs().reshape(heads, -1)
        if phase is None:
            q, k = F.normalize(q, dim=-1, eps=1e-5), F.normalize(k, dim=-1, eps=1e-5)
            memory = previous.get("state")
            if memory is None:
                memory = torch.zeros(
                    heads, q.shape[-1], q.shape[-1], device=q.device, dtype=q.dtype
                )
            write_gate, retention = self.recurrent_controls(
                value, gate_logits, gate, decay, heads
            )
            memory = memory * retention
            error = v - (k.unsqueeze(1) @ memory).squeeze(1)
            memory = memory + k.unsqueeze(-1) * (write_gate * error).unsqueeze(-2)
            previous["state"] = memory
            result = (q.unsqueeze(1) @ memory).squeeze(1)
        else:
            q, k = rope(q, phase), rope(k, phase)
            k = k.view(heads // 2, 2, -1).mean(dim=1)
            v = v.view(heads // 2, 2, -1).mean(dim=1)
            q, k = self.grouped_queries_keys(q, k)
            previous.setdefault("keys", []).append(k)
            previous.setdefault("values", []).append(v)
            keys = torch.stack(previous["keys"][-window:]).repeat_interleave(2, dim=1)
            values = torch.stack(previous["values"][-window:]).repeat_interleave(
                2, dim=1
            )
            scores = (keys * q).sum(dim=-1) / math.sqrt(q.shape[-1])
            if window < position + 1:
                lag = torch.arange(len(scores) - 1, -1, -1, device=q.device)
                scores = (
                    scores.float() - lag[:, None] * decay.mean(dim=-1).float() / window
                )
            probability = scores.float().softmax(dim=0).to(values.dtype)
            result = (probability.unsqueeze(-1) * values).sum(dim=0)
        return self.finish_block(state, gate * result.flatten(), routed)

    def sequence(
        self, state, previous, heads, phase, window, routed, *, native_mask=None
    ):
        """Prefill all token projections together while preserving the recurrent state."""
        state = self.native_feedforward(state, native_mask)
        value = norm(state, self["attention_norm"])
        count, width = value.shape
        gate_logits = self.linear("temporal_gate", value)
        gate = gate_logits.sigmoid()
        conv = self["temporal_filter"]
        padded = F.pad(value, (0, 0, 3, 0))
        filtered = value + sum(
            padded[offset : offset + count] * conv[:, offset] for offset in range(4)
        )
        previous["convolution"] = F.pad(value, (0, 0, max(0, 4 - count), 0))[-4:]
        q, k, v = [
            self.linear(name, filtered).reshape(count, heads, -1)
            for name in ("query", "key", "value")
        ]
        decay = self["temporal_decay"].abs().reshape(heads, -1)
        if phase is None:
            q, k = F.normalize(q, dim=-1, eps=1e-5), F.normalize(k, dim=-1, eps=1e-5)
            memory = torch.zeros(
                heads, q.shape[-1], q.shape[-1], device=q.device, dtype=q.dtype
            )
            outputs = []
            write_gate, retention = self.recurrent_controls(
                value, gate_logits, gate, decay, heads
            )
            for position in range(count):
                memory = memory * retention[position]
                error = v[position] - (k[position].unsqueeze(1) @ memory).squeeze(1)
                memory = memory + k[position].unsqueeze(-1) * (
                    write_gate[position] * error
                ).unsqueeze(-2)
                outputs.append((q[position].unsqueeze(1) @ memory).squeeze(1))
            previous["state"] = memory
            result = torch.stack(outputs)
        else:
            positions = torch.arange(count, device=q.device)
            q, k = (
                rope(q, positions[:, None, None] * phase),
                rope(k, positions[:, None, None] * phase),
            )
            keys = k.reshape(count, heads // 2, 2, -1).mean(dim=2)
            values = v.reshape(count, heads // 2, 2, -1).mean(dim=2)
            q, keys = self.grouped_queries_keys(q, keys)
            previous["keys"], previous["values"] = (
                list(keys.unbind()),
                list(values.unbind()),
            )
            k, v = keys.repeat_interleave(2, dim=1), values.repeat_interleave(2, dim=1)
            if window < count:
                lag = positions[:, None] - positions[None]
                allowed = (lag >= 0) & (lag < window)
                bias = (
                    -lag[None].float()
                    * decay.mean(dim=-1)[:, None, None].float()
                    / window
                )
                bias[:, :window] = 0
                bias.masked_fill_(~allowed[None], -torch.inf)
                result = F.scaled_dot_product_attention(
                    q.transpose(0, 1),
                    k.transpose(0, 1),
                    v.transpose(0, 1),
                    attn_mask=bias.to(q.dtype),
                ).transpose(0, 1)
            else:
                result = F.scaled_dot_product_attention(
                    q.transpose(0, 1),
                    k.transpose(0, 1),
                    v.transpose(0, 1),
                    is_causal=True,
                ).transpose(0, 1)
        return self.finish_block(state, gate * result.flatten(1), routed)


def configure_text_layer(layer, calibration, index):
    settings = calibration.get("layers", {}).get(str(index), {})
    layer.ffn_partition = settings.get("ffn_partition")
    layer.native_ffn_scope = settings.get("native_ffn_scope", "all")
    for branch in ("attention", "ffn"):
        gain = branch + "_gain"
        rms = branch + "_rms"
        setattr(layer, gain, calibration.get(gain, 1.0) * settings.get(gain, 1.0))
        target = settings.get(rms)
        if target is not None and (not math.isfinite(target) or target <= 0):
            raise ValueError(f"Layer {index} needs a positive finite {rms}")
        setattr(layer, rms, target)
    layer.qk_rms_norm = settings.get("qk_rms_norm", False)
    layer.recurrent_write_per_head = settings.get("recurrent_write_per_head", False)
    layer.attention_temperature = settings.get("attention_temperature", 1.0)
    if (
        not math.isfinite(layer.attention_temperature)
        or layer.attention_temperature <= 0
    ):
        raise ValueError(f"Layer {index} needs a positive finite attention temperature")


class QuantizedTextLayer(QuantizedView, TextLayer):
    pass


class VisionLayer(WeightsView):
    def forward(self, state):
        width = state.shape[-1]
        hidden = F.layer_norm(
            state, (width,), self["attn_norm"], self["attn_norm_bias"]
        )
        q, k, v = [
            self.linear(name, hidden).reshape(len(state), 8, -1).transpose(0, 1)
            for name in ("query", "key", "value")
        ]
        attention = (
            F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape_as(state)
        )
        state = state + self.linear("attn_out", attention)
        hidden = F.layer_norm(state, (width,), self["ffn_norm"], self["ffn_norm_bias"])
        value = (1 + activate(self.linear("ffn_gate", hidden))) * self.linear(
            "ffn_up", hidden
        )
        return state + self.linear("ffn_down", value)


class QuantizedVisionLayer(QuantizedView, VisionLayer):
    pass


class Quinella:
    def __init__(
        self,
        directory,
        device="auto",
        *,
        training=False,
        reserve_gib=None,
        precision=None,
        host_weights=False,
    ):
        self.config = json.loads(
            (directory / "config.json").read_text(encoding="utf-8")
        )
        if self.config["architecture"] != "quinella" or self.config["format"] not in (
            1,
            2,
        ):
            raise ValueError("Unsupported child model format")
        self.tokenizer = Tokenizer.load(directory / "tokenizer.json")
        fullsize = self.config["format"] == 2
        path = directory / "quinella.safetensors"
        if device == "auto":
            enough = torch.cuda.is_available() and (
                fullsize or torch.cuda.mem_get_info()[0] > path.stat().st_size + 1024**3
            )
            device = "cuda" if enough else "cpu"
        self.device = torch.device(device)
        precision = (
            precision
            or self.config.get("inference_precision")
            or ("float32" if fullsize else "float16")
        )
        types = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if precision not in types:
            raise ValueError("Unsupported arithmetic precision")
        self.dtype = types[precision] if self.device.type == "cuda" else torch.float32
        if fullsize:
            reserve = reserve_gib if reserve_gib is not None else 7 if training else 4
            self.store = QuantizedStore(
                directory,
                self.device,
                self.dtype,
                reserve_gib=reserve,
                host_weights=host_weights,
            )
            view, text_layer, vision_layer = (
                QuantizedView,
                QuantizedTextLayer,
                QuantizedVisionLayer,
            )
            weights = self.store
        else:
            weights = {
                name: value.to(self.device, self.dtype)
                for name, value in load_file(str(path)).items()
            }
            view, text_layer, vision_layer = WeightsView, TextLayer, VisionLayer
        self.text = view(weights, "text.")
        self.layers = [
            text_layer(weights, f"text.block.{index}.")
            for index in range(self.config["depth"])
        ]
        self.vision = view(weights, "vision.")
        self.vision_layers = [
            vision_layer(weights, f"vision.block.{index}.")
            for index in range(self.config["image_depth"])
        ]
        self.draft = text_layer(weights, "draft.")
        self.heads = self.config["attention_heads"]
        head_pairs = self.config["width"] // (2 * self.heads)
        self.phase = frequencies(
            head_pairs, self.config["rope_base"], self.text["rope_scale"]
        )
        self.local_phase = frequencies(
            head_pairs, self.config["rope_base_local"], self.text["rope_scale"]
        )
        self.draft_heads = self.config.get("draft_heads", self.heads)
        draft_pairs = self.config.get("draft_width", self.config["width"]) // (
            2 * self.draft_heads
        )
        self.draft_phase = frequencies(
            draft_pairs, self.config["rope_base"], self.draft["rope_scale"]
        )
        token_count = (
            self.text.data["token_embedding"].shape[0]
            if fullsize
            else self.text["token_embedding"].shape[0]
        )
        if self.tokenizer.size != token_count:
            raise ValueError("Tokenizer and model have different token counts")
        calibration = directory / "calibration.json"
        self.calibration = (
            json.loads(calibration.read_text(encoding="utf-8"))
            if calibration.is_file()
            else {}
        )
        self.configure(self.calibration)
        self.refinement = None
        self.refinement_layers = ()
        refinement = self.config.get("causal_refinement")
        if refinement:
            if not fullsize:
                raise ValueError("Causal refinement requires a full-size checkpoint")
            from causal_refinement import CausalRefinement

            self.refinement_layers = tuple(refinement.get("layers", ()))
            if tuple(
                sorted(set(self.refinement_layers))
            ) != self.refinement_layers or any(
                not 0 <= layer < len(self.layers) - 1
                for layer in self.refinement_layers
            ):
                raise ValueError(
                    "Refinement layers must be ordered, unique, intermediate decoder blocks"
                )
            self.refinement = CausalRefinement(
                self.config["width"],
                refinement["width"],
                refinement["heads"],
                len(self.refinement_layers),
                lexical_query=refinement.get("lexical_query", False),
                pointer_generator=refinement.get("pointer_generator", False),
                memory_depth=refinement.get("memory_depth", 0),
                context_query=refinement.get("context_query", False),
                language_routes=refinement.get("language_routes", 0),
            )
            saved = {
                key.removeprefix("causal_refinement."): tensor.all(self.device)
                for key, tensor in self.store.data.items()
                if key.startswith("causal_refinement.")
            }
            self.refinement = self.refinement.to(device=self.device, dtype=self.dtype)
            self.refinement.load_state_dict(saved, strict=True)
            self.refinement.requires_grad_(False).eval()

    def configure(self, calibration):
        self.embedding_gain = calibration.get(
            "embedding_gain", math.sqrt(self.config["width"])
        )
        for index, layer in enumerate(self.layers):
            configure_text_layer(layer, calibration, index)

    def image(self, url):
        from PIL import Image
        import numpy as np

        header, comma, body = url.partition(",")
        if (
            not comma
            or not header.startswith("data:image/")
            or not header.endswith(";base64")
        ):
            raise ValueError("Image inputs must be base64 image data URLs")
        side = self.config["image_size"]
        with Image.open(BytesIO(base64.b64decode(body, validate=True))) as photo:
            pixels = (
                np.array(photo.convert("RGB").resize((side, side)), dtype=np.float32)
                / 255
            )
        image = torch.as_tensor(pixels, device=self.device, dtype=self.dtype).permute(
            2, 0, 1
        )[None]
        patches = F.unfold(image, kernel_size=16, stride=16)[0].T
        state = self.vision.linear("patch", patches) + self.vision["positions"]
        for layer in self.vision_layers:
            state = layer.forward(state)
        x = side // 16
        spatial = (
            state.reshape(x // 2, 2, x // 2, 2, -1)
            .permute(0, 2, 1, 3, 4)
            .reshape(x * x // 4, -1)
        )
        return self.vision.linear("connector", spatial)

    def prompt(self, messages):
        sequence = [BOS]
        for message in messages:
            sequence.append(ROLE_ID.get(message.get("role"), USER))
            content = message.get("content") or ""
            if isinstance(content, str):
                sequence.extend(self.tokenizer.encode(content))
            elif isinstance(content, list):
                for part in content:
                    if part["type"] == "text":
                        sequence.extend(self.tokenizer.encode(part["text"]))
                    elif part["type"] == "image_url":
                        location = part["image_url"]
                        sequence.append(IMAGE)
                        sequence.extend(
                            self.image(
                                location["url"]
                                if isinstance(location, dict)
                                else location
                            )
                        )
            else:
                raise ValueError("A message must contain text or image parts")
            sequence.append(EOS)
        sequence.append(ASSISTANT)
        return sequence

    def advance(self, token, context, position):
        state = (
            self.text.embedding("token_embedding", token)
            if isinstance(token, int)
            else token
        )
        embedding = state
        state = state * self.embedding_gain
        if isinstance(token, int) and BOS <= token <= ASSISTANT:
            context[-1]["assistant_active"] = token == ASSISTANT
        active = torch.tensor(
            context[-1].get("assistant_active", False), device=self.device
        )
        intermediate = []
        for index, layer in enumerate(self.layers):
            phase = None
            window = self.config["context"]
            if index % 2:
                local = index % 4 == 1
                phase = position * (self.local_phase if local else self.phase)
                if local:
                    window = self.config["sliding_window"]
            state = layer.step(
                state,
                context[index],
                position,
                self.heads,
                phase,
                window,
                self.config["active_experts"],
                native_mask=active,
            )
            if index in self.refinement_layers:
                intermediate.append(state[None])
        if self.refinement is not None:
            state = self.refine(
                state[None], embedding[None], context, position, intermediate, [token]
            )[0]
        return state

    def prefill(self, tokens, context, trace=None):
        if all(isinstance(token, int) for token in tokens):
            state = self.text.embedding("token_embedding", tokens)
        else:
            state = torch.stack(
                [
                    self.text.embedding("token_embedding", token)
                    if isinstance(token, int)
                    else token
                    for token in tokens
                ]
            )
        embedding = state
        state = state * self.embedding_gain
        ids = torch.tensor(
            [token if isinstance(token, int) else -1 for token in tokens],
            device=self.device,
        )
        active = assistant_token_mask(ids)
        context[-1]["assistant_active"] = bool(active[-1])
        intermediate = []
        for index, layer in enumerate(self.layers):
            phase = None
            window = self.config["context"]
            if index % 2:
                local = index % 4 == 1
                phase = self.local_phase if local else self.phase
                if local:
                    window = self.config["sliding_window"]
            state = layer.sequence(
                state,
                context[index],
                self.heads,
                phase,
                window,
                self.config["active_experts"],
                native_mask=active,
            )
            if index in self.refinement_layers:
                intermediate.append(state)
            if trace is not None:
                trace.append(
                    {
                        "layer": index,
                        "rms": float(state.float().square().mean().sqrt()),
                        "finite": bool(state.isfinite().all()),
                    }
                )
        return (
            self.refine(state, embedding, context, 0, intermediate, tokens)
            if self.refinement is not None
            else state
        )

    def refine(self, state, embedding, context, start, intermediate, tokens):
        positions = torch.arange(start, start + len(state), device=self.device)[None]
        cache = context[-1].setdefault("causal_refinement", {})
        if self.refinement.pointer_gate is not None:
            copied = torch.tensor(
                [token if isinstance(token, int) else -1 for token in tokens],
                device=self.device,
            )
            if start == 0:
                boundaries = (copied == ASSISTANT).nonzero(as_tuple=True)[0]
                cache["copy_prefix"] = (
                    int(boundaries[-1]) if len(boundaries) else len(copied)
                )
            else:
                copied = torch.cat((cache["pointer_tokens"], copied))
            cache["pointer_tokens"] = copied
        rms = (
            (state.float().square().mean(dim=-1, keepdim=True) + 1e-6)
            .sqrt()
            .to(state.dtype)
        )
        return self.refinement.update(
            state[None],
            embedding[None],
            self.text["output_norm"],
            positions,
            cache,
            rms[None],
            [value[None] for value in intermediate],
        )[0]

    def logits(self, hidden, context=None):
        result = self.text.linear(
            "output", norm(hidden, self.text["output_norm"])
        ).float()
        result[BOS] = -torch.inf
        result[SYSTEM : IMAGE + 1] = -torch.inf
        if not result[EOS:].isfinite().any():
            raise ValueError("The model produced no finite token scores")
        if (
            context is not None
            and self.refinement is not None
            and self.refinement.pointer_gate is not None
        ):
            from pointer_copy import mix

            memory = context[-1]["causal_refinement"]
            tokens = memory["pointer_tokens"]
            sources = (
                torch.arange(len(tokens), device=tokens.device) < memory["copy_prefix"]
            )
            result = mix(
                result[None],
                memory["pointer_scores"],
                memory["pointer_weight"],
                tokens[None],
                sources[None],
            )[0]
        return result

    def draft_token(self, token, state, position):
        predictor = self.draft
        source = self.text if self.config["format"] == 2 else predictor
        embedding = norm(
            source.embedding("token_embedding", token), predictor["join_embed_norm"]
        )
        state = norm(state, predictor["join_state_norm"])
        joined = predictor.linear("join", torch.cat((embedding, state)))
        if self.config["format"] == 2:
            joined = joined + predictor.embedding("token_embedding", token)
        transformed = predictor.step(
            joined,
            {},
            position,
            self.draft_heads,
            position * self.draft_phase,
            self.config["sliding_window"],
            0,
        )
        hidden = predictor.linear("post", norm(transformed, predictor["output_norm"]))
        return int(self.logits(hidden).argmax())

    def decode(
        self, messages, max_tokens, temperature, top_p, seed, stats, *, draft=False
    ):
        with torch.inference_mode():
            tokens = self.prompt(messages)
            remaining = self.config["context"] - len(tokens)
            if remaining <= 0:
                raise ValueError("The input exceeds the child model context")
            stats.update(
                prompt_tokens=len(tokens),
                completion_tokens=0,
                stop="length",
                draft_matches=0,
            )
            context = [{} for _ in self.layers]
            hidden = self.prefill(tokens, context)[-1]
            random = torch.Generator(device=self.device).manual_seed(seed)
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            next_position = len(tokens)
            for _ in range(min(max_tokens, remaining)):
                scores = self.logits(hidden, context)
                token = sample(scores, temperature, top_p, random)
                if draft:
                    unverified = self.draft_token(token, hidden, next_position)
                if token == EOS:
                    stats["stop"] = "stop"
                    break
                stats["completion_tokens"] += 1
                yield decoder.decode(self.tokenizer.bytes(token))
                hidden = self.advance(token, context, next_position)
                next_position += 1
                if draft:
                    stats["draft_matches"] += (
                        int(self.logits(hidden).argmax()) == unverified
                    )
            yield decoder.decode(b"", final=True)


def sample(scores, temperature, top_p, random):
    if temperature <= 0:
        return int(scores.argmax())
    # Apply nucleus selection on the distribution actually passed to the sampler.
    sorted_logits, indices = scores.sort(descending=True)
    probabilities = (sorted_logits / temperature).softmax(dim=-1)
    discard = probabilities.cumsum(dim=-1) - probabilities >= top_p
    probabilities[discard] = 0
    choice = torch.multinomial(probabilities, 1, generator=random)
    return int(indices[choice])
