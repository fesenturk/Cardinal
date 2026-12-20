"""Native PyTorch computations used by Cardinal's correspondence-based compiler."""

import math

import torch
from torch.nn import functional as F


def rms(value, weights=None, eps=1e-6):
    return F.rms_norm(value, (value.shape[-1],), weights, eps=eps)


def gated_activation(gate, up, kind):
    activated = F.silu(gate) if kind == "silu" else F.gelu(gate, approximate="tanh")
    return activated * up


def delta_recurrence(query, key, value, beta, retention, memory):
    history = []
    for time in range(len(value)):
        memory = memory * retention[time, :, None, None]
        prediction = torch.einsum("hk,hkv->hv", key[time], memory)
        change = (value[time] - prediction) * beta[time, :, None]
        memory = memory + key[time, :, :, None] * change[:, None, :]
        history.append(torch.einsum("hk,hkv->hv", query[time], memory))
    return torch.stack(history), memory


def rotary(value, positions, base, dimensions=None, frequency_scale=None):
    dimensions = dimensions or value.shape[-1]
    half = dimensions // 2
    frequencies = base ** (-torch.arange(half, device=value.device).float() / half)
    if frequency_scale is not None:
        frequencies = frequencies / frequency_scale[:half]
    phase = positions.float()[:, None] * frequencies[None]
    cosine, sine = phase.cos()[:, None], phase.sin()[:, None]
    left, right = value[..., :half], value[..., half:dimensions]
    return torch.cat(
        (
            left * cosine - right * sine,
            right * cosine + left * sine,
            value[..., dimensions:],
        ),
        dim=-1,
    )


class NativeBlock:
    def __init__(self, source, parent, number):
        self.gated = gated_activation
        self.delta_scan = delta_recurrence
        self.source, self.parent, self.number = source, parent, number
        self.prefix = f"blk.{number}."
        self.weights = {}
        self.events = {}
        family = "qwen35" if parent == "qwen" else "gemma4"
        self.width = source.field(f"{family}.embedding_length")
        self.eps = source.field(f"{family}.attention.layer_norm_rms_epsilon")
        self.heads = source.field(f"{family}.attention.head_count")
        self.positions = None

    def has(self, name):
        return self.prefix + name in self.source.tensors

    def weight(self, name):
        if name not in self.weights:
            self.weights[name] = self.source.read(self.prefix + name)
        return self.weights[name]

    def linear(self, name, value):
        if hasattr(self.source, "linear"):
            return self.source.linear(self.prefix + name + ".weight", value)
        return F.linear(value, self.weight(name + ".weight"))

    def mark(self, name, value):
        self.events[name] = value
        return value

    def feedforward(self, state):
        if self.parent == "qwen":
            hidden = self.mark(
                "attn_post_norm",
                rms(state, self.weight("post_attention_norm.weight"), self.eps),
            )
            value = self.gated(
                self.linear("ffn_gate", hidden), self.linear("ffn_up", hidden), "silu"
            )
            return state + self.mark("ffn_out", self.linear("ffn_down", value))
        shared = self.mark(
            "ffn_norm_1", rms(state, self.weight("ffn_norm.weight"), self.eps)
        )
        shared = self.gated(
            self.linear("ffn_gate", shared), self.linear("ffn_up", shared), "gelu"
        )
        shared = self.linear("ffn_down", shared)
        shared = self.mark(
            "ffn_mlp", rms(shared, self.weight("post_ffw_norm_1.weight"), self.eps)
        )
        normalized = self.mark(
            "ffn_norm_2", rms(state, self.weight("pre_ffw_norm_2.weight"), self.eps)
        )
        route = (
            rms(state, None, self.eps)
            * self.weight("ffn_gate_inp.scale")
            / math.sqrt(self.width)
        )
        logits = self.mark("ffn_moe_logits", self.linear("ffn_gate_inp", route))
        scores, selected = logits.topk(
            self.source.field("gemma4.expert_used_count"), dim=-1
        )
        probabilities = scores.softmax(dim=-1)
        combined = torch.zeros_like(state)
        scales = self.weight("ffn_down_exps.scale")
        fast_step = len(state) == 1 and hasattr(self.source, "expert_step")
        if fast_step:
            combined = self.source.expert_step(
                self.prefix, normalized, selected, probabilities, scales
            )
        fast_batch = 1 < len(state) <= getattr(self.source, "routed_prefill", 0)
        if fast_batch:
            combined = torch.cat(
                [
                    self.source.expert_batch(self.prefix, h, s, p, scales)
                    for h, s, p in zip(
                        normalized.split(8),
                        selected.split(8),
                        probabilities.split(8),
                        strict=True,
                    )
                ]
            )
        grouped = (
            not fast_batch
            and len(state) > 32
            and getattr(self.source, "prefill_group", 0) > 0
        )
        if grouped:
            try:
                combined = self.source.expert_prefill(
                    self.prefix, normalized, selected, probabilities, scales
                )
            except torch.cuda.OutOfMemoryError:
                self.source.prefill_group = 0
                grouped = False
        for expert in () if fast_step or fast_batch or grouped else selected.unique():
            rows, ranks = (selected == expert).nonzero(as_tuple=True)
            gate, up = self.source.read(
                self.prefix + "ffn_gate_up_exps.weight", int(expert)
            ).chunk(2, dim=0)
            down = self.source.read(self.prefix + "ffn_down_exps.weight", int(expert))
            hidden = F.gelu(
                F.linear(normalized[rows], gate), approximate="tanh"
            ) * F.linear(normalized[rows], up)
            result = F.linear(hidden, down) * scales[expert]
            combined.index_add_(0, rows, result * probabilities[rows, ranks, None])
        combined = self.mark(
            "ffn_moe", rms(combined, self.weight("post_ffw_norm_2.weight"), self.eps)
        )
        total = rms(shared + combined, self.weight("post_ffw_norm.weight"), self.eps)
        return (state + total) * self.weight("layer_output_scale.weight")

    def recurrent(
        self,
        normalized,
        *,
        repeat_interleave=False,
        query_scale=True,
        norm_epsilon=True,
        cache=None,
    ):
        key_size = self.source.field("qwen35.ssm.state_size")
        key_heads = self.source.field("qwen35.ssm.group_count")
        value_heads = self.source.field("qwen35.ssm.time_step_rank")
        key_width = key_size * key_heads
        value_width = self.source.field("qwen35.ssm.inner_size")
        value_size = value_width // value_heads
        qkv = self.mark("linear_attn_qkv_mixed", self.linear("attn_qkv", normalized))
        convolution = self.weight("ssm_conv1d.weight")
        if convolution.shape != (qkv.shape[-1], 4):
            raise ValueError(
                f"Unexpected recurrent convolution shape {convolution.shape}"
            )
        prior = cache.get("convolution") if cache is not None else None
        prior = qkv.new_zeros((3, qkv.shape[-1])) if prior is None else prior
        joined = torch.cat((prior, qkv), dim=0)
        convolved = F.conv1d(
            joined.T[None], convolution[:, None], groups=qkv.shape[-1]
        )[0].T
        if cache is not None:
            cache["convolution"] = joined[-3:].clone()
        self.mark("conv_output_raw", convolved)
        q, k, v = F.silu(convolved).split((key_width, key_width, value_width), dim=-1)
        q, k = (part.reshape(-1, key_heads, key_size) for part in (q, k))
        if norm_epsilon:
            q, k = (
                part / (part.square().sum(-1, keepdim=True) + self.eps).sqrt()
                for part in (q, k)
            )
        else:
            q, k = (F.normalize(part, dim=-1, eps=self.eps) for part in (q, k))
        repetitions = value_heads // key_heads
        if repeat_interleave:
            q, k = (part.repeat_interleave(repetitions, dim=1) for part in (q, k))
        else:
            q, k = (part.repeat(1, repetitions, 1) for part in (q, k))
        if query_scale:
            q = q / math.sqrt(key_size)
        v = v.reshape(-1, value_heads, value_size)
        beta = self.linear("ssm_beta", normalized).sigmoid()
        alpha = self.linear("ssm_alpha", normalized) + self.weight("ssm_dt.bias")
        retention = (F.softplus(alpha) * self.weight("ssm_a")).exp()
        memory = cache.get("memory") if cache is not None else None
        memory = (
            v.new_zeros((value_heads, key_size, value_size))
            if memory is None
            else memory
        )
        value, memory = self.delta_scan(q, k, v, beta, retention, memory)
        if cache is not None:
            cache["memory"] = memory
        gate = self.linear("attn_gate", normalized).reshape_as(value)
        result = rms(value, self.weight("ssm_norm.weight"), self.eps) * F.silu(gate)
        final = self.mark("final_output", result.flatten(1))
        return self.mark("linear_attn_out", self.linear("ssm_out", final))

    def attention(self, normalized, cache=None):
        count = len(normalized)
        start = cache.get("position", 0) if cache is not None else 0
        positions = torch.arange(start, start + count, device=normalized.device)
        if self.parent == "qwen":
            key_heads = self.source.field("qwen35.attention.head_count_kv")
            size = self.source.field("qwen35.attention.key_length")
            combined = self.linear("attn_q", normalized).reshape(
                count, self.heads, 2, size
            )
            query, gate = combined.unbind(dim=2)
            key = self.linear("attn_k", normalized).reshape(count, key_heads, size)
            payload = self.linear("attn_v", normalized).reshape_as(key)
            query = rms(query, self.weight("attn_q_norm.weight"), self.eps)
            key = rms(key, self.weight("attn_k_norm.weight"), self.eps)
            base = self.source.field("qwen35.rope.freq_base")
            dimensions = self.source.field("qwen35.rope.dimension_count")
            query, key = (
                rotary(part, positions, base, dimensions) for part in (query, key)
            )
            temperature = size**-0.5
            window = start + count
        else:
            local = self.source.field("gemma4.attention.sliding_window_pattern")[
                self.number
            ]
            suffix = "_swa" if local else ""
            size = self.source.field("gemma4.attention.key_length" + suffix)
            keys = self.source.field("gemma4.attention.head_count_kv")
            key_heads = keys[self.number] if isinstance(keys, list) else keys
            query = self.linear("attn_q", normalized).reshape(count, self.heads, size)
            raw = self.linear("attn_k", normalized).reshape(count, key_heads, size)
            payload = (
                self.linear("attn_v", normalized).reshape_as(raw)
                if self.has("attn_v.weight")
                else raw
            )
            query = rms(query, self.weight("attn_q_norm.weight"), self.eps)
            key = rms(raw, self.weight("attn_k_norm.weight"), self.eps)
            payload = rms(payload, None, self.eps)
            base = self.source.field("gemma4.rope.freq_base" + suffix)
            scale = None if local else self.source.read("rope_freqs.weight")
            query, key = (
                rotary(part, positions, base, frequency_scale=scale)
                for part in (query, key)
            )
            temperature = 1.0
            window = (
                self.source.field("gemma4.attention.sliding_window")
                if local
                else start + count
            )
        if cache is not None:
            if "keys" in cache:
                key = torch.cat((cache["keys"], key), dim=0)
                payload = torch.cat((cache["values"], payload), dim=0)
            cache.update(keys=key, values=payload)
        key, payload = (
            part.repeat_interleave(self.heads // key_heads, dim=1)
            for part in (key, payload)
        )
        source_positions = torch.arange(len(key), device=normalized.device)
        allowed = positions[:, None] >= source_positions[None]
        allowed &= positions[:, None] - source_positions[None] < window
        value = F.scaled_dot_product_attention(
            query.transpose(0, 1),
            key.transpose(0, 1),
            payload.transpose(0, 1),
            attn_mask=allowed,
            scale=temperature,
        )
        value = value.transpose(0, 1).flatten(1)
        if self.parent == "qwen":
            value = value * gate.flatten(1).sigmoid()
        return self.mark("attn_output", self.linear("attn_output", value))

    def __call__(self, state, cache=None):
        self.events = {}
        if (
            len(state) == 1
            and self.parent == "qwen"
            and getattr(self.source, "prefetch_dense", False)
        ):
            self.source.prepare_feedforward(self.prefix)
        normalized = self.mark(
            "attn_norm", rms(state, self.weight("attn_norm.weight"), self.eps)
        )
        if self.parent == "qwen" and self.has("attn_qkv.weight"):
            update = self.recurrent(normalized, cache=cache)
        else:
            update = self.attention(normalized, cache=cache)
        if self.parent == "gemma":
            update = self.mark(
                "attn_post_norm",
                rms(update, self.weight("post_attention_norm.weight"), self.eps),
            )
        state = self.mark(
            "attn_residual" if self.parent == "qwen" else "attn_out", state + update
        )
        output = self.feedforward(state)
        if cache is not None:
            cache["position"] = cache.get("position", 0) + len(state)
        return output
