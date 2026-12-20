"""Compile a parent-independent Quinella package from the full local GGUFs."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from balanced_tokenizer import ParentVocabulary, Tokenizer
from breed import sha256
from weight_fusion_gguf import Weights
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package


DEFAULT_DIRECTORY = Path(__file__).resolve().parent / "artifacts/quinella-27b"
PRESET_PHASE = math.pi / 4
TEXT_SHARES = (0.5, 0.5)
ROUTED = 8


def rms(tensor, dims=(-2, -1)):
    return tensor.square().mean(dim=dims, keepdim=True).sqrt()


def unit(tensor):
    return tensor / rms(tensor).clamp_min(1e-12)


def legacy_quantum_fuse(first, second, phase):
    """Legacy classical blend combining midpoint, cross products, and a symmetric readout term."""
    if first.shape != second.shape:
        raise ValueError(
            f"Aligned operator shapes differ: {first.shape} and {second.shape}"
        )
    shape = first.shape
    if first.ndim == 1:
        first, second = first[:, None], second[:, None]
    elif first.shape[-2] < first.shape[-1]:
        first, second = first.transpose(-1, -2), second.transpose(-1, -2)
    a_size, b_size = rms(first), rms(second)
    a, b = unit(first), unit(second)
    midpoint = (a + b) * TEXT_SHARES[0]
    forward = a.transpose(-1, -2) @ b / a.shape[-2]
    reverse = forward.transpose(-1, -2).contiguous()
    path_energy = (forward.square() + reverse.square()).sum(dim=(-1, -2), keepdim=True)
    # Real part of P_plus* P_plus - P_minus* P_minus after phase and Hadamard.
    interference = (
        forward.transpose(-1, -2) @ reverse + reverse.transpose(-1, -2) @ forward
    ) / path_energy.clamp_min(1e-12)
    classical = unit(midpoint @ ((forward + reverse) * 0.5))
    phased = math.cos(phase) * unit(midpoint @ interference)
    result = (
        unit(midpoint + 0.20 * classical + 0.20 * phased) * (a_size * b_size).sqrt()
    )
    result = torch.where((a_size * b_size) > 1e-24, result, (first + second) * 0.5)
    if len(shape) > 1 and shape[-2] < shape[-1]:
        result = result.transpose(-1, -2)
    return result.reshape(shape)


def quantum_fuse(first, second, phase):
    """Classical disagreement-gated blend of two aligned operators."""
    if first.shape != second.shape:
        raise ValueError(
            f"Aligned operator shapes differ: {first.shape} and {second.shape}"
        )
    if first.ndim == 1:
        return first * 0.5 + second * 0.5
    transposed = first.shape[-2] < first.shape[-1]
    if transposed:
        first, second = first.transpose(-1, -2), second.transpose(-1, -2)
    midpoint = first * 0.5 + second * 0.5
    difference = first * 0.5 - second * 0.5
    cross = unit(first).transpose(-1, -2) @ unit(second) / first.shape[-2]
    order = cross - cross.transpose(-1, -2)
    ordered_update = difference @ order
    # The interference term subtracts the energy of the two paths separately.
    # Its remaining Gram matrix depends on the difference between their orders.
    interference = -(midpoint @ (order.transpose(-1, -2) @ order))
    scale = rms(difference)
    ordered_update = ordered_update * (
        scale / torch.maximum(rms(ordered_update), scale).clamp_min(1e-12)
    )
    interference = interference * (
        scale / torch.maximum(rms(interference), scale).clamp_min(1e-12)
    )
    result = midpoint + 0.20 * (ordered_update + math.cos(phase) * interference)
    return result.transpose(-1, -2) if transposed else result


def combine_ffn_functions(first, second):
    """Compile equal parent FFN outputs into one partitioned gated FFN."""
    for tensors in (first, second):
        if (
            tensors["gate"].shape != tensors["up"].shape
            or tensors["down"].shape[1] != tensors["gate"].shape[0]
        ):
            raise ValueError(
                "A feed-forward block has inconsistent hidden channel shapes"
            )
    if (
        first["gate"].shape[1] != second["gate"].shape[1]
        or first["down"].shape[0] != second["down"].shape[0]
    ):
        raise ValueError("Both functions must use the same residual coordinates")
    return {
        "gate": torch.cat((first["gate"], second["gate"]), dim=0),
        "up": torch.cat((first["up"], second["up"]), dim=0),
        "down": torch.cat((first["down"], second["down"]), dim=1) * 0.5,
        "partition": first["gate"].shape[0],
    }


def resize(tensor, length, axis):
    if tensor.shape[axis] == length:
        return tensor
    moved = tensor.movedim(axis, -1)
    shape = moved.shape
    samples = moved.reshape(-1, 1, shape[-1])
    if length <= shape[-1]:
        resized = F.adaptive_avg_pool1d(samples, length)
    else:
        resized = F.interpolate(
            samples, size=length, mode="linear", align_corners=False
        )
    return resized.reshape(*shape[:-1], length).movedim(-1, axis)


def canonical_axes(first, second, width):
    """Match each parent's PCA coordinates on paired observations."""
    if width > min(*first.shape, *second.shape):
        raise ValueError("The common width exceeds the paired calibration rank")
    directions = []
    coordinates = []
    for samples in (first, second):
        samples = F.normalize(samples - samples.mean(dim=0), dim=-1)
        _, _, axes = torch.pca_lowrank(
            samples, q=min(width + 16, *samples.shape), center=False, niter=2
        )
        directions.append(axes)
        projected = samples @ axes
        coordinates.append(projected / projected.std(dim=0).clamp_min(1e-5))
    u, _, vh = torch.linalg.svd(coordinates[0].T @ coordinates[1], full_matrices=False)
    return (directions[0] @ u[:, :width]).contiguous(), (
        directions[1] @ vh.T[:, :width]
    ).contiguous()


def common_axes(first, second, width):
    """Fit a shared space using equal-energy observations from both parents."""
    if width <= min(first.shape[1], second.shape[1]):
        return canonical_axes(first, second, width)
    if width > min(first.shape[0], first.shape[1] + second.shape[1]):
        raise ValueError("Insufficient observations for the requested shared width")
    observations = [
        F.normalize(samples - samples.mean(dim=0), dim=-1)
        for samples in (first, second)
    ]
    combined = torch.cat(observations, dim=-1) / math.sqrt(2)
    _, _, directions = torch.pca_lowrank(combined, q=width, center=False, niter=2)
    first_axis, second_axis = directions.split((first.shape[1], second.shape[1]), dim=0)
    return F.normalize(first_axis, dim=0).contiguous(), F.normalize(
        second_axis, dim=0
    ).contiguous()


class Source:
    def __init__(self, path, io, device):
        self.path = path
        self.reader = gguf.GGUFReader(path)
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}
        self.io = io
        self.device = device
        self.used = set()

    def field(self, name, default=None):
        field = self.reader.fields.get(name)
        return field.contents() if field is not None else default

    def read(self, name, indices=None):
        tensor = self.tensors[name]
        self.used.add(name)
        data = tensor.data if indices is None else tensor.data[indices]
        value = self.io.dequantize(tensor, data)
        return torch.from_numpy(value if value.flags.writeable else value.copy()).to(
            self.device
        )

    def maybe(self, name):
        return self.read(name) if name in self.tensors else None

    def audit(self):
        return {
            "file": self.path.name,
            "tensors_read": len(self.used),
            "tensor_count": len(self.tensors),
            "source_parameters": sum(int(t.n_elements) for t in self.tensors.values()),
            "unmapped_tensors": sorted(self.tensors.keys() - self.used),
        }


@dataclass
class Frame:
    axis: torch.Tensor

    @property
    def width(self):
        return self.axis.shape[1]

    def hidden_in(self, weight, rows):
        return resize(weight @ self.axis, rows, -2)

    def hidden_out(self, weight, columns):
        return resize(self.axis.T @ weight, columns, -1)

    def scale(self, weight):
        return self.axis.square().T @ weight.reshape(-1)


def norm_or_one(source, name, width):
    value = source.maybe(name)
    return value if value is not None else torch.ones(width, device=source.device)


def means(blocks):
    return {key: sum(block[key] for block in blocks) / len(blocks) for key in blocks[0]}


def depth_indices(index, native_depth, child_depth):
    if native_depth < child_depth:
        return (
            min(native_depth - 1, (2 * index + 1) * native_depth // (2 * child_depth)),
        )
    return tuple(
        range(
            index * native_depth // child_depth,
            (index + 1) * native_depth // child_depth,
        )
    )


class TextBlock:
    def __init__(
        self,
        source,
        frame,
        index,
        family,
        expert_width,
        *,
        experts=ROUTED,
        dense_width=None,
    ):
        self.source = source
        self.frame = frame
        self.prefix = f"blk.{index}."
        self.family = family
        self.expert_width = expert_width
        self.experts = experts
        self.dense_width = dense_width or frame.width * 2

    def read(self, name, indices=None):
        return self.source.read(self.prefix + name, indices)

    def maybe(self, name):
        return self.source.maybe(self.prefix + name)

    def norm(self, name, width=None):
        return norm_or_one(
            self.source, self.prefix + name, width or self.frame.axis.shape[0]
        )

    def attention(self):
        frame = self.frame
        width = frame.width
        qkv = self.maybe("attn_qkv.weight")
        if qkv is not None:
            state = self.source.field("qwen35.ssm.state_size")
            groups = self.source.field("qwen35.ssm.group_count")
            key_size = state * groups
            q, k, v = qkv.split(
                (key_size, key_size, qkv.shape[0] - 2 * key_size), dim=0
            )
            gate = self.read("attn_gate.weight")
            output = self.read("ssm_out.weight")
            alpha = self.read("ssm_alpha.weight")
            beta = self.read("ssm_beta.weight")
            decay = self.read("ssm_a")
            step = self.read("ssm_dt.bias")
            spatial = self.read("ssm_conv1d.weight")
            mixed = (
                frame.hidden_in(gate, width)
                + frame.hidden_in(alpha, width)
                + frame.hidden_in(beta, width)
            ) / 3
            filters = resize(spatial, width, 0)
            decay = resize(decay - step.abs(), width, 0)
            output = output * resize(self.read("ssm_norm.weight"), output.shape[1], 0)
        else:
            raw_q = self.read("attn_q.weight")
            q = raw_q
            if self.family == "qwen":
                heads = self.source.field("qwen35.attention.head_count")
                query, gate = raw_q.view(heads, 2, -1, raw_q.shape[-1]).unbind(dim=1)
                q, gate = (
                    query.reshape(-1, raw_q.shape[-1]),
                    gate.reshape(-1, raw_q.shape[-1]),
                )
            else:
                gate = q
            k = self.maybe("attn_k.weight")
            k = q if k is None else k
            v = self.maybe("attn_v.weight")
            v = k if v is None else v
            output = self.read("attn_output.weight")
            q = q * resize(self.norm("attn_q_norm.weight", 1), q.shape[0], 0)[:, None]
            k_norm = self.norm("attn_k_norm.weight", 1)
            k = k * resize(k_norm, k.shape[0], 0)[:, None]
            mixed = frame.hidden_in(gate, width)
            normalized = resize(k_norm, width, 0)
            filters = normalized[:, None] * torch.tensor(
                [0.125, 0.125, 0.25, 0.5], device=k.device
            )
            decay = -0.5 * normalized.abs()
        pre = self.read("attn_norm.weight")
        if self.family == "gemma":
            output = output * self.read("post_attention_norm.weight")[:, None]
        return {
            "query": frame.hidden_in(q, width),
            "key": frame.hidden_in(k, width),
            "value": frame.hidden_in(v, width),
            "attention_out": frame.hidden_out(output, width),
            "attention_norm": frame.scale(pre),
            "temporal_gate": mixed,
            "temporal_filter": resize(filters, 4, -1),
            "temporal_decay": decay,
        }

    def feedforward(self, *, draft=False):
        frame = self.frame
        width = frame.width
        gate = self.read("ffn_gate.weight")
        up = self.read("ffn_up.weight")
        down = self.read("ffn_down.weight")
        if self.family == "qwen":
            pre = self.read("post_attention_norm.weight")
            post = torch.ones_like(pre)
        else:
            pre = self.read("ffn_norm.weight")
            post = self.read("post_ffw_norm.weight")
            scale = self.read("layer_output_scale.weight").reshape(())
            post = post * scale
            if not draft:
                post = post * self.read("post_ffw_norm_1.weight")
        dense_width = width if draft else self.dense_width
        block = {
            "ffn_gate": frame.hidden_in(gate, dense_width),
            "ffn_up": frame.hidden_in(up, dense_width),
            "ffn_down": frame.hidden_out(down * post[:, None], dense_width),
            "ffn_norm": frame.scale(pre),
        }
        if draft:
            return block
        if self.family == "qwen":
            experts = self.dense_experts(gate, up, down, post)
        else:
            experts = self.routed_experts()
        return block | experts

    def dense_experts(self, gate, up, down, post):
        frame = self.frame
        width = self.expert_width
        gates = gate.chunk(self.experts, dim=0)
        ups = up.chunk(self.experts, dim=0)
        downs = down.chunk(self.experts, dim=1)
        return {
            "router": torch.stack([part.mean(dim=0) @ frame.axis for part in gates]),
            "expert_gate": torch.stack(
                [frame.hidden_in(part, width) for part in gates]
            ),
            "expert_up": torch.stack([frame.hidden_in(part, width) for part in ups]),
            "expert_down": torch.stack(
                [frame.hidden_out(part * post[:, None], width) for part in downs]
            ),
        }

    def routed_experts(self):
        frame = self.frame
        width = self.expert_width
        count = self.source.field("gemma4.expert_count")
        router = self.read("ffn_gate_inp.weight") * self.read("ffn_gate_inp.scale")
        pre = self.read("pre_ffw_norm_2.weight")
        post = (
            self.read("post_ffw_norm_2.weight")
            * self.read("post_ffw_norm.weight")
            * self.read("layer_output_scale.weight")
        )
        scales = self.read("ffn_down_exps.scale")
        gates, ups, downs = [], [], []
        for group in range(self.experts):
            span = slice(
                group * count // self.experts, (group + 1) * count // self.experts
            )
            gate, up = (
                self.read("ffn_gate_up_exps.weight", span).mean(dim=0).chunk(2, dim=0)
            )
            down = (
                self.read("ffn_down_exps.weight", span) * scales[span, None, None]
            ).mean(dim=0)
            gates.append(frame.hidden_in(gate * pre, width))
            ups.append(frame.hidden_in(up * pre, width))
            downs.append(frame.hidden_out(down * post[:, None], width))
        return {
            "router": frame.hidden_in(router, self.experts),
            "expert_gate": torch.stack(gates),
            "expert_up": torch.stack(ups),
            "expert_down": torch.stack(downs),
        }


def write_pair(output, prefix, first, second, phase):
    if first.keys() != second.keys():
        raise ValueError(f"Incompatible component roles at {prefix}")
    for name in first:
        weight = quantum_fuse(first[name], second[name], phase)
        if not torch.isfinite(weight).all():
            raise ValueError(f"Nonfinite weights at {prefix}{name}")
        output[prefix + name] = weight.to(
            device="cpu", dtype=torch.float16
        ).contiguous()


def align_text(sources, vocabularies, width):
    shared = sorted(vocabularies[0].ids.keys() & vocabularies[1].ids.keys())
    ranked = sorted(
        shared,
        key=lambda piece: vocabularies[0].ranks[piece] + vocabularies[1].ranks[piece],
    )
    count = max(4096, width * 2)
    selected = [ranked[index * len(ranked) // count] for index in range(count)]
    samples = [
        source.read("token_embd.weight", [vocab.ids[piece] for piece in selected])
        for source, vocab in zip(sources, vocabularies, strict=True)
    ]
    return tuple(Frame(axis) for axis in common_axes(*samples, width))


def project_vocab(source, frame, name):
    count = source.tensors[name].data.shape[0]
    projected = torch.empty(
        count, frame.width, device=source.device, dtype=torch.float16
    )
    for start in range(0, count, 4096):
        span = slice(start, min(count, start + 4096))
        projected[span] = (source.read(name, span) @ frame.axis).to(torch.float16)
    return projected


def lexical_pair(output, key, sources, frames, names, maps, phase):
    projected = [
        project_vocab(source, frame, name)
        for source, frame, name in zip(sources, frames, names, strict=True)
    ]
    size = len(maps[0][1]) - 1
    children = torch.empty(size, frames[0].width, dtype=torch.float16)
    for start in range(0, size, 4096):
        end = min(size, start + 4096)
        pair = []
        for weight, (rows, offsets) in zip(projected, maps, strict=True):
            picks = torch.from_numpy(rows[offsets[start] : offsets[end]]).to(
                weight.device, torch.int64
            )
            counts = torch.from_numpy(np.diff(offsets[start : end + 1])).to(
                weight.device, torch.int64
            )
            values = weight.index_select(0, picks).float()
            pair.append(torch.segment_reduce(values, reduce="mean", lengths=counts))
        children[start:end] = quantum_fuse(*pair, phase).to("cpu", torch.float16)
    output[key] = children


def compile_text(
    output,
    qwen,
    gemma,
    frames,
    maps,
    depth,
    phase,
    *,
    experts=ROUTED,
    expert_width=None,
    dense_width=None,
):
    qframe, gframe = frames
    sources = (qwen, gemma)
    for child_name, native_names in (
        ("token_embedding", ("token_embd.weight",) * 2),
        ("output", ("output.weight", "token_embd.weight")),
    ):
        print(f"Fusing {child_name} across the new vocabulary", flush=True)
        lexical_pair(
            output, f"text.{child_name}", sources, frames, native_names, maps, phase
        )
    global_q = {"output_norm": qframe.scale(qwen.read("output_norm.weight"))}
    global_g = {"output_norm": gframe.scale(gemma.read("output_norm.weight"))}
    rope = resize(gemma.read("rope_freqs.weight").reciprocal(), qframe.width // 32, 0)
    global_q["rope_scale"] = torch.ones_like(rope)
    global_g["rope_scale"] = rope
    write_pair(output, "text.", global_q, global_g, phase)
    counts = (
        qwen.field("qwen35.block_count") - qwen.field("qwen35.nextn_predict_layers"),
        gemma.field("gemma4.block_count"),
    )

    @lru_cache(maxsize=2)
    def block(parent, index):
        compiler = TextBlock(
            sources[parent],
            frames[parent],
            index,
            ("qwen", "gemma")[parent],
            expert_width or qframe.width // 4,
            experts=experts,
            dense_width=dense_width,
        )
        return compiler.attention() | compiler.feedforward()

    for index in range(depth):
        first, second = [
            means(
                [
                    block(parent, layer)
                    for layer in depth_indices(index, counts[parent], depth)
                ]
            )
            for parent in range(2)
        ]
        write_pair(output, f"text.block.{index}.", first, second, phase)
        if (index + 1) % 4 == 0 or index + 1 == depth:
            print(f"Fused text blocks {index + 1}/{depth}", flush=True)


def compile_draft(output, qwen, assistant, frames, maps, phase, width=None):
    qtext, gtext = frames
    width = width or qtext.width
    qframe, gframe = [Frame(frame.axis[:, :width]) for frame in frames]
    gwidth = assistant.field("gemma4-assistant.embedding_length")
    if gwidth is None:
        gwidth = assistant.tensors["token_embd.weight"].data.shape[-1]
    # The separate assistant learns its own hidden space. The post-projection aligns it to its parent.
    post = assistant.read("nextn.post_projection.weight")
    away = post.T @ gframe.axis
    draft_axis = torch.linalg.qr(away, mode="reduced").Q
    g_draft = Frame(draft_axis)
    if g_draft.width != qframe.width:
        raise ValueError(f"Child width must be at most the draft width {gwidth}")
    q_count = qwen.field("qwen35.block_count")
    q_index = q_count - 1
    qblock = TextBlock(qwen, qframe, q_index, "qwen", qframe.width // 4)
    first = qblock.attention() | qblock.feedforward(draft=True)
    g_indices = sorted(
        {
            int(name.split(".")[1])
            for name in assistant.tensors
            if name.startswith("blk.")
        }
    )
    second_parts = []
    for index in g_indices:
        block = TextBlock(assistant, g_draft, index, "gemma", qframe.width // 4)
        second_parts.append(block.attention() | block.feedforward(draft=True))
    second = means(second_parts)
    q_pre = qblock.read("nextn.eh_proj.weight").chunk(2, dim=1)
    g_pre = assistant.read("nextn.pre_projection.weight").chunk(2, dim=1)
    first |= {
        "join": torch.cat([qframe.axis.T @ part @ qtext.axis for part in q_pre], dim=1),
        "join_embed_norm": qtext.scale(qblock.read("nextn.enorm.weight")),
        "join_state_norm": qtext.scale(qblock.read("nextn.hnorm.weight")),
        "output_norm": qframe.scale(qblock.read("nextn.shared_head_norm.weight")),
        "post": qtext.axis.T @ qframe.axis,
        "rope_scale": torch.ones(qframe.width // 16, device=qwen.device),
    }
    gnorm = (post.square() @ assistant.read("output_norm.weight")) / post.square().sum(
        dim=1
    ).clamp_min(1e-12)
    second |= {
        "join": torch.cat(
            [g_draft.axis.T @ part @ gtext.axis for part in g_pre], dim=1
        ),
        "join_embed_norm": gtext.scale(gnorm),
        "join_state_norm": gtext.scale(gnorm),
        "output_norm": g_draft.scale(assistant.read("output_norm.weight")),
        "post": gtext.axis.T @ post @ g_draft.axis,
        "rope_scale": resize(
            assistant.read("rope_freqs.weight").reciprocal(), qframe.width // 16, 0
        ),
    }
    write_pair(output, "draft.", first, second, phase)
    lexical_pair(
        output,
        "draft.token_embedding",
        (qwen, assistant),
        (qframe, g_draft),
        ("token_embd.weight", "token_embd.weight"),
        maps,
        phase,
    )


def build(args, directory):
    from balanced_vision import compile_encoder
    from fullsize_weights import StreamWriter

    torch.manual_seed(759145)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    components = (
        local_package(args.source_store, "qwen3.8", args.qwen_tag),
        local_package(args.source_store, "gemma4", args.gemma_tag),
    )
    with (
        torch.inference_mode(),
        Weights(directory=args.engine_directory.resolve()) as io,
    ):
        qwen, gemma = [
            Source(package["model"], io, args.device) for package in components
        ]
        q_image, g_image = [
            Source(package["projector"], io, args.device) for package in components
        ]
        assistant = Source(components[1]["draft"], io, args.device)
        print(
            "Reading both tokenizer packages and fitting shared coordinates", flush=True
        )
        vocabs = [ParentVocabulary.read(source) for source in (qwen, gemma)]
        tokenizer = Tokenizer.combine(*vocabs)
        tokenizer.save(directory / "tokenizer.json")
        frames = align_text((qwen, gemma), vocabs, args.width)
        maps = [vocab.lexical_rows(tokenizer.pieces) for vocab in vocabs]
        weights = StreamWriter(directory)
        compile_text(
            weights,
            qwen,
            gemma,
            frames,
            maps,
            args.depth,
            args.phase,
            experts=args.experts,
            expert_width=args.expert_width,
            dense_width=args.dense_width,
        )
        print("Fusing the embedded and standalone draft weights", flush=True)
        compile_draft(
            weights, qwen, assistant, frames, maps, args.phase, args.draft_width
        )
        image_width = args.vision_width
        print("Fusing the vision encoders and their projectors", flush=True)
        image_depth = compile_encoder(
            weights, q_image, g_image, frames, image_width, args.phase
        )
        sources = {
            "qwen_text": qwen,
            "gemma_text": gemma,
            "qwen_vision": q_image,
            "gemma_vision": g_image,
            "gemma_draft": assistant,
        }
        audit = {name: source.audit() for name, source in sources.items()}
        skipped = {
            name: row["unmapped_tensors"]
            for name, row in audit.items()
            if row["unmapped_tensors"]
        }
        if skipped:
            raise ValueError(f"The compiler has not mapped these weights: {skipped}")
        q_options, g_options = [
            json.loads(package["params"].read_text(encoding="utf-8"))
            for package in components
        ]
        temperature = math.sqrt(
            q_options.get("temperature", 1.0) * g_options.get("temperature", 1.0)
        )
        top_p = math.sqrt(q_options.get("top_p", 0.95) * g_options.get("top_p", 0.95))
        licenses = [
            package["license"].read_text(encoding="utf-8") for package in components
        ]
        (directory / "LICENSES.txt").write_text(
            "\n\n".join(dict.fromkeys(licenses)), encoding="utf-8"
        )
        config = {
            "architecture": "quinella",
            "format": 2,
            "width": args.width,
            "depth": args.depth,
            "attention_heads": 16,
            "draft_heads": 8,
            "sliding_window": 128,
            "experts": args.experts,
            "expert_width": args.expert_width,
            "active_experts": 8,
            "dense_width": args.dense_width,
            "draft_width": args.draft_width,
            "image_size": 224,
            "image_width": image_width,
            "image_depth": image_depth,
            "vocab_size": tokenizer.size,
            "context": 1024,
            "temperature": temperature,
            "top_p": top_p,
            "rope_base": math.sqrt(
                qwen.field("qwen35.rope.freq_base")
                * gemma.field("gemma4.rope.freq_base")
            ),
            "rope_base_local": math.sqrt(
                qwen.field("qwen35.rope.freq_base")
                * gemma.field("gemma4.rope.freq_base_swa")
            ),
            "phase_radians": args.phase,
            "parent_amplitudes": TEXT_SHARES,
            "fusion_kernel": "disagreement_phase",
            "parent_files": audit,
            "parameters": weights.parameters,
            "tokenizer": {
                "shared": len(vocabs[0].ids.keys() & vocabs[1].ids.keys()),
                "parents": [
                    {"ordinary_pieces": len(vocab.ids), "native_merges": vocab.merges}
                    for vocab in vocabs
                ],
            },
        }
        if not 26_000_000_000 <= weights.parameters <= 28_000_000_000:
            raise ValueError(
                f"Expected a full-size child near 27B, got {weights.parameters:,}"
            )
        weights.finish()
        print(
            f"Saved {config['parameters']:,} parameters in full precision and Q4",
            flush=True,
        )
        config["weights_index_sha256"] = sha256(directory / "weights.index.json")
        (directory / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-store", type=Path, default=MODEL_STORE)
    parser.add_argument("--qwen-tag", default="27b")
    parser.add_argument("--gemma-tag", default="26b")
    parser.add_argument(
        "--engine-directory", type=Path, default=OPENWEBUI_ROOT / "llama.cpp"
    )
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--width", type=int, default=3968)
    parser.add_argument("--depth", type=int, default=60)
    parser.add_argument("--dense-width", type=int, default=9760)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--expert-width", type=int, default=256)
    parser.add_argument("--draft-width", type=int, default=1024)
    parser.add_argument("--vision-width", type=int, default=1152)
    parser.add_argument("--phase", type=float, default=PRESET_PHASE)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.depth < 2 or args.depth % 2 or args.width % 32 or args.width < 2816:
        parser.error(
            "Use an even depth and a full-size width at least 2816 in multiples of 32"
        )
    if (
        args.experts not in (16, 32, 64, 128)
        or args.draft_width % 32
        or not 128 <= args.draft_width <= 1024
    ):
        parser.error("Unsupported expert count or draft width")
    if not math.isfinite(args.phase):
        parser.error("The phase must be a finite number")
    destination = args.directory.resolve()
    if destination.exists():
        parser.error(f"The child directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as build_dir:
        temporary = Path(build_dir).resolve()
        if temporary.parent != destination.parent:
            raise ValueError(
                "The build is outside the requested model directory's parent"
            )
        build(args, temporary)
        temporary.rename(destination)
    print(f"Saved {destination / 'weights.index.json'}", flush=True)


if __name__ == "__main__":
    main()
