"""Compile the two image encoders and their text connectors into a shared vision stack."""

import math

import torch
from torch.nn import functional as F

from balanced_fusion import (
    Frame,
    canonical_axes,
    depth_indices,
    means,
    norm_or_one,
    resize,
    write_pair,
)


GRID = 14


def patch_inputs(qwen, gemma):
    original = qwen.read("v.patch_embd.weight").flatten(1) + qwen.read(
        "v.patch_embd.weight.1"
    ).flatten(1)
    first = (2 * original, qwen.read("v.patch_embd.bias") - original.sum(dim=1))
    second = gemma.read("v.patch_embd.weight").flatten(1)
    return first, (second, torch.zeros(second.shape[0], device=second.device))


def positions(qwen, gemma):
    flat = qwen.read("v.position_embd.weight")
    size = math.isqrt(flat.shape[0])
    first = F.interpolate(flat.T.reshape(1, -1, size, size), (GRID, GRID), mode="area")
    pair = gemma.read("v.position_embd.weight")
    row, column = resize(pair, GRID, 1)
    return first.reshape(flat.shape[1], -1).T, (
        row[:, None, :] + column[None, :, :]
    ).flatten(0, 1)


def block(source, frame, index, first):
    prefix = f"v.blk.{index}."
    width = frame.width
    native = frame.axis.shape[0]

    def read(name):
        return source.read(prefix + name)

    def zeros(name, length):
        value = source.maybe(prefix + name)
        return value if value is not None else torch.zeros(length, device=source.device)

    if first:
        projections = read("attn_qkv.weight").chunk(3, dim=0)
        biases = read("attn_qkv.bias").chunk(3, dim=0)
        attn_scale = ffn_scale = torch.ones(native, device=source.device)
    else:
        query = read("attn_q.weight")
        key = read("attn_k.weight")
        projections = (
            query * resize(read("attn_q_norm.weight"), native, 0)[:, None],
            key * resize(read("attn_k_norm.weight"), native, 0)[:, None],
            read("attn_v.weight"),
        )
        biases = tuple(torch.zeros(native, device=source.device) for _ in projections)
        attn_scale, ffn_scale = (
            read("attn_post_norm.weight"),
            read("ffn_post_norm.weight"),
        )

    out = read("attn_out.weight") * attn_scale[:, None]
    up = read("ffn_up.weight")
    gate = up if first else read("ffn_gate.weight")
    down = read("ffn_down.weight") * ffn_scale[:, None]
    norm1 = norm_or_one(source, prefix + "ln1.weight", native)
    norm2 = norm_or_one(source, prefix + "ln2.weight", native)
    result = {
        "attn_norm": frame.scale(norm1),
        "attn_norm_bias": zeros("ln1.bias", native) @ frame.axis,
        "attn_out": frame.axis.T @ out @ frame.axis,
        "attn_out_bias": zeros("attn_out.bias", native) @ frame.axis,
        "ffn_norm": frame.scale(norm2),
        "ffn_norm_bias": zeros("ln2.bias", native) @ frame.axis,
        "ffn_gate": frame.hidden_in(gate, width * 2),
        "ffn_up": frame.hidden_in(up, width * 2),
        "ffn_up_bias": resize(zeros("ffn_up.bias", up.shape[0]), width * 2, 0),
        "ffn_down": frame.hidden_out(down, width * 2),
        "ffn_down_bias": zeros("ffn_down.bias", native) @ frame.axis,
    }
    for name, weight, bias in zip(
        ("query", "key", "value"), projections, biases, strict=True
    ):
        result[name] = frame.axis.T @ weight @ frame.axis
        result[name + "_bias"] = bias @ frame.axis
    return result


def connectors(qwen, gemma, vision_frames, text_frames):
    q_vis, g_vis = (frame.axis for frame in vision_frames)
    q_text, g_text = (frame.axis for frame in text_frames)
    q_mlp = qwen.read("mm.0.weight")
    q_middle_bias = qwen.read("mm.0.bias")
    q_out = q_text.T @ qwen.read("mm.2.weight")
    q_last_bias = qwen.read("mm.2.bias") @ q_text
    post_norm = qwen.read("v.post_ln.weight")
    post_bias = qwen.read("v.post_ln.bias").repeat(4)
    # Compose the two connector matrices using the GELU derivative at the stored bias.
    q_derivative = 0.5 * (1 + torch.erf(q_middle_bias / math.sqrt(2)))
    q_derivative += (
        q_middle_bias * torch.exp(-q_middle_bias.square() / 2) / math.sqrt(2 * math.pi)
    )
    q_projector = (q_out * q_derivative) @ q_mlp
    first = {
        "connector": (q_projector * post_norm.repeat(4))
        @ torch.block_diag(*([q_vis] * 4)),
        "connector_bias": q_out @ F.gelu(q_middle_bias)
        + q_projector @ post_bias
        + q_last_bias,
    }
    raw_g = g_text.T @ gemma.read("mm.input_projection.weight")
    g_scale = gemma.read("v.std_scale")
    g_bias = gemma.read("v.std_bias")
    g_projector = (raw_g * g_scale) @ g_vis
    second = {
        "connector": g_projector.repeat(1, 4) / 4,
        "connector_bias": raw_g @ g_bias,
    }
    return first, second


def compile_encoder(output, qwen, gemma, text_frames, width, phase):
    patches = patch_inputs(qwen, gemma)
    observations = torch.rand(3072, patches[0][0].shape[1], device=qwen.device)
    sampled = [observations @ weight.T + bias for weight, bias in patches]
    frames = tuple(Frame(axis) for axis in canonical_axes(*sampled, width))
    stem = [
        {
            "patch": frame.axis.T @ weight,
            "patch_bias": bias @ frame.axis,
            "positions": pos @ frame.axis,
        }
        for frame, (weight, bias), pos in zip(
            frames, patches, positions(qwen, gemma), strict=True
        )
    ]
    write_pair(output, "vision.", *stem, phase)
    write_pair(output, "vision.", *connectors(qwen, gemma, frames, text_frames), phase)
    counts = [source.field("clip.vision.block_count") for source in (qwen, gemma)]
    depth = math.ceil(sum(counts) / 2)
    for index in range(depth):
        first, second = [
            means(
                [
                    block(source, frame, native, parent == 0)
                    for native in depth_indices(index, source_depth, depth)
                ]
            )
            for parent, (source, frame, source_depth) in enumerate(
                zip((qwen, gemma), frames, counts, strict=True)
            )
        ]
        write_pair(output, f"vision.block.{index}.", first, second, phase)
    return depth
