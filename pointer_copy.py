"""Learned copying from a visible conversation into the child's vocabulary."""

import torch

from balanced_tokenizer import ROLES


def mix(logits, scores, gate, tokens, allowed):
    allowed = allowed & (tokens >= len(ROLES))
    visible = allowed.any(dim=-1, keepdim=True)
    weights = ((2 * gate.sigmoid() - 1).clamp_min(0) * 0.65).unsqueeze(-1) * visible
    safe = allowed | ~visible
    position_mass = (
        scores.float().masked_fill(~safe, -torch.inf).softmax(dim=-1) * allowed
    )
    vocabulary = torch.zeros_like(logits).scatter_add(
        1, tokens.clamp_min(0), position_mass
    )
    normalizer = logits.logsumexp(dim=-1, keepdim=True)
    generation = logits + (-weights).log1p()
    copied = (vocabulary * weights).clamp_min(
        torch.finfo(logits.dtype).tiny
    ).log() + normalizer
    new = torch.logaddexp(generation, copied)
    return torch.where((vocabulary > 0) & (weights > 0), new, generation)
