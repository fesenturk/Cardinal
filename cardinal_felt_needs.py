"""Decode short-lived bodily motivations from a resident's measured working-memory firing pattern."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

WEIGHTS = (
    Path(__file__).resolve().parent
    / "artifacts/embodied-action-policy/focused-needs.pt"
)
AXES = ("thirst", "sexual_desire")


@lru_cache(maxsize=4)
def working_basis(width):
    axes = torch.randn(384, width, generator=torch.Generator().manual_seed(71437))
    return torch.linalg.qr(axes, mode="reduced").Q.contiguous()


@lru_cache(maxsize=256)
def described_needs(words):
    """Score a generated description against the calibrated axes without stimulating the resident."""
    from embodied_policy import vector

    weights = calibration()
    if weights is None:
        return {}
    width = weights["weight"].shape[1]
    projected = (F.normalize(vector(words), dim=0) @ working_basis(width) * 12).tanh()
    return decode_needs(projected, 1.0)


@lru_cache(maxsize=1)
def calibration():
    if not WEIGHTS.is_file():
        return None
    model = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if tuple(model["axes"]) != AXES:
        raise ValueError("Incompatible interoception calibration")
    return model


def decode_needs(cortical, confidence):
    model = calibration()
    if model is None or cortical is None or confidence <= 0:
        return {}
    x = F.normalize(cortical - cortical.mean(), dim=0)
    if x.shape != model["weight"].shape[1:]:
        return {}
    values = (model["weight"] @ x + model["bias"]).sigmoid() * confidence
    return {key: round(float(v), 4) for key, v in zip(AXES, values)}
