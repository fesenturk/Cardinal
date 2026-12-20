"""A fitted outcome model of short voluntary movements near another resident."""

from functools import lru_cache
from pathlib import Path

import torch


WEIGHTS = Path(__file__).resolve().parent / "artifacts/cardinal-world/social-motion.pt"
ACTIONS = ("approach", "listen", "retreat", "explore")


def features(distance, novelty):
    return torch.stack(
        (
            torch.ones_like(distance),
            distance,
            distance.square(),
            novelty,
            distance * novelty,
        ),
        -1,
    )


@lru_cache(maxsize=1)
def weights():
    return (
        torch.load(WEIGHTS, map_location="cpu", weights_only=True)["coefficients"]
        if WEIGHTS.exists()
        else None
    )


@torch.inference_mode()
def choose(regulation, distance, rapport, previous=None):
    model = weights()
    if model is None or not regulation:
        return None
    curiosity = regulation.get("curiosity", 0.0)
    features_now = features(
        torch.tensor(min(1.0, max(0.0, distance / 10.0))),
        torch.tensor(float(curiosity)),
    )
    # Rows predict social contact, personal space, new scenery and walking effort.
    outcomes = (features_now @ model).clamp(0.0, 1.0)
    values = torch.tensor(
        [
            0.15 + 1.1 * max(0.0, regulation.get("affiliation", 0.0) + 0.25 * rapport),
            0.12
            + 1.35 * regulation.get("fear", 0.0)
            + 0.65 * regulation.get("nociception", 0.0),
            0.1 + 0.9 * curiosity,
            0.25 + 0.25 * regulation.get("sadness", 0.0),
        ]
    )
    values[-1] *= -1
    scores = outcomes @ values
    if previous in ACTIONS:
        scores[ACTIONS.index(previous)] += 0.045
    pick = int(scores.argmax())
    return dict(
        choice=ACTIONS[pick],
        scores={a: round(float(s), 3) for a, s in zip(ACTIONS, scores)},
        source="fitted movement outcomes",
    )
