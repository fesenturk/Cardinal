"""Relative activity preferences learned from simulated contexts and a resident's own decisions."""

from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

PATH = (
    Path(__file__).resolve().parent
    / "artifacts/embodied-action-policy/activity-desire.pt"
)
ACTIVITIES = (
    "walking",
    "jogging",
    "fishing",
    "sleeping",
    "swimming",
    "resting",
    "exploring",
    "reading",
    "sky",
    "companionship",
    "dancing",
)
FEATURES = (
    "energy",
    "arousal",
    "curiosity",
    "affiliation",
    "discomfort",
    "night",
    "outdoors",
    "water",
    "rod",
    "book",
    "company",
    "joy",
)
SOCIAL_PATH = PATH.with_name("adult-social-motivation.pt")
SOCIAL_FEATURES = (
    "arousal",
    "warmth",
    "affiliation",
    "fear",
    "nociception",
    "disgust",
    "rapport",
    "voluntary_imagery",
)
SOCIAL_OUTPUTS = ("social_openness", "physical_attraction")


def social_network():
    return nn.Sequential(
        nn.Linear(len(SOCIAL_FEATURES), 16), nn.Tanh(), nn.Linear(16, 2), nn.Sigmoid()
    )


@lru_cache(maxsize=1)
def social_model():
    if not SOCIAL_PATH.is_file():
        return None
    data = torch.load(SOCIAL_PATH, map_location="cpu", weights_only=True)
    if (
        tuple(data["features"]) != SOCIAL_FEATURES
        or tuple(data["outputs"]) != SOCIAL_OUTPUTS
    ):
        raise ValueError("Incompatible social motivation weights")
    net = social_network()
    net.load_state_dict(data["model"])
    return net.eval(), data["scope_weight"], data["scope_bias"]


@lru_cache(maxsize=512)
def interpersonal_subject(line):
    """Choose which personal measurement, if any, the current utterance addresses."""
    fitted = social_model()
    if fitted is None:
        return None
    from embodied_policy import vector

    _, weight, bias = fitted
    scores = weight @ torch.nn.functional.normalize(vector(line), dim=0) + bias
    values, levels = scores.topk(2)
    return (
        (None, "social", "attraction")[int(levels[0])]
        if values[0] - values[1] >= 0.10
        else None
    )


@torch.inference_mode()
def social_motivation(tissue, relationship):
    fitted = social_model()
    reg = tissue.get("regulation", {})
    emotions = tissue.get("emotions", {})
    choices = tissue.get("voluntary_imagery")
    if (
        fitted is None
        or choices is None
        or not all(k in reg for k in ("arousal", "affiliation", "nociception"))
    ):
        return None
    if not all(k in emotions for k in ("warmth", "fear", "disgust")):
        return None
    # Counts come solely from private planner choices. The speaker's bond is
    # independent of this resident-wide history, which does not identify a partner.
    learned_interest = choices["adult_attraction"] / (4.0 + choices["total"])
    inputs = torch.tensor(
        (
            reg["arousal"],
            emotions["warmth"],
            reg["affiliation"],
            emotions["fear"],
            reg["nociception"],
            emotions["disgust"],
            (relationship or {}).get("rapport", 0.0),
            learned_interest,
        ),
        dtype=torch.float32,
    )
    scores = fitted[0](inputs)
    measured = {
        key: round(float(value), 4) for key, value in zip(SOCIAL_OUTPUTS, scores)
    }
    from cardinal_activity import held_focus

    focus = held_focus(tissue.get("open_imagination")) or {}
    if "sexual_desire" in focus.get("drives", {}):
        measured["current_sexual_desire"] = focus["drives"]["sexual_desire"]
    return measured


def network():
    return nn.Sequential(
        nn.Linear(len(FEATURES), 32), nn.SiLU(), nn.Linear(32, len(ACTIVITIES))
    )


@lru_cache(maxsize=1)
def model():
    if not PATH.exists():
        return None
    fitted = network()
    fitted.load_state_dict(torch.load(PATH, map_location="cpu", weights_only=True))
    return fitted.eval()


def signals(frame, regulation, emotions):
    affect = frame.get("interoception", {}).get("affect", {})
    held = frame.get("player_action", {}).get("held")
    terrain = " ".join(
        str(frame.get(k, "")) for k in ("ahead", "underfoot", "place")
    ).casefold()
    return torch.tensor(
        [
            1
            - min(
                1.0,
                float(
                    frame.get("neuro", {})
                    .get("legs", {})
                    .get("effort", frame.get("pose", {}).get("speed", 0.0) * 2)
                ),
            ),
            regulation.get("arousal", 0.2),
            affect.get("curiosity", 0.3),
            affect.get("warmth", 0.3),
            regulation.get("nociception", 0.0),
            float(not frame.get("day", True)),
            float(not frame.get("sheltered", True)),
            float(
                frame.get("wet", False)
                or "water" in terrain
                or "river" in terrain
                or "ocean" in terrain
            ),
            float(held == "fishing_rod"),
            float(held in ("book", "written_book", "writable_book")),
            float(bool(frame.get("avatars") or frame.get("mara"))),
            emotions.get("joy", 0.2),
        ],
        dtype=torch.float32,
    ).clamp_(0, 1)


@torch.inference_mode()
def preferences(frame, regulation, emotions, history, private_memory=(), *, limit=3):
    fitted = model()
    if fitted is None:
        return []
    context = signals(frame, regulation, emotions)
    scores = fitted(context)
    # A personal habit is learned from free choices. It is bounded so changing needs can outweigh it.
    scores += torch.tensor(
        [min(0.65, 0.15 * history.get(name, 0.0)) for name in ACTIVITIES]
    )
    probs = (scores / 1.5).softmax(0)
    names = list(ACTIVITIES)
    if private_memory:
        # Contextual kernel regression on actual private selections. A suggestion supplies no example.
        names = list(
            dict.fromkeys([*ACTIVITIES, *(m["subject"] for m in private_memory)])
        )
        prior = torch.zeros(len(names))
        prior[: len(ACTIVITIES)] = probs
        contexts = torch.tensor([m["context"] for m in private_memory])
        similarities = (-12 * (contexts - context).square().mean(1)).exp()
        ages = torch.arange(len(private_memory) - 1, -1, -1)
        support = similarities * 0.97**ages
        counts = torch.zeros_like(prior)
        counts.scatter_add_(
            0,
            torch.tensor([names.index(m["subject"]) for m in private_memory]),
            support,
        )
        probs = (3 * prior + counts) / (3 + counts.sum())
    order = probs.argsort(descending=True)
    if limit is not None:
        order = order[:limit]
    return [
        {
            "activity": names[i],
            "share": round(float(probs[i]), 6 if limit is None else 3),
        }
        for i in order
    ]
