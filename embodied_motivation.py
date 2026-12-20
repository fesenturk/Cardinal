"""Compare feasible game acts and a resident's affect in one human-rated semantic space."""

import csv
from functools import lru_cache
from pathlib import Path

import torch


def motor_key(target, held):
    verb = "attack" if target["kind"] == "entity" else "mine"
    return (verb, target["kind"], target["name"], held or "air")


class MotorExperience:
    """Estimate whether an observed action works, separately for each resident."""

    def __init__(self):
        self.counts = {}

    def restore(self, saved):
        self.counts = {key: value.clone() for key, value in saved.items()}

    def probability(self, key):
        counts = self.counts.get(key)
        return (
            float((1 + counts[0]) / (2 + counts.sum())) if counts is not None else 0.5
        )

    def observe(self, key, outcome):
        # A vanished target supplies no evidence about the action on that material or entity.
        if not key or outcome not in ("done", "no_change", "blocked"):
            return None
        key = tuple(key)
        counts = self.counts.pop(key, torch.zeros(2))
        counts.mul_(0.95)
        counts[0 if outcome == "done" else 1] += 1.0
        self.counts[key] = counts
        if len(self.counts) > 256:
            self.counts.pop(next(iter(self.counts)))
        return dict(
            verb=key[0],
            kind=key[1],
            name=key[2],
            held=key[3],
            success_probability=self.probability(key),
        )


@lru_cache(maxsize=1)
def word_norms():
    path = (
        Path(__file__).resolve().parent
        / "artifacts/embodied-action-policy/warriner.csv"
    )
    with path.open(encoding="utf-8-sig", newline="") as source:
        return {
            row["Word"]: tuple(float(row[k + ".Mean.Sum"]) for k in "VAD")
            for row in csv.DictReader(source)
        }


@torch.inference_mode()
def choose_behavior(
    neuro, proposal, targets, preferred=None, experience=None, held=None, engagement=0.0
):
    """Competing actions use the same distance, opportunity cost and intention prior."""
    norms = word_norms()
    emotions = {
        **neuro.get("emotions", {}),
        "pain": neuro.get("regulation", {}).get("nociception", 0.0),
    }
    emotions = {k: float(v) for k, v in emotions.items() if k in norms}
    baseline = {"notice": "observe"}.get(proposal, proposal)
    if baseline not in norms:
        baseline = "observe"
    actions = [
        (baseline, None),
        *(("attack" if t["kind"] == "entity" else "strike", t) for t in targets),
    ]
    weights = torch.tensor(list(emotions.values())).clamp(0, 1)
    peak = float(weights.max()) if weights.numel() else 0.0
    weights = torch.cat((weights.pow(4), torch.tensor([(1 - peak) ** 2])))
    positions = torch.tensor([norms[k] for k in emotions] + [norms[baseline]])
    desired = (positions * weights[:, None]).sum(0) / weights.sum().clamp_min(1.0e-9)
    # The three measurements have the same published 1–9 scale.
    coordinates = torch.tensor([norms[k] for k, _ in actions])
    scores = -(coordinates - desired).square().mean(1)
    scores[0] += 0.35
    # Fear and pain can call for withdrawal, even if a standing body originally proposed listening.
    # Retain that alternative when comparing a contact action against the current motor proposal.
    defensive = torch.tensor(norms["retreat"])
    defensive_value = -(defensive - desired).square().mean()
    avoidance = max(emotions.get("fear", 0.0), emotions.get("pain", 0.0))
    anger = emotions.get("anger", 0.0)
    scores[0] = torch.maximum(scores[0], defensive_value + 2.0 * (avoidance - anger))
    scores[1:] -= 3.0 * max(0.0, avoidance - anger)
    # Shared attention is a competing activity. Threat and nociception diminish
    # its opportunity cost for an unrelated physical act.
    urgency = max(
        emotions.get("anger", 0.0), emotions.get("pain", 0.0), emotions.get("fear", 0.0)
    )
    attention_cost = (
        2.0 * min(1.0, max(0.0, engagement)) * (1.0 - min(1.0, urgency)) ** 2
    )
    scores[1:] -= attention_cost
    probabilities = [0.5] + [
        experience.probability(motor_key(target, held)) if experience else 0.5
        for _, target in actions[1:]
    ]
    scores += (2 * torch.tensor(probabilities)).log()
    for index, (_, target) in enumerate(actions[1:], 1):
        if target["handle"] == preferred:
            scores[index] += 0.50
    i = int(scores.argmax())
    return actions[i][1], dict(
        affect_coordinates=desired.tolist(),
        attention_cost=round(attention_cost, 5),
        options=[
            {
                "act": word,
                "handle": target["handle"] if target else None,
                "score": round(float(score), 5),
                "success_prior": round(prob, 5),
            }
            for (word, target), score, prob in zip(actions, scores, probabilities)
        ],
        chosen=i,
    )
