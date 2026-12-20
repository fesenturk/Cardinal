"""Learn activity preference priors from varied, labelled simulated situations."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardinal_desire import ACTIVITIES, FEATURES, PATH, network

# Simulation curriculum. These labels are design assumptions, not human preference measurements.
PROFILES = [
    dict(energy=0.65, arousal=0.28, outdoors=0.72, curiosity=0.4),
    dict(energy=0.95, arousal=0.85, outdoors=0.88, discomfort=0.02),
    dict(water=0.95, rod=0.96, energy=0.68, outdoors=0.94),
    dict(energy=0.08, night=0.96, arousal=0.12),
    dict(water=0.94, rod=0.02, energy=0.86, arousal=0.62),
    dict(energy=0.18, discomfort=0.75, arousal=0.30),
    dict(curiosity=0.95, energy=0.78, outdoors=0.68),
    dict(book=0.97, arousal=0.14, curiosity=0.65),
    dict(outdoors=0.97, arousal=0.10, curiosity=0.74, energy=0.36),
    dict(affiliation=0.89, company=0.95, arousal=0.30, joy=0.67),
    dict(joy=0.96, arousal=0.85, company=0.75, affiliation=0.72),
]


def contexts(n, rng, noise):
    xs = []
    ys = []
    for i, profile in enumerate(PROFILES):
        x = torch.rand((n, len(FEATURES)), generator=rng) * 0.60
        for feature, value in profile.items():
            x[:, FEATURES.index(feature)] = value + noise * torch.randn(
                n, generator=rng
            )
        xs.append(x.clamp(0, 1))
        ys.append(torch.full((n,), i))
    return torch.cat(xs), torch.cat(ys)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(49)
    rng = torch.Generator().manual_seed(784)
    x, y = contexts(240, rng, 0.11)
    xt, yt = contexts(55, rng, 0.16)
    fitted = network()
    opt = torch.optim.AdamW(fitted.parameters(), lr=0.008)
    for _ in range(110):
        pick = torch.randperm(len(x), generator=rng)
        for indices in pick.split(264):
            loss = F.cross_entropy(
                fitted(x[indices]), y[indices], label_smoothing=0.045
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = fitted(xt).argmax(1)
    report = dict(
        rows=len(y),
        holdout=len(yt),
        correct=int((pred == yt).sum()),
        activities=list(ACTIVITIES),
        correct_per_activity={
            n: int(((yt == i) & (pred == i)).sum()) for i, n in enumerate(ACTIVITIES)
        },
        labels="simulated activity preferences with independently perturbed held-out contexts",
    )
    if report["correct"] < 0.80 * len(yt):
        raise ValueError(report)
    temp = PATH.with_suffix(".pending")
    torch.save(fitted.state_dict(), temp)
    temp.replace(PATH)
    PATH.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(report)
