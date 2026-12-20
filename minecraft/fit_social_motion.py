"""Fit movement consequences against seeded short simulated walks, then evaluate on independent samples."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from cardinal_social_motion import ACTIONS, WEIGHTS, choose, features, weights


def rollout(count, seed):
    rng = torch.Generator().manual_seed(seed)
    distance = torch.rand(count, generator=rng) * 0.88 + 0.06
    novelty = torch.rand(count, generator=rng)
    action = torch.randint(4, (count,), generator=rng)
    speed = 0.17 + 0.07 * torch.rand(count, generator=rng)
    shift = torch.tensor([-1.0, 0.0, 1.0, 0.2])[action] * speed
    after = (distance + shift + 0.014 * torch.randn(count, generator=rng)).clamp(
        0.0, 1.0
    )
    effort = torch.tensor([0.46, 0.02, 0.5, 0.68])[action]
    contact = (1 - after).square() * torch.where(action == 1, 1.02, 1.0)
    new_view = (shift.abs() + torch.where(action == 3, 0.65, 0.04)) * (
        0.55 + 0.45 * novelty
    )
    outcomes = torch.stack((contact, after, new_view.clamp_max(1), effort), 1)
    return features(distance, novelty), action, outcomes


def run():
    torch.set_num_threads(1)
    train, actions, outcomes = rollout(16384, 4521)
    model = torch.stack(
        [
            torch.linalg.lstsq(train[actions == a], outcomes[actions == a]).solution
            for a in range(4)
        ]
    )
    valid, picks, truth = rollout(4096, 8125)
    predicted = torch.bmm(valid.unsqueeze(1), model[picks]).squeeze(1)
    error = (predicted - truth).abs().mean(0)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    tmp = WEIGHTS.with_suffix(".partial")
    torch.save(dict(version=1, coefficients=model), tmp)
    tmp.replace(WEIGHTS)
    weights.cache_clear()
    cases = {
        "sociable": dict(affiliation=0.9, curiosity=0.13, fear=0.06),
        "guarded": dict(affiliation=0.02, curiosity=0.13, fear=0.98),
        "inquisitive": dict(affiliation=0.08, curiosity=0.95, fear=0.06),
    }
    result = dict(
        training="synthetic movement rollouts",
        train=16384,
        held_out=4096,
        mean_absolute_errors=error.tolist(),
        matched_room={key: choose(state, 4.0, 0.0) for key, state in cases.items()},
    )
    if len({row["choice"] for row in result["matched_room"].values()}) != 3:
        raise AssertionError(result)
    WEIGHTS.with_suffix(".json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    run()
