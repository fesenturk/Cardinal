"""Fit on independent server recordings and score whole held-out walks before online learning."""

import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from cardinal_imagination import PRIOR, MotorImagination, features


def transitions(frames):
    previous_speed = 0.0
    for current, following in zip(frames, frames[1:]):
        step = (following["tick"] - current["tick"]) / 20.0
        if not 0.05 <= step <= 2.0:
            continue
        position = current.get("position", current.get("at"))
        future = following.get("position", following.get("at"))
        speed = math.dist(position, future) / step
        if speed > 6.0:
            continue
        motor = current.get("motor", "observe")
        action = motor.get("action", "observe") if isinstance(motor, dict) else motor
        if action == "heard movement request":
            action = "approach"
        nav = current.get("navigation", current.get("nav", {}))
        blocked = nav.get("state") == "blocked"
        yield features(action, previous_speed, blocked), speed, step, previous_speed
        previous_speed = speed


def main():
    torch.set_num_threads(1)
    lab = ROOT / "artifacts/cardinal-minecraft/player-trial"

    def read(file, key=None):
        data = json.loads((lab / file).read_text())
        return data[key] if key else data

    recoil = json.loads(
        (
            ROOT / "artifacts/cardinal-world/connectomes/neural-impulse-player.json"
        ).read_text()
    )["trials"]
    train = {
        "hill": read("hill-walk.json", "trace"),
        "gap": read("cliff-walk.json", "trace"),
        "sham": recoil["sham"]["frames"],
        "sensory": recoil["sensory"]["frames"],
    }
    held = {
        "unseen walk": read("learned-walk.json", "trace"),
        "estate": read("estate-walk-trace.json"),
    }
    pairs = [(x, y) for rows in train.values() for x, y, _, _ in transitions(rows)]
    x = torch.stack([x for x, _ in pairs])
    y = torch.tensor([y for _, y in pairs])
    prior = dict(gram=x.T @ x + torch.eye(6), rhs=x.T @ y)
    model = MotorImagination(prior)
    results = {}
    for name, rows in held.items():
        errors = []
        stationary = []
        velocity = []
        for x, y, dt, last in transitions(rows):
            rate = float((x @ model.weight).clamp(0, 6))
            errors.append(abs(y - rate) * dt)
            stationary.append(y * dt)
            velocity.append(abs(y - last) * dt)
        results[name] = dict(
            n=len(errors),
            mae_blocks=sum(errors) / len(errors),
            stationary_mae=sum(stationary) / len(errors),
            constant_speed_mae=sum(velocity) / len(errors),
        )
    start = time.perf_counter()
    for _ in range(250):
        model.forecast(("approach", "rest", "explore"), 1.2, False)
    report = dict(
        train_episodes=list(train),
        train_transitions=len(pairs),
        held_out=results,
        three_branch_mean_ms=(time.perf_counter() - start) * 4,
        dimensions=6,
    )
    print(json.dumps(report, indent=2))
    if any(v["mae_blocks"] >= v["stationary_mae"] for v in results.values()):
        raise AssertionError("Prior failed against the stationary baseline")
    tmp = PRIOR.with_suffix(".tmp")
    torch.save(prior, tmp)
    tmp.replace(PRIOR)
    PRIOR.with_name("motion-imagination-evaluation.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    main()
