"""Run matched physical-policy controls and save the measured motor calibration."""

import json
from pathlib import Path
import tempfile
import torch
from cardinal_world import Resident, MOTOR_PRIOR


def main():
    torch.set_num_threads(1)
    prior = torch.load(MOTOR_PRIOR, map_location="cpu", weights_only=True)
    motors = []
    # Fixed exploratory intents provide a reproducible non-language control in both conditions.
    for seed in (3, 19, 29, 61, 97):
        comparison = {}
        for enabled in (False, True):
            resident = Resident(seed)
            loads = []
            counts = {}
            for i in range(36):
                intent = (
                    "wait",
                    "rest",
                    "east",
                    "west",
                    "wait",
                    "north",
                    "south",
                    "wait",
                )[(seed + i) % 8]
                row = resident.act(lambda _messages, _budget: intent, motor=enabled)
                loads.append(resident.world.burden())
                action = row["executed"]
                counts[action] = counts.get(action, 0) + 1
            comparison["learned_motor" if enabled else "intent_only"] = dict(
                mean_bodily_burden=sum(loads) / len(loads), actions=counts
            )
        motors.append(dict(seed=seed, **comparison))
    resident = Resident(19)
    resident.act(lambda _messages, _budget: "drink")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "resident.pt"
        resident.save(path)
        restored = Resident.load(path)
        assert resident.memory == restored.memory
        assert all(
            torch.equal(v, restored.brain.state_dict()[k])
            for k, v in resident.brain.state_dict().items()
        )
        left = resident.act(lambda _messages, _budget: "rest")
        right = restored.act(lambda _messages, _budget: "rest")
        assert left == right
    report = dict(
        training_transitions=sum(prior["training"].values()),
        validation_transitions=sum(v["count"] for v in prior["validation"].values()),
        motor_validation=prior["validation"],
        seeds=motors,
        steps_per_condition=36,
        conditions="Identical scripted movement intents for both policies. These rollouts used no language model.",
        snapshot_equivalent=True,
    )
    result = MOTOR_PRIOR.with_name("motor-audit.json")
    result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(result, report["training_transitions"], report["validation_transitions"])


if __name__ == "__main__":
    main()
