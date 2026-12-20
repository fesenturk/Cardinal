"""Compare frozen head-turn forecasts on the original disjoint Paper room splits."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_prediction_rooms import examples
from cardinal_denoising import ROOM_CHECKPOINT
from cardinal_next_view import RoomNeurons, camera_baseline


ANGLES = torch.tensor([-30.0, -15.0, 15.0, 30.0])


def score_split(model, current, future, issued, rooms, indices):
    measurements = []
    for batch in indices.split(32):
        eyes = current[batch].repeat_interleave(len(ANGLES), dim=0)
        angles = ANGLES.repeat(len(batch))
        mapped, outside = camera_baseline(eyes, angles)
        neural = model(eyes, angles)
        combined = torch.where(outside[:, None], neural, mapped)
        predictions = {"geometry": mapped, "circuit": neural, "combined": combined}

        # Reveal the next scan only after making all four candidate predictions.
        observed = future[batch].repeat_interleave(len(ANGLES), dim=0)
        errors = {
            name: (forecast - observed)
            .abs()
            .reshape(len(batch), len(ANGLES), 3, 16, 24)
            for name, forecast in predictions.items()
        }
        outside = outside.reshape(len(batch), len(ANGLES), 16, 24)
        for j, index in enumerate(batch):
            angle = (ANGLES == issued[index]).nonzero().item()
            new_region = outside[j, angle]
            row = {
                "room": int(rooms[index]),
                "new_pixel_share": new_region.float().mean().item(),
            }
            for name, error in errors.items():
                chosen = error[j].mean((1, 2, 3)).argmin().item()
                actual_turn = error[j, angle]
                row[name + "_angle_correct"] = int(chosen == angle)
                row[name + "_full_mae"] = actual_turn.mean().item()
                row[name + "_outside_mae"] = actual_turn[:, new_region].mean().item()
            measurements.append(row)

    keys = [key for key in measurements[0] if key != "room"]
    per_room = {}
    for room in sorted({row["room"] for row in measurements}):
        scans = [row for row in measurements if row["room"] == room]
        per_room[str(room)] = {
            key: float(np.mean([row[key] for row in scans])) for key in keys
        }
    means = {
        key: float(np.mean([room[key] for room in per_room.values()])) for key in keys
    }
    gains = np.array(
        [
            row["geometry_full_mae"] - row["combined_full_mae"]
            for row in per_room.values()
        ]
    )
    bootstrap = (
        np.random.default_rng(41277).choice(gains, size=(10000, len(gains))).mean(1)
    )
    means["combined_beats_geometry_rooms"] = int((gains > 0).sum())
    means["geometry_minus_combined_room_bootstrap_ci95"] = np.quantile(
        bootstrap, [0.025, 0.975]
    ).tolist()
    counts = {
        name: sum(row[name + "_angle_correct"] for row in measurements)
        for name in ("geometry", "circuit", "combined")
    }
    return {
        "n": len(measurements),
        "rooms": len(per_room),
        "correct_turns": counts,
        "mean_by_room": means,
        "per_room": per_room,
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    saved = torch.load(ROOM_CHECKPOINT, map_location="cpu", weights_only=True)
    model = RoomNeurons(saved["model"]["contacts"]).eval()
    model.load_state_dict(saved["model"])
    current, future, issued, rooms, splits, _ = examples()
    report = {
        "question": "Which parts of a turn forecast can benefit from the trained visual circuit?",
        "method": "Predict four head turns per current scan. Reuse camera geometry inside its field of view and the frozen circuit outside. Compare all predictions to the revealed next scan to identify the actual turn. Score pixel error for the issued turn.",
        "fixture": "visual-prediction-trial/views.bin",
        "checkpoint": ROOM_CHECKPOINT.name,
        "training_seed": int(saved["seed"]),
        "image_size": [24, 16],
        "angles_deg": ANGLES.tolist(),
        "checkpoint_sha256": hashlib.sha256(ROOM_CHECKPOINT.read_bytes()).hexdigest(),
        "splits": {},
    }
    for name, indices in zip(
        ("validation", "original_held_out"), splits[1:], strict=True
    ):
        result = score_split(model, current, future, issued, rooms, indices)
        report["splits"][name] = result
        print(name, result["n"], result["correct_turns"])
    path = ROOM_CHECKPOINT.parent / "turn-forecast-probe.json"
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    main()
