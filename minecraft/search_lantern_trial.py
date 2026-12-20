"""Four-action search on optically recorded Paper rooms. Commit each search order before revealing the goal."""

import json
from pathlib import Path
import sys
import numpy as np
import torch
from collect_prediction_rooms import collect
from test_prediction_rooms import LAB, permute
from cardinal_next_view import ProspectiveEye, RoomNeurons
from cardinal_denoising import ROOM_CHECKPOINT, layout, population_matrix
from cardinal_visual_imagination import VisualPopulation
from cardinal_whole_brain import whole_graph


def run():
    torch.set_num_threads(2)
    path = collect(search=True)
    shape = (16, 24, 3)
    data = np.fromfile(
        path,
        dtype=[
            ("room", "u1"),
            ("goal", "u1"),
            ("remembered", "u1", shape),
            ("current", "u1", shape),
            ("reveals", "u1", (4, *shape)),
        ],
    )
    eye = torch.from_numpy(data["current"].copy()).permute(0, 3, 1, 2).float() / 255
    cue = (
        torch.from_numpy(data["remembered"].copy())
        .permute(0, 3, 1, 2)[:, :, 6:10, 9:15]
        .float()
        / 255
    )
    graph = whole_graph()
    wiring = layout(graph, VisualPopulation(graph))
    saved = torch.load(ROOM_CHECKPOINT, weights_only=True, map_location="cpu")["model"]
    model = RoomNeurons(saved["contacts"]).eval()
    model.load_state_dict(saved)
    matrices = {
        "intact": saved["contacts"],
        **{
            f"shuffle_{i}": population_matrix(wiring, permute(51241 + 991 * i, i >= 4))
            for i in range(1, 6)
        },
    }
    orders = {"memory_only": np.tile(np.arange(4), (len(eye), 1))}
    for name, matrix in {"geometry": None, **matrices}.items():
        if matrix is not None:
            model.contacts.copy_(matrix)
        scores = torch.cat(
            [
                ProspectiveEye.search_scores(
                    eye[i : i + 24],
                    cue[i : i + 24],
                    model if matrix is not None else None,
                )
                for i in range(0, len(eye), 24)
            ]
        )
        orders[name] = scores.argsort(dim=1, stable=True).numpy()
    goals = data["goal"]
    rooms = data["room"]
    looks = {
        name: (order == goals[:, None]).argmax(1) + 1 for name, order in orders.items()
    }
    mean_rooms = {
        n: np.array([s[rooms == r].mean() for r in np.unique(rooms)])
        for n, s in looks.items()
    }
    gains = np.stack(
        [mean_rooms[f"shuffle_{k}"] - mean_rooms["intact"] for k in range(1, 6)]
    )
    draws = np.random.default_rng(78155).integers(0, 64, (5000, 64))
    interval = np.quantile(gains[:, draws].mean(2).min(0), [0.025, 0.975]).tolist()
    report = dict(
        rooms=64,
        relocations=len(eye),
        candidate_turns=[-30, -15, 15, 30],
        design="Four candidate fixations, revealed in the committed order. Appearance cue comes from the old position before relocation. Five acute rewires share frozen trained weights. Primary unit is room.",
        mean_looks={n: float(s.mean()) for n, s in looks.items()},
        first_look_success={n: int((s == 1).sum()) for n, s in looks.items()},
        worst_paired_gain_interval=interval,
        intact_consistently_better=interval[0] > 0,
        paired_looks={n: s.tolist() for n, s in mean_rooms.items()},
    )
    result = LAB / "lantern-search-evaluation.json"
    result.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(
        json.dumps({k: v for k, v in report.items() if k != "paired_looks"}), flush=True
    )


if __name__ == "__main__":
    run()
