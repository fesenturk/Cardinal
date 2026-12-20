"""Fit matched controls on disjoint physical rooms and bootstrap paired differences by room."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_denoising import (
    CHANNELS,
    FOLDER,
    ROOM_CHECKPOINT,
    SIDE,
    layout,
    population_matrix,
)
from cardinal_next_view import RoomNeurons, camera_baseline
from cardinal_visual_imagination import VisualPopulation
from cardinal_whole_brain import whole_graph
from local_server import LAB


def examples():
    path = LAB / "visual-prediction-trial/views.bin"
    shape = (16, 24, 3)
    rows = np.fromfile(
        path,
        dtype=[
            ("room", "u1"),
            ("turn", ">f4"),
            ("eye", "u1", shape),
            ("next", "u1", shape),
        ],
    )
    rooms = np.random.default_rng(20261119).permutation(64)
    # Disjoint rooms plus both exposure hashes: remove even accidental repeated frames across splits.
    parts = []
    seen = set()
    dropped = 0
    for group in (rooms[:40], rooms[40:48], rooms[48:]):
        ids = []
        local = set()
        for i in np.flatnonzero(np.isin(rows["room"], group)):
            hashes = [
                hashlib.sha256(rows[k][i].tobytes()).digest() for k in ("eye", "next")
            ]
            if any(h in seen for h in hashes) or hashes[0] == hashes[1]:
                dropped += 1
                continue
            ids.append(i)
            local.update(hashes)
        parts.append(torch.tensor(ids))
        seen.update(local)

    def image(k):
        return torch.from_numpy(rows[k].copy()).permute(0, 3, 1, 2).float() / 255

    return (
        image("eye"),
        image("next"),
        torch.tensor(rows["turn"].astype("f4")),
        rows["room"].copy(),
        parts,
        dropped,
    )


def permute(seed, local):
    rng = torch.Generator().manual_seed(seed)
    ids = torch.arange(CHANNELS * SIDE * SIDE).reshape(CHANNELS, SIDE, SIDE)
    if local:
        return ids.gather(0, torch.rand(ids.shape, generator=rng).argsort(0)).flatten()
    # Cell slots are arranged across the lateral dimension. Keep each hemisphere's partners.
    result = torch.empty_like(ids)
    for source, dest in zip(ids.chunk(2, 2), result.chunk(2, 2)):
        flat = source.flatten()
        dest.copy_(flat[torch.randperm(len(flat), generator=rng)].reshape_as(source))
    return result.flatten()


def run(updates):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    graph = whole_graph()
    wiring = layout(graph, VisualPopulation(graph))
    schema = population_matrix(wiring)
    topologies = {
        "intact": schema,
        **{
            f"shuffle_{k}": population_matrix(wiring, permute(51241 + 991 * k, k >= 4))
            for k in range(1, 6)
        },
        "no_atlas": torch.zeros_like(schema),
    }
    x, y, turn, room, parts, dropped = examples()
    tr, va, te = parts
    x, y, turn = x.to(device), y.to(device), turn.to(device)
    testroom = room[te.numpy()]
    groups = np.unique(testroom)

    def scores(pred):
        error = (pred - y[te]).abs().mean((1, 2, 3)).detach().cpu().numpy()
        return np.array([error[testroom == r].mean() for r in groups])

    results = {}
    records = {}
    start = time.monotonic()
    for seed in (7231, 8243):
        for name, matrix in topologies.items():
            torch.manual_seed(seed)
            model = RoomNeurons(matrix).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.001)
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, updates, eta_min=0.0002
            )
            gen = torch.Generator().manual_seed(seed + 19)
            best = 10.0
            weights = None
            for i in range(1, updates + 1):
                ids = tr[torch.randint(len(tr), (64,), generator=gen)]
                eye = x[ids]
                future = y[ids]
                angle = turn[ids]
                if i % 6 == 0:
                    future = eye
                    angle = torch.zeros_like(angle)
                with torch.autocast(
                    device, dtype=torch.bfloat16, enabled=device == "cuda"
                ):
                    pred = model(eye, angle)
                    loss = F.smooth_l1_loss(pred, future, beta=0.07)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                decay.step()
                if i % 100 == 0 or i == updates:
                    with torch.inference_mode():
                        err = float(
                            torch.cat(
                                [
                                    (model(x[v], turn[v]) - y[v]).abs().mean((1, 2, 3))
                                    for v in va.split(96)
                                ]
                            ).mean()
                        )
                    if err < best:
                        best = err
                        weights = {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                        }
            model.load_state_dict(weights)
            with torch.inference_mode():
                per = scores(torch.cat([model(x[t], turn[t]) for t in te.split(96)]))
            results.setdefault(name, []).append(per)
            records[f"{name}/{seed}"] = dict(validation_mae=best, room_mae=per.tolist())
            if (
                name == "intact" and seed == 7231
            ):  # Preassigned live run, independent of test results.
                tmp = ROOM_CHECKPOINT.with_suffix(".partial")
                torch.save(
                    dict(model=weights, atlas=wiring["atlas_version"], seed=seed), tmp
                )
                tmp.replace(ROOM_CHECKPOINT)
            print(name, seed, "validation", round(best, 5), flush=True)
    avg = {name: np.mean(vals, axis=0) for name, vals in results.items()}
    avg["persistence"] = scores(x[te])
    avg["camera_rotation"] = scores(camera_baseline(x[te], turn[te])[0])
    rng = np.random.default_rng(28123)
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    comparisons = {}
    for name, value in avg.items():
        if name == "intact":
            continue
        diff = value - avg["intact"]
        lo, hi = np.percentile(diff[draws].mean(1), [2.5, 97.5])
        comparisons[name] = dict(
            mean_gain=float(diff.mean()),
            paired_room_ci95=[float(lo), float(hi)],
            intact_wins_rooms=int((diff > 0).sum()),
        )
    shuffles = np.stack([avg[f"shuffle_{i}"] for i in range(1, 6)])
    # Simultaneous conservative criterion across all five, paired bootstrap minimum.
    minimum = (shuffles - avg["intact"])[:, draws].mean(2).min(0)
    stable = all(
        np.all(np.mean(results["intact"], 1) < np.mean(results[f"shuffle_{i}"], 1))
        for i in range(1, 6)
    )
    lower = float(np.percentile(minimum, 2.5))
    report = dict(
        task="Next actual Paper RGB after an issued head turn",
        split_seed=20261119,
        room_counts=[40, 8, 16],
        sample_counts=[len(t) for t in parts],
        discarded=dropped,
        updates_per_run=updates,
        training_seeds=[7231, 8243],
        shuffle_seeds=[51241 + 991 * k for k in range(1, 6)],
        room_ids=groups.tolist(),
        predeclared_success="both training seeds beat every permutation and simultaneous paired-room lower bound > 0",
        consistently_beats_shuffles=bool(stable and lower > 0),
        simultaneous_lower_gain=lower,
        mean_mae={k: float(v.mean()) for k, v in avg.items()},
        comparisons=comparisons,
        runs=records,
        optics="ResidentRetina.render in isolated Paper 26.3",
        seconds=round(time.monotonic() - start, 1),
    )
    (FOLDER / "unfamiliar-rooms.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "sample_counts",
                    "mean_mae",
                    "consistently_beats_shuffles",
                    "simultaneous_lower_gain",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=600)
    run(parser.parse_args().updates)
