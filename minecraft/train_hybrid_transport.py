"""Fit an action-conditioned optical forecast and compare frozen fits in a new Paper world."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_next_view import (
    TransportRoomNeurons,
    camera_baseline,
    MOTION_CHECKPOINT,
    FOREGROUND_CHECKPOINT,
)
from test_motion_prediction import anatomy_matrix, matched_controls, read_examples

FOLDER = MOTION_CHECKPOINT.parent / "transport-forecast"
SEEDS = (2407, 6091)
UPDATES = 160


def controls():
    matrix = anatomy_matrix()
    graphs = matched_controls(matrix)
    # This baseline has pixel coordinates and a local neighborhood, without anatomical measurements.
    i = torch.arange(64)
    d = (i[:, None] // 8 - i[None, :] // 8).abs() + (
        i[:, None] % 8 - i[None, :] % 8
    ).abs()
    grid = (d <= 1).float()
    grid /= grid.sum(1, keepdim=True)
    graphs["local_grid"] = torch.block_diag(0.85 * grid, 0.85 * grid)
    graphs["local_grid"][:64, 64:] = graphs["local_grid"][64:, :64] = 0.15 * torch.eye(
        64
    )
    return graphs


def scores(pred, future, changed, room):
    err = (pred - future).abs().mean(1, keepdim=True)
    return torch.stack(
        [
            torch.stack(
                (
                    (err[room == r] * changed[room == r]).sum()
                    / changed[room == r].sum().clamp_min(1),
                    err[room == r].mean(),
                )
            )
            for r in room.unique()
        ]
    )


def fit():
    torch.set_num_threads(2)
    FOLDER.mkdir(parents=True, exist_ok=True)
    prev, eye, static, future, turn, push, room, (train, val, _) = read_examples()
    changed = (static - future).abs().amax(1, keepdim=True) > 0.025
    summary = {}
    start = time.monotonic()
    for name, graph in controls().items():
        records = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = TransportRoomNeurons(graph)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.003, weight_decay=0.001
            )
            generator = torch.Generator().manual_seed(seed + 1)
            best = float("inf")
            for update in range(1, UPDATES + 1):
                ids = train[torch.randint(len(train), (24,), generator=generator)]
                pred = model(prev[ids], eye[ids], turn[ids], push[ids])
                err = F.smooth_l1_loss(
                    pred, future[ids], beta=0.04, reduction="none"
                ).mean(1, keepdim=True)
                moving = changed[ids]
                loss = (err * moving).sum() / moving.sum().clamp_min(1) + 3 * err.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if update % 40 == 0:
                    with torch.inference_mode():
                        out = model(prev[val], eye[val], turn[val], push[val])
                        means = scores(out, future[val], changed[val], room[val]).mean(
                            0
                        )
                        criterion = float(means[0] + 3 * means[1])
                    if criterion < best:
                        best = criterion
                        record = dict(
                            update=update,
                            changed=float(means[0]),
                            whole=float(means[1]),
                        )
                        target = FOLDER / f"{name}-{seed}.pt"
                        tmp = target.with_suffix(".partial")
                        torch.save(model.state_dict(), tmp)
                        tmp.replace(target)
            records.append(record)
        summary[name] = records
        print(name, records, flush=True)
    baseline = camera_baseline(eye[val], turn[val])[0]
    summary["camera"] = (
        scores(baseline, future[val], changed[val], room[val]).mean(0).tolist()
    )
    summary["fit_seconds"] = round(time.monotonic() - start, 2)
    (FOLDER / "validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )


@torch.inference_mode()
def evaluate(family):
    torch.set_num_threads(2)
    prev, eye, static, future, turn, push, room, (_, _, ids) = read_examples(
        family=family
    )
    mask = (static[ids] - future[ids]).abs().amax(1, keepdim=True) > 0.025
    results = {}
    hashes = {}
    for name in controls():
        rows = []
        for seed in SEEDS:
            path = FOLDER / f"{name}-{seed}.pt"
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            state = torch.load(path, weights_only=True, map_location="cpu")
            model = TransportRoomNeurons(state["contacts"]).eval()
            model.load_state_dict(state)
            out = torch.cat(
                [model(prev[t], eye[t], turn[t], push[t]) for t in ids.split(64)]
            )
            rows.append(scores(out, future[ids], mask, room[ids]))
        results[name] = torch.stack(rows)
    baseline = camera_baseline(eye[ids], turn[ids])[0]
    geom = scores(baseline, future[ids], mask, room[ids]).mean(0)
    diff = torch.stack(
        [
            v[:, :, 0] - results["intact"][:, :, 0]
            for n, v in results.items()
            if n.startswith("shuffle")
        ]
    )
    draws = torch.randint(
        diff.shape[-1],
        (4000, diff.shape[-1]),
        generator=torch.Generator().manual_seed(10442),
    )
    lower = float(diff.mean(1)[:, draws].mean(2).amin(0).quantile(0.025))
    wins = bool((diff.mean(2) > 0).all() and lower > 0)
    validation = json.loads((FOLDER / "validation.json").read_text())
    val = validation["intact"][0]
    # A positive wiring result alone cannot justify making the player's vision worse.
    release = bool(
        wins
        and (results["intact"][0].mean(0) < geom).all()
        and val["changed"] < validation["camera"][0]
        and val["whole"] < validation["camera"][1]
    )
    result = dict(
        family=family,
        rooms=len(room[ids].unique()),
        transitions=len(ids),
        seeds=SEEDS,
        updates=UPDATES,
        primary="moving-pixel MAE, both seeds beat all five shuffles, simultaneous paired room lower bound > 0",
        camera=geom.tolist(),
        means_changed_whole={k: v.mean((0, 1)).tolist() for k, v in results.items()},
        within_each_seed=diff.mean(2).tolist(),
        simultaneous_lower_gain=lower,
        consistent_anatomical_advantage=wins,
        exact_checkpoints=hashes,
        published=release,
    )
    foreground_gain = bool(
        wins
        and (results["intact"][0, :, 0].mean() < geom[0])
        and val["changed"] < validation["camera"][0]
    )
    result["foreground_published"] = foreground_gain
    if foreground_gain:
        state = torch.load(
            FOLDER / f"intact-{SEEDS[0]}.pt", weights_only=True, map_location="cpu"
        )
        tmp = FOREGROUND_CHECKPOINT.with_suffix(".partial")
        torch.save(
            dict(
                version=2,
                model=state,
                seed=SEEDS[0],
                scope="changed_pixels",
                validation_pass=True,
                family=family,
            ),
            tmp,
        )
        tmp.replace(FOREGROUND_CHECKPOINT)
    if release:
        state = torch.load(
            FOLDER / f"intact-{SEEDS[0]}.pt", weights_only=True, map_location="cpu"
        )
        tmp = MOTION_CHECKPOINT.with_suffix(".partial")
        torch.save(
            dict(
                version=2,
                model=state,
                seed=SEEDS[0],
                validation_pass=True,
                family=family,
            ),
            tmp,
        )
        tmp.replace(MOTION_CHECKPOINT)
    (FOLDER / f"family-{family}.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("exact_checkpoints", "within_each_seed")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--evaluate", type=int)
    args = parser.parse_args()
    if args.fit:
        fit()
    if args.evaluate:
        evaluate(args.evaluate)
