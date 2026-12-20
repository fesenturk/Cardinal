"""Matched, room-held-out evaluation of moving objects with known actions in private Paper."""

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
from cardinal_denoising import FOLDER
from cardinal_human_circuit import SOURCE, anatomy
from cardinal_next_view import MOTION_CHECKPOINT, TemporalRoomNeurons, camera_baseline


def anatomy_matrix():
    # Use signed synapses from the resident's existing optic-cell register and human tissue.
    from cardinal_denoising import layout, population_matrix
    from cardinal_visual_imagination import VisualPopulation
    from cardinal_whole_brain import whole_graph

    graph = whole_graph()
    wiring = layout(graph, VisualPopulation(graph))
    fly = population_matrix(wiring).reshape(8, 64, 8, 64).sum((0, 2))
    human = anatomy()["matrix"].to_sparse_coo().coalesce()
    with np.load(SOURCE / "metadata.npz", allow_pickle=False) as m:
        xyz = m["positions"]
    columns = np.argsort(xyz[:, 0], kind="stable")
    group = np.empty(len(xyz), dtype=np.int64)
    for col, segment in enumerate(np.array_split(columns, 8)):
        ordered = segment[np.argsort(xyz[segment, 2], kind="stable")]
        group[ordered] = col + 8 * (np.arange(len(ordered)) * 8 // len(ordered))
    dst, src = torch.from_numpy(group)[human.indices()]
    tissue = torch.bincount(
        dst * 64 + src, weights=human.values(), minlength=4096
    ).reshape(64, 64)
    matrix = torch.zeros(128, 128)
    for start, within in ((0, fly), (64, tissue)):
        matrix[start : start + 64, start : start + 64] = (
            0.85 * within / within.abs().sum(1, keepdim=True).clamp_min(1e-8)
        )
    matrix[:64, 64:] = matrix[64:, :64] = 0.15 * torch.eye(64)
    return matrix


def matched_controls(matrix):
    variants = {"intact": matrix}
    for seed in range(5):
        gen = torch.Generator().manual_seed(12501 + seed)
        trial = matrix.clone()
        for start in (0, 64):
            p = (
                torch.randperm(64, generator=gen)
                if seed < 3
                else (
                    8 * torch.arange(8)[:, None]
                    + torch.rand(8, 8, generator=gen).argsort(1)
                ).flatten()
            )
            block = matrix[start : start + 64, start : start + 64]
            trial[start : start + 64, start : start + 64] = block[p][:, p]
        variants[f"shuffle_{seed + 1}"] = trial
    variants["no_tissue"] = torch.zeros_like(matrix)
    return variants


def read_examples(confirm=False, family=None):
    shape = (16, 24, 3)
    keys = ("prev", "eye", "stationary", "future")
    path = ROOT / "artifacts/cardinal-minecraft/visual-motion-trial/motion.bin"
    dtype = [
        ("room", "u1"),
        ("turn", ">f4"),
        ("push", "i1"),
        *[(k, "u1", shape) for k in keys],
    ]
    rows = np.fromfile(path, dtype=dtype)
    if len(rows) != 1024 or len(np.unique(rows["room"])) != 64:
        raise ValueError("Incomplete motion capture")
    rooms = np.random.default_rng(23061).permutation(64)
    splits = []
    seen = set()
    groups = [rooms[:40], rooms[40:48], rooms[48:]]
    if confirm or family:
        folder = (
            "visual-motion-confirm"
            if family in (None, 1)
            else f"visual-motion-family-{family}"
        )
        independent = np.fromfile(path.parents[1] / folder / "motion.bin", dtype=dtype)
        if len(independent) != 1024 or len(np.unique(independent["room"])) != 64:
            raise ValueError("Incomplete confirmation")
        independent["room"] += 64
        rows = np.concatenate((rows, independent))
        groups[-1] = np.arange(64, 128)
    for group in groups:
        ids = []
        new = set()
        for i in np.flatnonzero(np.isin(rows["room"], group)):
            frames = {hashlib.sha256(rows[k][i].tobytes()).digest() for k in keys}
            if frames.isdisjoint(seen):
                ids.append(i)
                new.update(frames)
        splits.append(torch.tensor(ids))
        seen.update(new)
    images = [
        torch.from_numpy(rows[k].copy()).permute(0, 3, 1, 2).float() / 255 for k in keys
    ]
    return (
        *images,
        torch.from_numpy(rows["turn"].astype("f4")),
        torch.from_numpy(rows["push"].astype("f4")),
        torch.from_numpy(rows["room"].copy()),
        splits,
    )


def run(updates, confirm=False):
    torch.set_num_threads(2)
    start = time.perf_counter()
    prev, eye, stationary, future, turn, push, room, (train, val, test) = read_examples(
        confirm
    )
    changed = (stationary - future).abs().amax(1, keepdim=True) > 0.025

    def per_room(pred, ids, masked=True):
        err = (pred - future[ids]).abs().mean(1, keepdim=True)
        mask = changed[ids] if masked else torch.ones_like(err)
        return torch.stack(
            [
                (err[room[ids] == r] * mask[room[ids] == r]).sum()
                / mask[room[ids] == r].sum().clamp_min(1)
                for r in room[ids].unique()
            ]
        )

    result = {}
    full = {}
    valid_result = {}
    staged = None
    base = camera_baseline(eye[test], turn[test])[0]
    controls = matched_controls(anatomy_matrix())
    for name, graph in controls.items():
        scores = []
        whole = []
        valid = []
        for seed in (2407, 6091):
            torch.manual_seed(seed)
            model = TemporalRoomNeurons(graph)
            opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
            batches = torch.Generator().manual_seed(seed + 1)
            for _ in range(updates):
                ids = train[torch.randint(len(train), (24,), generator=batches)]
                pred = model(prev[ids], eye[ids], turn[ids], push[ids])
                error = F.smooth_l1_loss(pred, future[ids], reduction="none", beta=0.06)
                loss = (error * (1 + 24 * changed[ids])).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.inference_mode():
                pred = model(prev[test], eye[test], turn[test], push[test])
                scores.append(per_room(pred, test))
                whole.append(per_room(pred, test, False))
                pred = model(prev[val], eye[val], turn[val], push[val])
                valid.append(float(per_room(pred, val).mean()))
                if name == "intact" and seed == 2407:
                    valbase = camera_baseline(eye[val], turn[val])[0]
                    # Ship the preassigned seed only if it improves both validation measures.
                    if (
                        valid[-1] < float(per_room(valbase, val).mean())
                        and per_room(pred, val, False).mean()
                        < per_room(valbase, val, False).mean()
                    ):
                        staged = {
                            k: v.detach().clone() for k, v in model.state_dict().items()
                        }
        result[name] = torch.stack(scores)
        full[name] = float(torch.stack(whole).mean())
        valid_result[name] = valid
    comparisons = torch.stack(
        [result[n] - result["intact"] for n in controls if n.startswith("shuffle")]
    )
    draws = torch.randint(
        comparisons.shape[-1],
        (4000, comparisons.shape[-1]),
        generator=torch.Generator().manual_seed(10442),
    )
    lower = float(comparisons.mean(1)[:, draws].mean(2).amin(0).quantile(0.025))
    passed = bool((comparisons.mean(-1) > 0).all() and lower > 0)
    report = dict(
        task="next Paper view after observed object motion, a head turn and an issued lateral push",
        inputs="two previous optical frames, yaw delta and push; stationary counterfactual used only in loss and scoring",
        update_count=updates,
        seeds=[2407, 6091],
        train_validation_test_samples=[len(train), len(val), len(test)],
        held_out_rooms=room[test].unique().tolist(),
        changed_test_pixels=int(changed[test].sum()),
        criterion="both training seeds beat all five paired permutations on changed pixels and simultaneous lower bound above zero",
        changed_pixel_mae={n: float(v.mean()) for n, v in result.items()},
        whole_frame_mae=full,
        camera_changed_mae=float(per_room(base, test).mean()),
        camera_whole_mae=float(per_room(base, test, False).mean()),
        validation_changed_by_seed=valid_result,
        per_room_and_seed={n: v.tolist() for n, v in result.items()},
        simultaneous_lower_gain=lower,
        consistent_anatomical_advantage=passed,
        validation_promoted=staged is not None,
        seconds=round(time.perf_counter() - start, 2),
    )
    promote = (
        confirm
        and staged is not None
        and result["intact"][0].mean() < report["camera_changed_mae"]
        and full["intact"] < report["camera_whole_mae"]
    )
    report["checkpoint_published"] = bool(promote)
    report["confirmation_family"] = confirm
    if promote:
        tmp = MOTION_CHECKPOINT.with_suffix(".partial")
        torch.save(dict(version=1, model=staged, seed=2407, validation_pass=True), tmp)
        tmp.replace(MOTION_CHECKPOINT)
    (
        FOLDER / ("moving-rooms-confirm.json" if confirm else "moving-rooms.json")
    ).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                in (
                    "changed_pixel_mae",
                    "camera_changed_mae",
                    "seconds",
                    "consistent_anatomical_advantage",
                    "validation_promoted",
                )
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    run(args.updates, args.confirm)
