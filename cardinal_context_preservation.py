"""Preserve the resident's independent perspective and ordinary dialogue in one weight matrix."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from cardinal_calibrate import write
from cardinal_perspective_blend import materialize
from cardinal_social_readout import rows as read_rows


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
LAB = ARTIFACTS / "cardinal-minecraft"


def examples(directory, selected_modes, partitions):
    rows = json.loads((directory / "lessons.json").read_text(encoding="utf8"))
    for index, row in enumerate(rows):
        label = selected_modes.get(row["mode"])
        if label is None:
            continue
        with np.load(directory / f"{index:03}.npz") as capture:
            states = capture["state"]
            # Include both ends of a turn and interior word positions.
            indices = np.unique(
                np.linspace(0, len(states) - 1, min(9, len(states)), dtype=int)
            )
            partitions[row["split"]][label].append(
                torch.from_numpy(states[indices].copy()).float()
            )


def run():
    resident = ARTIFACTS / "cardinal-m-resident"
    perspective = ARTIFACTS / "cardinal-m-embodied-release"
    destination = ARTIFACTS / "cardinal-m-context-preserved"
    work = LAB / "context-preservation"
    for name in (
        "blocks.bin",
        "embedding.q8",
        "readout-energy.safetensors",
        "correspondence.safetensors",
        "tokenizer.json",
    ):
        if not (resident / name).samefile(perspective / name):
            raise ValueError(f"Feature space differs in {name}")
    groups = ("perspective", "everyday")
    data = {split: {key: [] for key in groups} for split in ("train", "validation")}
    train_dir = LAB / "embodied-weight-fit-v3"
    examples(
        train_dir,
        {"preferred": "perspective", "known": "everyday", "replay": "everyday"},
        data,
    )
    examples(LAB / "voice-fit", {"scene": "everyday"}, data)
    data = {
        split: {key: torch.cat(items) for key, items in points.items()}
        for split, points in data.items()
    }
    # Read all bytes that differ between the two packed inference heads. Earlier
    # training runs can have touched tokens absent from the most recent labels.
    cfg = json.loads((perspective / "lexical.json").read_text())
    width = sum(json.loads((perspective / "config.json").read_text())["widths"])
    shape = (cfg["rows"], width // 32 * 34)
    before = np.memmap(resident / "readout.q8", mode="r", dtype="u1", shape=shape)
    after = np.memmap(perspective / "readout.q8", mode="r", dtype="u1", shape=shape)
    differing = np.concatenate(
        [
            i
            + np.flatnonzero(
                np.any(before[i : i + 1024] != after[i : i + 1024], axis=1)
            )
            for i in range(0, shape[0], 1024)
        ]
    )
    old_social = load_file(str(resident / "social-readout.safetensors"))
    ids = np.union1d(differing, old_social["ids"].numpy())
    familiar = read_rows(resident, ids, width)
    familiar[torch.from_numpy(np.searchsorted(ids, old_social["ids"].numpy()))] += (
        old_social["delta"]
    )
    learned = read_rows(perspective, ids, width)
    delta = learned - familiar
    scale = (
        torch.cat(list(data["train"].values())).square().mean(0).sqrt().clamp_min(0.02)
    )
    inputs, targets, priors = [], [], []
    for label, raw in data["train"].items():
        standardized = raw / scale
        size = standardized.norm(dim=1, keepdim=True).clamp_min(1.0)
        inputs.append(standardized / size)
        target = raw @ delta.T / size
        targets.append(target if label == "perspective" else torch.zeros_like(target))
        priors.extend([len(raw)] * len(raw))
    design = torch.cat(inputs)
    expected = torch.cat(targets)
    gram = design @ design.T
    priors = torch.tensor(priors, dtype=torch.float32)
    errors, candidates = {}, {}
    for ridge in (0.0001, 0.001, 0.01, 0.05):
        system = gram + torch.diag(ridge * priors / priors.median())
        solution = (
            (design.T @ torch.linalg.solve(system, expected)).T / scale
        ).contiguous()
        metrics = {}
        for label, raw in data["validation"].items():
            original_shift = raw @ delta.T
            target = (
                original_shift
                if label == "perspective"
                else torch.zeros_like(original_shift)
            )
            metrics[label] = float(
                (raw @ solution.T - target).square().mean()
                / original_shift.square().mean().clamp_min(1.0e-9)
            )
        errors[ridge], candidates[ridge] = metrics, solution
    selected = min(errors, key=lambda r: max(errors[r].values()))
    digest = materialize(
        perspective, destination, ids, (familiar + candidates[selected]).contiguous()
    )
    history = json.loads((perspective / "variant-fit.json").read_text())
    history.update(previous_m_readout=history["m_readout"], m_readout=digest)
    write(destination / "variant-fit.json", history)
    record = dict(
        method="regularized dual-space least squares on frozen features; static quantized output",
        input_perspective_sha256=cfg["validation"]["readout"]["sha256"],
        readout_sha256=digest,
        physical_packed_rows_differing_before_fit=len(differing),
        fitted_rows=len(ids),
        selected_ridge=selected,
        relative_squared_validation_logit_error=errors,
        states={
            split: {key: len(x) for key, x in part.items()}
            for split, part in data.items()
        },
        inference_experts=0,
        inference_identity_prompt=False,
        inference_identity_filter=False,
    )
    work.mkdir(exist_ok=True, parents=True)
    provenance = json.loads((train_dir / "lessons.json").read_text(encoding="utf8"))
    provenance.extend(
        row
        for row in json.loads(
            (LAB / "voice-fit/lessons.json").read_text(encoding="utf8")
        )
        if row["mode"] == "scene"
    )
    write(work / "lessons.json", provenance)
    write(work / "fit.json", record)
    write(destination / "grounding-fit.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
