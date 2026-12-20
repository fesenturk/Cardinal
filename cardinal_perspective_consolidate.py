"""Distil complementary resident checkpoints into a single affine readout on frozen fused features."""

import json
from pathlib import Path

import numpy as np
import torch

from cardinal_calibrate import write
from cardinal_embodied_fit import (
    TRAIN_PAIRS,
    VALIDATION_PAIRS,
    CHOICES,
    CHOICE_VALIDATION,
    ATTRIBUTIONS,
    ATTRIBUTION_VALIDATION,
)
from cardinal_perspective_blend import materialize
from cardinal_social_readout import rows as read_rows


ROOT = Path(__file__).resolve().parent / "artifacts"
TRIAL = ROOT / "cardinal-minecraft"
# Training-set annotations only. Nothing in the packaged decoder consults text
# labels, a specialist, this script, or an additional checkpoint.
INTRO = (
    {TRAIN_PAIRS[i][0] for i in (0, 1, 2, 3, 4, 24)}
    | {ATTRIBUTIONS[i][0] for i in (20, 21, 22)}
    | {VALIDATION_PAIRS[0][0]}
)
CONTINUITY = (
    {TRAIN_PAIRS[i][0] for i in (15, 16, 17, 19, 20)}
    | {CHOICES[i][0] for i in (19, 20, 21)}
    | {ATTRIBUTIONS[i][0] for i in (14, 16, 17, 26)}
    | {CHOICE_VALIDATION[i][0] for i in (3, 4)}
    | {ATTRIBUTION_VALIDATION[2][0]}
)


def group(row):
    if row["mode"] in ("known", "replay"):
        return "everyday"
    q = row["messages"][-1]["content"]
    if q in INTRO:
        return "introduction"
    if q in CONTINUITY:
        return "continuity"
    return "embodied"


def run():
    work = TRIAL / "embodied-weight-fit-v3"
    out = TRIAL / "embodied-weight-consolidation"
    source = ROOT / "cardinal-m-embodied-v3"
    dest = ROOT / "cardinal-m-embodied-release"
    first = ROOT / "cardinal-m-embodied"
    second = ROOT / "cardinal-m-embodied-v2"
    for folder in (first, second):
        if any(
            not (source / n).samefile(folder / n)
            for n in (
                "blocks.bin",
                "embedding.q8",
                "correspondence.safetensors",
                "readout-energy.safetensors",
            )
        ):
            raise ValueError("The three readouts do not share the same decoder")
    lessons = json.loads((work / "lessons.json").read_text(encoding="utf8"))
    partitions = {s: {} for s in ("train", "validation")}
    ids = set()
    for i, row in enumerate(lessons):
        with np.load(work / f"{i:03}.npz") as f:
            if row["split"] == "train" and row["mode"] != "replay":
                ids.update(map(int, f["tokens"]))
            if row["mode"] == "rejected":
                continue
            # Keep opening and closing states as well as the last content token.
            states = f["state"]
            chosen = sorted(
                {*range(min(4, len(states))), max(0, len(states) - 2), len(states) - 1}
            )
            partitions[row["split"]].setdefault(group(row), []).append(
                torch.from_numpy(states[chosen].copy())
            )
    vocabulary = np.array(sorted(ids))
    width = sum(json.loads((source / "config.json").read_text())["widths"])
    base = read_rows(source, vocabulary, width)
    one = read_rows(first, vocabulary, width) - base
    two = read_rows(second, vocabulary, width) - base
    goal = {
        "introduction": one,
        "everyday": one,
        "continuity": two,
        "embodied": torch.zeros_like(one),
    }
    samples = {
        s: {k: torch.cat(v) for k, v in grouped.items()}
        for s, grouped in partitions.items()
    }
    scale = (
        torch.cat(list(samples["train"].values()))
        .square()
        .mean(0)
        .sqrt()
        .clamp_min(0.01)
    )

    def system(split):
        design = []
        target = []
        weights = []
        for label, raw in samples[split].items():
            x = raw / scale
            length = x.norm(dim=1, keepdim=True).clamp_min(1.0)
            design.append(x / length)
            target.append((raw @ goal[label].T) / length)
            weights.extend([len(raw)] * len(raw))
        return torch.cat(design), torch.cat(target), torch.tensor(weights)

    x, y, sizes = system("train")
    gram = x @ x.T
    scores = {}
    solutions = {}
    for ridge in (0.001, 0.003, 0.01, 0.03, 0.10):
        # Equal total influence for each annotation group despite unequal sample counts.
        diag = ridge * sizes.float() / sizes.float().median()
        correction = (
            (x.T @ torch.linalg.solve(gram + torch.diag(diag), y)).T / scale
        ).contiguous()
        errors = {}
        for label, raw in samples["validation"].items():
            prediction = raw @ correction.T
            expected = raw @ goal[label].T
            normalizer = (raw @ one.T).square().mean().clamp_min(1.0e-5)
            errors[label] = float((expected - prediction).square().mean() / normalizer)
        scores[ridge] = errors
        solutions[ridge] = correction
    best = min(scores, key=lambda r: sum(scores[r].values()))
    digest = materialize(source, dest, vocabulary, base + solutions[best])
    history = json.loads((source / "variant-fit.json").read_text())
    history.update(previous_m_readout=history["m_readout"], m_readout=digest)
    write(dest / "variant-fit.json", history)
    report = dict(
        method="ridge distillation of token logits in one fused readout",
        readout_sha256=digest,
        ridge=best,
        validation_distortion=scores,
        changed_output_rows=len(vocabulary),
        reference_readouts={
            p.name: json.loads((p / "lexical.json").read_text())["validation"][
                "readout"
            ]["sha256"]
            for p in (first, second, source)
        },
        training_features={k: len(v) for k, v in samples["train"].items()},
        validation_features={k: len(v) for k, v in samples["validation"].items()},
        inference_experts=0,
        inference_identity_prompt=False,
        inference_identity_filter=False,
    )
    write(dest / "grounding-fit.json", report)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "fit.json", report)
    write(out / "lessons.json", lessons)
    print(digest, best, report["training_features"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
