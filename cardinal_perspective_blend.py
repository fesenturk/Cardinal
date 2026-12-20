"""Choose a static interpolation of two successive resident readouts and materialize it once."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_social_readout import rows as read_rows
from weight_fusion_components import OPENWEBUI_ROOT
from weight_fusion_gguf import Weights


def materialize(source, output, ids, weights):
    if source.resolve() == output.resolve():
        raise ValueError("Use a fresh checkpoint for the result")
    snapshot(source, output)
    target = output / "readout.q8"
    tmp = target.with_suffix(".partial")
    shutil.copyfile(source / target.name, tmp)
    with Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as writer:
        packed = writer.quantize_q8(weights.contiguous().numpy())
    with tmp.open("r+b") as f:
        for row, v in zip(ids, packed, strict=True):
            f.seek(int(row) * packed.shape[1])
            f.write(v)
    tmp.replace(target)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    lexical = json.loads((source / "lexical.json").read_text())
    lexical["validation"]["readout"]["sha256"] = digest
    write(output / "lexical.json", lexical)
    return digest


def run(first, second, training, output, keep):
    for filename in (
        "blocks.bin",
        "correspondence.safetensors",
        "embedding.q8",
        "tokenizer.json",
    ):
        if not (first / filename).samefile(second / filename):
            raise ValueError("Interpolation requires identical frozen feature spaces")
    one = json.loads((first / "grounding-fit.json").read_text())
    two = json.loads((second / "grounding-fit.json").read_text())
    if two["source_readout_sha256"] != one["readout_sha256"]:
        raise ValueError("Second fit is not a successor of the first")
    lessons = json.loads((training / "lessons.json").read_text(encoding="utf8"))
    ids = set()
    validation = []
    for i, lesson in enumerate(lessons):
        with np.load(training / f"{i:03}.npz") as f:
            if lesson["split"] == "train" and lesson["mode"] != "replay":
                ids.update(map(int, f["tokens"]))
            elif lesson["split"] == "validation" and lesson["mode"] == "preferred":
                validation.append(
                    (torch.from_numpy(f["state"].copy()), f["tokens"].copy())
                )
    ids = np.array(sorted(ids))
    index = {int(t): i for i, t in enumerate(ids)}
    if len(ids) != two["changed_output_rows"]:
        raise ValueError("The saved fit and captured token rows disagree")
    width = sum(json.loads((first / "config.json").read_text())["widths"])
    a = read_rows(first, ids, width)
    b = read_rows(second, ids, width)
    bias = torch.from_numpy(np.load(first / "lexical-bias.npy")[ids].copy())
    # Each held-out prompt gets one vote. A small coefficient grid avoids fitting
    # a separate parameter to each validation example. The closed-vocabulary
    # score is used only for selecting the blend; the raw tests use the entire vocabulary.
    curves = {mix: [] for mix in (0.35, 0.45, 0.55, 0.65, 0.75)}
    for x, target in validation:
        mask = [i for i, t in enumerate(target) if int(t) in index]
        y = torch.tensor([index[int(target[i])] for i in mask])
        left = x[mask] @ a.T + bias
        right = x[mask] @ b.T + bias
        for mix in curves:
            curves[mix].append(float(F.cross_entropy(torch.lerp(left, right, mix), y)))
    scores = {mix: sum(v) / len(v) for mix, v in curves.items()}
    alpha = min(scores, key=scores.get)
    if output.resolve() in (first.resolve(), second.resolve()):
        raise ValueError("Choose a separate output directory")
    digest = materialize(second, output, ids, torch.lerp(a, b, alpha))
    lineage = json.loads((second / "variant-fit.json").read_text())
    lineage.update(previous_m_readout=two["readout_sha256"], m_readout=digest)
    write(output / "variant-fit.json", lineage)
    record = dict(
        method="validation-selected static interpolation of successive learned readouts",
        readout_sha256=digest,
        first_readout=one["readout_sha256"],
        second_readout=two["readout_sha256"],
        second_fraction=alpha,
        candidate_validation_scores=scores,
        validation_prompts=len(validation),
        changed_output_rows=len(ids),
        selection_metric="mean per-prompt cross-entropy restricted to supervised vocabulary rows",
        test_questions_used_for_coefficient_selection=False,
        default_chat_profile="bare",
        input_identity_filter=False,
        output_identity_filter=False,
    )
    write(output / "grounding-fit.json", record)
    keep.mkdir(parents=True, exist_ok=True)
    write(keep / "fit.json", record)
    # The transcript verifier checks every evaluation prompt for overlap with these lessons.
    write(keep / "lessons.json", lessons)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=Path, default=Path("artifacts/cardinal-m-embodied"))
    p.add_argument(
        "--second", type=Path, default=Path("artifacts/cardinal-m-embodied-v2")
    )
    p.add_argument(
        "--training",
        type=Path,
        default=Path("artifacts/cardinal-minecraft/embodied-weight-fit-v2"),
    )
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/cardinal-m-embodied-blend")
    )
    p.add_argument(
        "--work",
        type=Path,
        default=Path("artifacts/cardinal-minecraft/embodied-weight-blend"),
    )
    args = p.parse_args()
    torch.set_num_threads(3)
    run(args.first, args.second, args.training, args.output, args.work)
