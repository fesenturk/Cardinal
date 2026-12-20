"""Measure how much of a held-out circuit state is recoverable before the language readout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def audit(work):
    report = json.loads((work / "fit.json").read_text())
    labels = list(json.loads((work / "measured-states.json").read_text()))
    rows = json.loads((work / "lessons.json").read_text())[
        : report["physical_state_examples"]
    ]
    groups = []
    splits = []
    for offset in range(0, len(rows), len(labels)):
        batch = rows[offset : offset + len(labels)]
        if (
            len({r["messages"][-1]["content"] for r in batch}) != 1
            or len({r["split"] for r in batch}) != 1
        ):
            raise ValueError(
                "Each matched group must share a visitor question and split"
            )
        features = []
        for i in range(offset, offset + len(labels)):
            with np.load(work / f"{i:03}.npz") as captured:
                features.append(torch.from_numpy(captured["state"][0].copy()).float())
        groups.append(torch.stack(features))
        splits.append(batch[0]["split"])
    x = F.normalize(torch.stack(groups), dim=-1)
    within = x - x.mean(dim=1, keepdim=True)
    train = torch.tensor([s == "train" for s in splits])
    prototypes = F.normalize(within[train].mean(dim=0), dim=-1)
    predictions = (F.normalize(within[~train], dim=-1) @ prototypes.T).argmax(-1)
    expected = torch.arange(len(labels)).expand_as(predictions)
    result = dict(
        method="nearest train-set centroid on question-centered first-token fused hidden states",
        inputs="scene and serialized measurements of the four actual circuit states",
        separate_numeric_decoder_injection=False,
        feature_width=x.shape[-1],
        conditions=labels,
        training_questions=int(train.sum()),
        held_out_questions=int((~train).sum()),
        correct=int((predictions == expected).sum()),
        trials=expected.numel(),
        predicted=[[labels[i] for i in row] for row in predictions.tolist()],
        mean_state_residual_norm=float(within.norm(dim=-1).mean()),
        mean_question_residual_norm=float(
            (x.mean(dim=1) - x.mean(dim=(0, 1))).norm(dim=-1).mean()
        ),
    )
    (work / "hidden-state-transfer.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    torch.set_num_threads(1)
    audit(parser.parse_args().work)
