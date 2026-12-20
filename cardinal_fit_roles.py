"""Fit the child's ten chat-control embeddings to equal relative native reconstruction error."""

import argparse
import json
from pathlib import Path
import shutil
import hashlib

import numpy as np
import torch
from safetensors.torch import load_file

from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_model import separate
from cardinal_quant import Kernels, upload
from weight_fusion_components import OPENWEBUI_ROOT
from weight_fusion_gguf import Weights


def run(source, paired, dest):
    snapshot(source, dest)
    fields = json.loads((source / "lexical.json").read_text())
    ids = np.unique([t for seq in fields["roles"].values() for t in seq])
    kernel = Kernels()
    shared = load_file(str(source / "shared-axes.safetensors"), device="cuda")
    original = np.memmap(paired / "embedding.q8", mode="r", dtype=np.uint8).reshape(
        -1, 7936 // 32 * 34
    )
    current = np.memmap(
        source / "common-embedding.q8", mode="r", dtype=np.uint8
    ).reshape(-1, 2816 // 32 * 34)
    q, g = separate(kernel.decode(upload(original[ids]), 8, 7936))
    initial = kernel.decode(upload(current[ids]), 8, 2816)
    maps = [shared["embedding." + p + "s"] for p in ("q", "g")]
    observations = [
        x - shared["embedding." + p + "m"] for x, p in zip((q, g), ("q", "g"))
    ]
    grams = [m @ m.T for m in maps]
    corrected = []
    for i in range(len(ids)):
        energy = [obs[i].square().sum().clamp_min(1e-8) for obs in observations]
        gram = sum(0.5 * gram / e for gram, e in zip(grams, energy))
        rhs = sum(
            0.5 * (obs[i] @ m.T) / e for obs, m, e in zip(observations, maps, energy)
        )
        ridge = gram.diagonal().mean() * 0.001
        gram.diagonal().add_(ridge)
        corrected.append(
            torch.cholesky_solve(
                (rhs + ridge * initial[i])[:, None], torch.linalg.cholesky(gram)
            )[:, 0]
        )
    corrected = torch.stack(corrected)

    def error(z):
        return [
            float(((z @ m - obs).norm(dim=-1) / obs.norm(dim=-1)).mean())
            for m, obs in zip(maps, observations)
        ]

    target = dest / "common-embedding.q8"
    tmp = target.with_suffix(".tmp")
    shutil.copyfile(source / target.name, tmp)
    with Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as writer:
        rows = writer.quantize_q8(corrected.cpu().numpy())
    with tmp.open("r+b") as stream:
        for i, row in zip(ids, rows):
            stream.seek(int(i) * len(row))
            stream.write(row)
    tmp.replace(target)
    final = kernel.decode(upload(rows), 8, 2816)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = json.loads((source / "shared-lexical-report.json").read_text())
    meta["embedding"]["sha256"] = digest
    write(dest / "shared-lexical-report.json", meta)
    report = dict(
        control_rows=len(ids),
        loss_weights=[0.5, 0.5],
        before=error(initial),
        after_q8=error(final),
    )
    write(dest / "role-fit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--paired", type=Path, default=Path("artifacts/cardinal-transport"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with torch.inference_mode():
        run(a.source, a.paired, a.output)
