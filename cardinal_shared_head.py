"""Build one lexical basis for all input and output dimensions using full-rank CCA."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from safetensors.torch import save_file

from cardinal_calibrate import write
from cardinal_model import separate
from cardinal_quant import Kernels, upload
from weight_fusion_gguf import Weights
from weight_fusion_components import OPENWEBUI_ROOT


def fit_matrix(raw, kernel, indices):
    widths = (5120, 2816)
    cov = [torch.zeros(n, n, device="cuda") for n in widths]
    sums = [torch.zeros(n, device="cuda", dtype=torch.float64) for n in widths]
    cross = torch.zeros(*widths, device="cuda")
    for rows in np.array_split(indices, math.ceil(len(indices) / 2048)):
        x, y = separate(kernel.decode(upload(raw[rows]), 8, 7936))
        for i, t in enumerate((x, y)):
            cov[i].addmm_(t.T, t)
            sums[i] += t.sum(0, dtype=torch.float64)
        cross.addmm_(x.T, y)
    means = [(s / len(indices)).float() for s in sums]
    factors = []
    for c, m in zip(cov, means):
        c = c / len(indices) - torch.outer(m, m)
        c.diagonal().add_(c.diagonal().mean() * 1e-6)
        factors.append(torch.linalg.cholesky(c))
    cross = cross / len(indices) - torch.outer(*means)
    whitened = torch.linalg.solve_triangular(factors[0], cross, upper=False)
    whitened = torch.linalg.solve_triangular(
        factors[1], whitened.T.contiguous(), upper=False
    ).T
    eigen, v = torch.linalg.eigh(whitened.T @ whitened)
    v = v.flip((1,))
    rho = eigen.flip((0,)).clamp_min(1e-9).sqrt()
    u = (whitened @ v) / rho
    analysis, synthesis = [], []
    for l, r in zip(factors, (u, v)):
        analysis.append(torch.linalg.solve_triangular(l.T, r, upper=True))
        synthesis.append((r.T @ l.T).contiguous())
    return means, analysis, synthesis, rho.clamp(0, 1)


def run(src, dest, lexicon):
    dest.mkdir(parents=True, exist_ok=True)
    omit = {
        "embedding.q8",
        "readout.q8",
        "readout-energy.safetensors",
        "config.json",
        "cardinal_model.py",
    }
    for f in src.iterdir():
        if f.is_file() and f.name not in omit and not (dest / f.name).exists():
            os.link(f, dest / f.name)
    meta = json.loads((src / "lexical.json").read_text())
    maps = np.load(lexicon / "native-ids.npz")
    ids = np.flatnonzero(
        (np.diff(maps["qwen_offsets"]) == 1) & (np.diff(maps["gemma_offsets"]) == 1)
    )
    ids = np.random.default_rng(16011).permutation(ids[ids >= 6])
    train, hold = ids[4096:], ids[:4096]
    weights, report = {}, {}
    kernel = Kernels()
    for kind in ("readout", "embedding"):
        raw = np.memmap(
            src / (kind + ".q8"),
            mode="r",
            dtype=np.uint8,
            shape=(meta["rows"], 7936 // 32 * 34),
        )
        means, analysis, synthesis, rho = fit_matrix(raw, kernel, train)

        def encoded(observed):
            return [
                (x - m) @ a
                for x, m, a in zip(
                    separate(kernel.decode(upload(observed), 8, 7936)), means, analysis
                )
            ]

        held = encoded(raw[hold])
        centered = [x - x.mean(0) for x in held]
        corr = (centered[0] * centered[1]).sum(0) / (
            centered[0].norm(dim=0) * centered[1].norm(dim=0)
        ).clamp_min(1e-8)
        normalizer = torch.rsqrt(2 * (1 + rho))
        for i, p in enumerate(("q", "g")):
            weights[kind + "." + p + "s"] = synthesis[i].cpu()
            if kind == "embedding":
                weights[kind + "." + p + "m"] = means[i].cpu()
        report[kind] = dict(
            rank=len(rho),
            train_token_rows=len(train),
            heldout_token_rows=len(hold),
            heldout_mean_correlation=float(corr.mean()),
            heldout_median_correlation=float(corr.median()),
            training_correlation_range=[float(rho.min()), float(rho.max())],
        )
        target = dest / ("common-" + kind + ".q8")
        digest = hashlib.sha256()
        with (
            Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as writer,
            target.with_suffix(".tmp").open("wb") as fh,
        ):
            for start in range(0, len(raw), 1536):
                a, b = encoded(raw[start : start + 1536])
                joint = (a + b) * normalizer
                packed = writer.quantize_q8(joint.cpu().numpy())
                view = memoryview(packed).cast("B")
                fh.write(view)
                digest.update(view)
        target.with_suffix(".tmp").replace(target)
        report[kind]["sha256"] = digest.hexdigest()
        print(kind, report[kind], flush=True)
    save_file(
        {k: v.contiguous() for k, v in weights.items()},
        str(dest / "shared-axes.safetensors"),
    )
    shutil.copyfile(
        Path(__file__).with_name("cardinal_model.py"), dest / "cardinal_model.py"
    )
    conf = json.loads((src / "config.json").read_text())
    conf.pop("readout_energy", None)
    conf.pop("energy_calibration_rows", None)
    conf.update(
        shared_lexical_width=2816,
        parameters=conf["parameters"]
        - 2 * meta["rows"] * (7936 - 2816)
        + sum(v.numel() for v in weights.values()),
    )
    write(dest / "shared-lexical-report.json", report)
    write(dest / "config.json", conf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/cardinal-transport"))
    p.add_argument("--output", type=Path, default=Path("artifacts/cardinal-common"))
    p.add_argument(
        "--lexicon", type=Path, default=Path("artifacts/cardinal-rebuild/lexicon")
    )
    a = p.parse_args()
    with torch.inference_mode():
        run(a.source, a.output, a.lexicon)
