"""Calibrate equal parental logit variance from the child's materialized joint output matrix."""

import argparse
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


def snapshot(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for original in source.iterdir():
        if original.is_file() and not (dest / original.name).exists():
            os.link(original, dest / original.name)


def run(source, dest, lexicon):
    snapshot(source, dest)
    lex = json.loads((source / "lexical.json").read_text())
    raw = np.memmap(
        source / "readout.q8",
        mode="r",
        dtype=np.uint8,
        shape=(lex["rows"], 7936 // 32 * 34),
    )
    maps = np.load(lexicon / "native-ids.npz")
    selected = np.flatnonzero(
        (np.diff(maps["qwen_offsets"]) == 1) & (np.diff(maps["gemma_offsets"]) == 1)
    )
    selected = selected[selected >= 6]
    kernels = Kernels()
    sums = [torch.zeros(k, device="cuda", dtype=torch.float64) for k in (5120, 2816)]
    gram = [torch.zeros(k, k, device="cuda") for k in (5120, 2816)]
    for batch in np.array_split(selected, math.ceil(len(selected) / 1024)):
        weight = kernels.decode(upload(raw[batch]), 8, 7936)
        for i, w in enumerate(separate(weight)):
            sums[i] += w.sum(0, dtype=torch.float64)
            gram[i].addmm_(w.T, w)
    weights = {}
    for name, s, c in zip(("q", "g"), sums, gram):
        mean = (s / len(selected)).float()
        cov = c / (len(selected) - 1) - torch.outer(mean, mean) * (
            len(selected) / (len(selected) - 1)
        )
        factor = torch.linalg.cholesky(cov)
        weights[name] = factor.cpu().contiguous()
    save_file(weights, str(dest / "readout-energy.safetensors"))
    # Replace files atomically; immutable bulk files can be shared by hard links.
    tmp = dest / "loader.tmp"
    shutil.copyfile(Path(__file__).with_name("cardinal_model.py"), tmp)
    tmp.replace(dest / "cardinal_model.py")
    config = json.loads((source / "config.json").read_text())
    config.update(
        readout_energy="equal variance on exact shared lexical rows",
        energy_calibration_rows=len(selected),
        model_id="cardinal",
        display_name="Cardinal",
        input_modalities=["text"],
    )
    write(dest / "config.json", config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/cardinal"))
    p.add_argument("--output", type=Path, default=Path("artifacts/cardinal-equal"))
    p.add_argument(
        "--lexicon", type=Path, default=Path("artifacts/cardinal-rebuild/lexicon")
    )
    a = p.parse_args()
    with torch.inference_mode():
        run(a.source, a.output, a.lexicon)
