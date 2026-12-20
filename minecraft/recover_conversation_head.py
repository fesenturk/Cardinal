"""Recover an earlier Cardinal-M conversational readout in the current shared feature space."""

import json
from pathlib import Path
import sys
import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_social_readout import rows


def run():
    trained = ROOT / "artifacts/cardinal-m-interoceptive-preference"
    prior = ROOT / "artifacts/cardinal-m-resident"
    for filename in (
        "blocks.bin",
        "embedding.q8",
        "correspondence.safetensors",
        "tokenizer.json",
        "readout-energy.safetensors",
    ):
        if not (prior / filename).samefile(trained / filename):
            raise ValueError("Differing feature space: " + filename)
    lex = json.loads((trained / "lexical.json").read_text())
    width = sum(json.loads((trained / "config.json").read_text())["widths"])
    shape = (lex["rows"], width // 32 * 34)
    a, b = [
        np.memmap(p / "readout.q8", "u1", "r", shape=shape) for p in (trained, prior)
    ]
    ids = np.concatenate(
        [
            start
            + np.flatnonzero(
                np.any(a[start : start + 768] != b[start : start + 768], axis=1)
            )
            for start in range(0, len(a), 768)
        ]
    )
    previous = load_file(str(prior / "social-readout.safetensors"))
    ids = np.union1d(ids, previous["ids"].numpy())
    delta = rows(prior, ids, width) - rows(trained, ids, width)
    delta[torch.from_numpy(np.searchsorted(ids, previous["ids"].numpy()))] += previous[
        "delta"
    ]
    path = trained / "conversation-recovery.safetensors"
    tmp = path.with_suffix(".pending")
    save_file(
        dict(ids=torch.tensor(ids), delta=delta.contiguous()),
        str(tmp),
        metadata={
            "base_readout": lex["validation"]["readout"]["sha256"],
            "prior": prior.name,
        },
    )
    tmp.replace(path)
    print(f"{len(ids)} output rows calibrated from earlier fused dialogue weights")


if __name__ == "__main__":
    run()
