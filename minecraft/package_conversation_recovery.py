"""Fold the learned conversational update into the standalone child's quantized output weights."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from fit_conversation_recovery import BASE, ROOT, WORK

sys.path.insert(0, str(ROOT))
from cardinal_calibrate import write
from cardinal_perspective_blend import materialize
from cardinal_social_readout import rows

DEST = BASE.parent / "cardinal-m-conversation"


def package():
    fit = json.loads((WORK / "fit.json").read_text())
    path = WORK / "conversation-adapted.safetensors"
    if (
        fit.get("previous_embodiment_pairs", 0) < 1
        or hashlib.sha256(path.read_bytes()).hexdigest() != fit["sha256"]
    ):
        raise ValueError("A validated fit including embodiment examples is required")
    if fit["validation_objective_after"] >= fit["validation_objective_before"]:
        raise ValueError("Held-out objective did not improve")
    fitted = load_file(str(path))
    original = load_file(str(BASE / "conversation-recovery.safetensors"))
    ids = fitted["ids"]
    width = fitted["delta"].shape[1]
    base = rows(BASE, ids.numpy(), width)
    casual = torch.zeros_like(base)
    casual[torch.searchsorted(ids, original["ids"])] = original["delta"]
    # Bake only the learned residual. Preserve pre-existing grounded and motor calibrations.
    sha = materialize(BASE, DEST, ids, base + fitted["delta"] - casual)
    actual = rows(DEST, ids.numpy(), width)
    # The earlier casual speech projection is relative to the newly quantized default.
    correction = base + fitted["delta"] - actual
    path = DEST / "conversation-recovery.safetensors"
    temp = path.with_suffix(".pending")
    save_file(
        dict(ids=ids, delta=correction.contiguous()),
        str(temp),
        metadata={
            "base_readout": sha,
            "method": "preserve prior spoken calibration after static quantization",
        },
    )
    temp.replace(path)
    # The snapshot may have inherited an optional experiment pinned to the old digest.
    obsolete = DEST / "conversation-adapted.safetensors"
    if obsolete.is_file() and obsolete.samefile(
        BASE / "conversation-adapted.safetensors"
    ):
        obsolete.unlink()
    lineage = json.loads((BASE / "variant-fit.json").read_text())
    lineage.update(previous_m_readout=lineage["m_readout"], m_readout=sha)
    write(DEST / "variant-fit.json", lineage)
    write(
        DEST / "spoken-training.json",
        {
            **fit,
            "parent": BASE.name,
            "quantized_readout_sha256": sha,
            "root_mean_square_quantization_error": float(
                (actual - (base + fitted["delta"] - casual)).square().mean().sqrt()
            ),
            "parameters": json.loads((DEST / "config.json").read_text())["parameters"],
            "standalone_default": True,
        },
    )
    print(sha, flush=True)


if __name__ == "__main__":
    package()
