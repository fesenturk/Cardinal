"""Numerical fusion invariants, independent CUDA reference checks, and artifact integrity."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import torch
from safetensors.torch import load_file

from cardinal_calibrate import write
from cardinal_correspondence import couple
from cardinal_quant import Kernels, upload
from cardinal_model import separate, rotated
from weight_fusion_components import OPENWEBUI_ROOT
from weight_fusion_gguf import Weights


def run(folder, output):
    torch.manual_seed(16011)
    maps = load_file(str(folder / "correspondence.safetensors"), device="cuda")
    swap_error = 0.0
    for stage in range(8):
        m = {
            k.split(".")[-1]: v
            for k, v in maps.items()
            if k.startswith(f"stage.{stage}.")
        }
        q, g = [torch.randn(3, len(m[k + "m"]), device="cuda") for k in ("q", "g")]
        joined = couple(q, g, m)
        swapped = {
            k: m[("g" if k[0] == "q" else "q") + k[1:]] if k[0] in "qg" else v
            for k, v in m.items()
        }
        reverse = couple(g, q, swapped)
        swap_error = max(
            swap_error,
            max(float((a - b).abs().max()) for a, b in zip(joined, reversed(reverse))),
        )
    x = torch.randn(6, 32, device="cuda")
    same = {
        p + s: (
            torch.zeros(32, device="cuda") if s == "m" else torch.eye(32, device="cuda")
        )
        for p in ("q", "g")
        for s in ("m", "a", "s")
    }
    same["rho"] = torch.ones(32, device="cuda")
    identical = max(float((v - x).abs().max()) for v in couple(x, x, same))
    a, b = torch.randn(3, 5120, device="cuda"), torch.randn(3, 2816, device="cuda")
    rotation = max(
        float((u - v).abs().max()) for u, v in zip((a, b), separate(rotated(a, b)))
    )
    checks = {}
    kernel = Kernels()
    entries = json.loads((folder / "blocks.json").read_text())
    mm = np.memmap(folder / "blocks.bin", mode="r", dtype=np.uint8)
    rng = np.random.default_rng(16011)
    with Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as io:
        for typ in (7, 8, 12, 13, 14):
            key, t = next(
                (k, v) for k, v in entries["entries"].items() if v["type"] == typ
            )
            cols = t["shape"][0]
            stride = t["raw_shape"][-1]
            raw = mm[t["offset"] : t["offset"] + t["bytes"]].reshape(-1, stride)
            sample = raw[rng.choice(len(raw), 32, replace=False)]
            stub = SimpleNamespace(
                data=sample,
                name=key,
                shape=(cols,),
                tensor_type=gguf.GGMLQuantizationType(typ),
            )
            cpu = torch.from_numpy(io.dequantize(stub)).cuda()
            packed = upload(sample)
            decoded = kernel.decode(packed, typ, cols)
            probe = torch.randn(1, cols, device="cuda")
            expected = probe @ cpu.T
            mv = kernel.mv(packed, typ, probe)
            checks[str(typ)] = {
                "relative_dequant_error": float((cpu - decoded).norm() / cpu.norm()),
                "relative_matvec_error": float(
                    (expected - mv).norm() / expected.norm()
                ),
            }
    assert max(swap_error, identical, rotation) < 1e-5
    assert max(v for group in checks.values() for v in group.values()) < 1e-4
    lex = json.loads((folder / "lexical.json").read_text())
    if (folder / "shared-lexical-report.json").exists():
        lex = json.loads((folder / "shared-lexical-report.json").read_text())
        prefix = "common-"
    else:
        lex = lex["validation"]
        prefix = ""
    expected = {
        "blocks.bin": entries["sha256"],
        **{prefix + k + ".q8": lex[k]["sha256"] for k in ("readout", "embedding")},
    }
    hashes = {}
    for name, digest in expected.items():
        with (folder / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if hashes[name] != digest:
            raise ValueError(f"Digest mismatch for {name}")
    write(
        output,
        dict(
            checkpoint=str(folder),
            swap_error=swap_error,
            identical_input_error=identical,
            rotation_roundtrip_error=rotation,
            kernel_reference=checks,
            verified_sha256=hashes,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with torch.inference_mode():
        run(a.model, a.output)
