"""Multiply packed text operators by equal-parent log-amplitude quantile transport."""

import argparse
import ctypes as ct
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_quant import Kernels, upload


FORMATS = {
    0: (32, 128),
    7: (32, 24),
    8: (32, 34),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
}


def role(name):
    if "ffn_down" in name:
        return "ffn_write"
    if "ffn_gate_inp" in name or any(
        k in name for k in ("ssm_alpha", "ssm_beta", "attn_gate.")
    ):
        return "gating"
    if any(k in name for k in ("ffn_gate", "ffn_up")):
        return "ffn_read"
    if "attn_output" in name or "ssm_out" in name:
        return "sequence_write"
    if "attn_" in name:
        return "sequence_read"
    raise ValueError(f"Unclassified packed operator {name}")


def run(source, dest):
    snapshot(source, dest)
    meta = json.loads((source / "blocks.json").read_text())
    raw = np.memmap(source / "blocks.bin", mode="r", dtype=np.uint8)
    rng = np.random.default_rng(16011)
    kernel = Kernels()
    for t in FORMATS.keys() - {0}:
        h = ct.c_void_p()
        kernel.check(
            kernel.driver.cuModuleGetFunction(
                ct.byref(h), kernel.module, f"transport{t}".encode()
            )
        )
        kernel.functions["transport", t] = h
    tensors = {}
    distributions = defaultdict(list)
    for key, t in meta["entries"].items():
        kind = t["type"]
        if kind not in FORMATS or (
            kind == 0 and not key.endswith("ffn_gate_inp.weight")
        ):
            continue
        stage, p, name = key.split(".", 2)
        n, b = FORMATS[kind]
        blocks = raw[t["offset"] : t["offset"] + t["bytes"]].reshape(-1, b)
        chosen = rng.choice(len(blocks), min(3072, len(blocks)), replace=False)
        weights = (
            upload(blocks[chosen].view(np.float32))
            if kind == 0
            else kernel.decode(upload(blocks[chosen]), kind, n)
        )
        energy = weights.square().mean(1).sqrt().cpu().numpy()
        energy = energy[energy > 0]
        median = float(np.median(energy))
        group = (stage, role(name))
        distributions[group, p].append(np.log(energy / median))
        tensors[key] = (group, p, median)
    knots = np.linspace(0.002, 0.998, 129)
    maps, summary = {}, {}
    for group in sorted({k[0] for k in distributions}):
        quantiles = {
            p: np.quantile(np.concatenate(distributions[group, p]), knots).astype(
                np.float32
            )
            for p in ("qwen", "gemma")
            if (group, p) in distributions
        }
        if len(quantiles) != 2:
            raise ValueError(f"No correspondence for {group}")
        common = 0.5 * (quantiles["qwen"] + quantiles["gemma"])
        summary[".".join(group)] = {}
        for p, values in quantiles.items():
            change = common - values
            maps[group, p] = (upload(values), upload(change))
            summary[".".join(group)][p] = dict(
                median_multiplier=float(np.exp(change[64])),
                percentile_10_multiplier=float(np.exp(change[13])),
                percentile_90_multiplier=float(np.exp(change[115])),
                largest_absolute_log_multiplier=float(np.abs(change).max()),
            )
    target = dest / "blocks.transported.partial"
    sha = hashlib.sha256()
    params = 0
    changed = 0
    check_rows = []
    with target.open("wb") as output:
        for key, t in meta["entries"].items():
            if output.tell() != t["offset"]:
                raise ValueError("Index does not match sequential packed weights")
            data = raw[t["offset"] : t["offset"] + t["bytes"]]
            if key not in tensors:
                output.write(data)
                sha.update(data)
                continue
            group, p, median = tensors[key]
            kind = t["type"]
            n, b = FORMATS[kind]
            blocks = data.reshape(-1, b)
            cdf, gains = maps[group, p]
            params += int(np.prod(t["shape"]))
            step = (32 << 20) // b
            for start in range(0, len(blocks), step):
                cpu = blocks[start : start + step]
                buffer = upload(cpu)
                if kind == 0:
                    values = buffer.view(torch.float32)
                    position = (
                        values.square().mean(1).sqrt().clamp_min(1e-20) / median
                    ).log()
                    hi = torch.searchsorted(cdf, position).clamp(1, len(cdf) - 1)
                    a = (
                        (position - cdf[hi - 1])
                        / (cdf[hi] - cdf[hi - 1]).clamp_min(1e-8)
                    ).clamp(0, 1)
                    values.mul_(torch.lerp(gains[hi - 1], gains[hi], a).exp()[:, None])
                else:
                    kernel.launch(
                        "transport",
                        kind,
                        ((len(cpu) + 3) // 4, 1, 1),
                        (32, 4, 1),
                        (buffer, len(cpu), median, cdf, gains, len(cdf)),
                    )
                if start == 0:
                    k = min(256, len(cpu))
                    old = (
                        upload(cpu[:k].view(np.float32))
                        if kind == 0
                        else kernel.decode(upload(cpu[:k]), kind, n)
                    )
                    new = (
                        buffer[:k].view(torch.float32)
                        if kind == 0
                        else kernel.decode(buffer[:k], kind, n)
                    )
                    diff = float((new - old).norm() / old.norm().clamp_min(1e-8))
                    if not np.isfinite(diff):
                        raise ValueError(f"Nonfinite transported tensor {key}")
                    check_rows.append(dict(tensor=key, relative_change=diff))
                arr = buffer.cpu().numpy()
                off = 208 if kind == 14 else 0
                differs = (arr[:, off] != cpu[:, off]) | (
                    arr[:, off + 1] != cpu[:, off + 1]
                )
                if kind == 0:
                    differs = np.any(arr != cpu, axis=1)
                if kind in (7, 12, 13):
                    differs |= (arr[:, 2] != cpu[:, 2]) | (arr[:, 3] != cpu[:, 3])
                changed += int(differs.sum())
                out = memoryview(arr).cast("B")
                output.write(out)
                sha.update(out)
            if key.endswith("ffn_down.weight") and key.split(".")[3] == "0":
                print("Writing fused operators", key, flush=True)
    target.replace(dest / "blocks.bin")
    meta["sha256"] = sha.hexdigest()
    write(dest / "blocks.json", meta)
    config = json.loads((dest / "config.json").read_text())
    config.update(
        blocks_sha256=meta["sha256"],
        weight_transport="symmetric geometric barycenter of normalized block RMS by stage and operator role",
    )
    write(dest / "config.json", config)
    write(
        dest / "weight-transport.json",
        dict(
            coefficients=[0.5, 0.5],
            quantized_parameters_processed=params,
            projection_tensors=len(tensors),
            changed_quantization_groups=changed,
            groups=summary,
            sampled_tensor_checks=check_rows,
        ),
    )
    print(
        params,
        "parameters processed;",
        changed,
        "stored quantization groups changed",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/cardinal-equal"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/cardinal-transport")
    )
    a = parser.parse_args()
    with torch.inference_mode():
        run(a.source, a.output)
