"""Verify Cardinal's fused recurrent CUDA scan against its native PyTorch operator on JET."""

import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from cardinal_blocks import delta_recurrence
from cardinal_quant import Kernels

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def validate():
    source = ROOT / "cardinal_kernels.cu"
    kernels = Kernels(source)
    results = []
    rng = torch.Generator(device="cuda").manual_seed(81473)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.float32, device="cuda", generator=rng)

    def identical(left, right):
        return torch.equal(
            left.contiguous().view(torch.int32), right.contiguous().view(torch.int32)
        )

    for steps in (1, 8, 32, 96, 128):
        query, key = (
            torch.nn.functional.normalize(rand(steps, 48, 128), dim=-1)
            for _ in range(2)
        )
        value = rand(steps, 48, 256)[:, :, ::2]
        beta, retain = rand(steps, 48).sigmoid(), rand(steps, 48).sigmoid()
        beta[:, 0] = 0.0
        retain[:, 1] = 1.0
        prior = rand(48, 128, 128)
        saved = prior.clone()
        inputs = query, key, value, beta, retain
        native = delta_recurrence(*inputs, prior)
        fused = kernels.delta_scan(*inputs, prior)
        torch.cuda.synchronize()
        for field, a, b in zip(("history", "state"), native, fused, strict=True):
            if not identical(a, b):
                aa, bb = (
                    a.contiguous().view(torch.int32),
                    b.contiguous().view(torch.int32),
                )
                diff = (aa != bb).nonzero()
                index = tuple(diff[0].tolist())
                raise AssertionError(
                    f"{len(diff)} {field} values differ at {steps} steps. "
                    f"First {index}: {int(aa[index])} vs {int(bb[index])} (FP32 bits)"
                )
        if not identical(prior, saved):
            raise AssertionError("The CUDA kernel modified the caller's prior state")
        split = max(1, steps // 2)
        if split < steps:
            first, state = kernels.delta_scan(*(x[:split] for x in inputs), prior)
            rest, state = kernels.delta_scan(*(x[split:] for x in inputs), state)
            if not identical(native[0], torch.cat((first, rest))) or not identical(
                native[1], state
            ):
                raise AssertionError("Continuing the scan changed the result")
        elapsed = {"pytorch": [], "cuda": []}
        for trial in range(9):
            names = ("pytorch", "cuda") if trial % 2 else ("cuda", "pytorch")
            for name in names:
                fn = kernels.delta_scan if name == "cuda" else delta_recurrence
                torch.cuda.synchronize()
                start = time.perf_counter()
                fn(*inputs, prior)
                torch.cuda.synchronize()
                elapsed[name].append(1000 * (time.perf_counter() - start))
        results.append(
            dict(
                steps=steps,
                history_values=native[0].numel(),
                state_values=native[1].numel(),
                identical_bits=True,
                median_ms={
                    k: round(statistics.median(v), 3) for k, v in elapsed.items()
                },
            )
        )
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        kernel_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        shape=[48, 128, 128],
        cases=results,
    )
    path = ROOT / "artifacts/cardinal-performance/recurrent-scan.json"
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
    tmp.replace(path)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    validate()
