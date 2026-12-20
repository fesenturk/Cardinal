"""Compare CUDA dot kernels on resident checkpoint matrices with the original FP32 reduction."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_quant import Kernels


def timings(operations):
    samples = [[], []]
    for trial in range(9):
        for index in (0, 1) if trial % 2 else (1, 0):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(16):
                operations[index]()
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end) / 16)
    return samples


@torch.inference_mode()
def compare(directory, sources):
    kernels = [Kernels(path) for path in sources]
    entries = json.loads((directory / "blocks.json").read_text())["entries"]
    storage = np.memmap(directory / "blocks.bin", mode="r", dtype=np.uint8)
    matrices = [
        "0.qwen.blk.0.ffn_gate.weight",
        "0.qwen.blk.0.ffn_down.weight",
        "0.qwen.blk.0.attn_qkv.weight",
        "0.qwen.blk.0.ssm_out.weight",
        "0.qwen.blk.0.ssm_alpha.weight",
        "0.gemma.blk.0.ffn_gate_up_exps.weight",
        next(
            key
            for key, spec in entries.items()
            if spec["type"] == 13 and len(spec["shape"]) == 3
        ),
    ]
    generator = torch.Generator(device="cuda").manual_seed(815106)
    rows = []
    for name in matrices:
        spec = entries[name]
        cols, _, *experts = spec["shape"]
        array = np.ndarray(
            spec["raw_shape"],
            dtype=spec["dtype"],
            buffer=storage,
            offset=spec["offset"],
        )
        weights = torch.tensor(array[:4] if experts else array, device="cuda")
        batches = 4 if experts else 1
        x = torch.randn(batches, cols, device="cuda", generator=generator)
        ids = torch.tensor([2, 0, 3, 1, 3, 2, 0, 3], device="cuda", dtype=torch.int32)
        for mode in ("mv", "routed") if experts else ("mv",):

            def call(kernel, data=x):
                if mode == "routed":
                    return kernel.routed(weights, spec["type"], data, ids, 2)
                return kernel.mv(weights, spec["type"], data)

            for data in (x, x[:, :-17]):
                old, new = (call(kernel, data) for kernel in kernels)
                if not torch.equal(old.view(torch.int32), new.view(torch.int32)):
                    raise AssertionError(
                        f"{name} {mode} {data.shape}: output bits differ"
                    )
            samples = timings([lambda k=k: call(k) for k in kernels])
            base, candidate = map(median, samples)
            rows.append(
                dict(
                    tensor=name,
                    kind=spec["type"],
                    mode=mode,
                    packed_shape=list(weights.shape),
                    columns=cols,
                    compared_bits_exact=True,
                    checked_tail_columns=cols - 17,
                    baseline_ms=base,
                    candidate_ms=candidate,
                    speedup=base / candidate,
                    trials_ms=samples,
                )
            )
            print(f"{name} {mode}: {base:.4f} -> {candidate:.4f} ms", flush=True)
        del weights
    return dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        checkpoint=directory.name,
        sources=[hashlib.sha256(s.read_bytes()).hexdigest() for s in sources],
        cases=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    performance = ROOT / "artifacts/cardinal-performance"
    parser.add_argument(
        "--reference",
        type=Path,
        default=performance / "prior-runtime/cardinal_kernels.cu",
    )
    parser.add_argument("--candidate", type=Path, default=ROOT / "cardinal_kernels.cu")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "artifacts/cardinal-m-social-retention",
    )
    parser.add_argument(
        "--output", type=Path, default=performance / "packed-dot-cuda.json"
    )
    args = parser.parse_args()
    result = compare(args.checkpoint, (args.reference, args.candidate))
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
