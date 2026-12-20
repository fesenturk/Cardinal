"""Calibrate exact CUDA weight transfers from the actual memory-mapped checkpoint on this host."""

import json
import argparse
from pathlib import Path
from statistics import median
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_quant import Kernels, PackedSource
from cardinal_accelerators import TRANSFERS, transfer_layout
from cardinal_blocks import NativeBlock


@torch.inference_mode()
def calibrate_prefetch():
    from urllib.request import urlopen

    policy = json.loads(TRANSFERS.read_text())
    with urlopen("http://127.0.0.1:8083/health", timeout=5) as response:
        directory = Path(json.load(response)["directories"]["Cardinal-M"])
    description = json.loads((directory / "blocks.json").read_text())
    storage = np.memmap(directory / "blocks.bin", mode="r", dtype=np.uint8)
    tensors = {}
    for key, entry in description["entries"].items():
        _, family, name = key.split(".", 2)
        if family != "qwen":
            continue
        data = np.ndarray(
            entry["raw_shape"],
            dtype=entry["dtype"],
            buffer=storage,
            offset=entry["offset"],
        )
        tensors[name] = SimpleNamespace(
            data=data, tensor_type=entry["type"], shape=entry["shape"]
        )
    bank = PackedSource(
        tensors, description["fields"]["qwen"], Kernels(ROOT / "cardinal_kernels.cu")
    )
    bank.vector_allowance = 8 * 1024**2
    bank.async_upload = policy["enabled"]["async_upload"]
    layers = [NativeBlock(bank, "qwen", i) for i in (40, 41, 42, 43)]
    torch.manual_seed(126)
    x = torch.randn(1, 5120, device="cuda")

    def forward(fast):
        bank.prefetch_dense = fast
        y = x
        for layer in layers:
            y = layer(y, {})
            layer.weights.clear()
            layer.events.clear()
        return y

    ref = forward(False)
    trial = forward(True)
    torch.testing.assert_close(trial, ref, atol=0, rtol=0)
    times = {False: [], True: []}
    for index in range(11):
        for fast in (True, False) if index % 2 else (False, True):
            torch.cuda.synchronize()
            start = time.perf_counter()
            forward(fast)
            torch.cuda.synchronize()
            times[fast].append(1000 * (time.perf_counter() - start))
    a, b = (median(times[flag]) for flag in (False, True))
    policy["enabled"]["prefetch_dense"] = bank.copy_stream is not None and b < 0.95 * a
    policy["results"]["prefetch_dense"] = dict(
        baseline_ms=a,
        candidate_ms=b,
        baseline_trials_ms=times[False],
        candidate_trials_ms=times[True],
        exact=True,
        decoder_layers=[40, 41, 42, 43],
    )
    staged = TRANSFERS.with_suffix(".pending")
    staged.write_text(json.dumps(policy, indent=2))
    staged.replace(TRANSFERS)
    print(
        dict(
            baseline_ms=a, candidate_ms=b, enabled=policy["enabled"]["prefetch_dense"]
        ),
        flush=True,
    )


@torch.inference_mode()
def calibrate():
    from urllib.request import urlopen

    with urlopen("http://127.0.0.1:8083/health", timeout=5) as response:
        directory = Path(json.load(response)["directories"]["Cardinal-M"])
    description = json.loads((directory / "blocks.json").read_text())
    storage = np.memmap(directory / "blocks.bin", mode="r", dtype=np.uint8)
    results = {}
    enabled = {}
    for option, key in (
        ("async_upload", "0.qwen.blk.0.ffn_gate.weight"),
        ("direct_expert_upload", "0.gemma.blk.0.ffn_gate_up_exps.weight"),
    ):
        info = description["entries"][key]
        data = np.ndarray(
            info["raw_shape"],
            dtype=info["dtype"],
            buffer=storage,
            offset=info["offset"],
        )
        bank = PackedSource({key: SimpleNamespace(data=data)}, {}, None)
        refs = (
            np.random.default_rng(712).choice(128, 8, replace=False)
            if data.ndim == 3
            else None
        )
        expected = data if refs is None else data[refs]
        elapsed = {False: [], True: []}
        for fast in (False, True):
            setattr(bank, option, fast)
            np.testing.assert_array_equal(bank.raw(key, refs).cpu().numpy(), expected)
        for trial in range(9):
            for fast in (True, False) if trial % 2 else (False, True):
                setattr(bank, option, fast)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(5):
                    packed = bank.raw(key, refs)
                    # A small device operation also exercises same-stream transfer ordering.
                    packed.flatten()[::8192].float().sum()
                torch.cuda.synchronize()
                elapsed[fast].append((time.perf_counter() - start) * 200)
        slow, fast = (median(elapsed[i]) for i in (False, True))
        results[option] = dict(
            baseline_ms=round(slow, 3),
            candidate_ms=round(fast, 3),
            bytes=expected.nbytes,
            exact=True,
            baseline_trials_ms=elapsed[False],
            candidate_trials_ms=elapsed[True],
        )
        enabled[option] = fast < 0.97 * slow
    kernels = Kernels(ROOT / "cardinal_kernels.cu")
    prefix = "blk.0."
    tensors = {}
    for suffix in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight"):
        desc = description["entries"]["0.gemma." + prefix + suffix]
        matrix = np.ndarray(
            desc["raw_shape"],
            dtype=desc["dtype"],
            buffer=storage,
            offset=desc["offset"],
        )
        tensors[prefix + suffix] = SimpleNamespace(
            data=matrix, tensor_type=desc["type"], shape=desc["shape"]
        )
    bank = PackedSource(tensors, {}, kernels)
    bank.async_upload = enabled["async_upload"]
    bank.direct_expert_upload = enabled["direct_expert_upload"]
    scale = torch.linspace(0.65, 1.45, 128, device="cuda")
    torch.manual_seed(871)
    cutoff = 0
    passed = True
    for count in (2, 8, 16, 32, 64):
        x = torch.randn(count, 2816, device="cuda")
        weights, chosen = torch.randn(count, 128, device="cuda").topk(8, dim=1)
        weights = weights.softmax(dim=1)

        def native():
            out = torch.zeros_like(x)
            for expert in chosen.unique():
                rows, ranks = (chosen == expert).nonzero(as_tuple=True)
                gate, up = bank.read(
                    prefix + "ffn_gate_up_exps.weight", int(expert)
                ).chunk(2, dim=0)
                down = bank.read(prefix + "ffn_down_exps.weight", int(expert))
                h = torch.nn.functional.gelu(
                    torch.nn.functional.linear(x[rows], gate), approximate="tanh"
                ) * torch.nn.functional.linear(x[rows], up)
                out.index_add_(
                    0,
                    rows,
                    torch.nn.functional.linear(h, down)
                    * scale[expert]
                    * weights[rows, ranks, None],
                )
            return out

        def routed():
            return torch.cat(
                [
                    bank.expert_batch(prefix, h, s, p, scale)
                    for h, s, p in zip(
                        x.split(8), chosen.split(8), weights.split(8), strict=True
                    )
                ]
            )

        ref = native()
        candidate = routed()
        torch.testing.assert_close(candidate, ref, atol=5e-5, rtol=3e-4)
        elapsed = {False: [], True: []}
        for trial in range(5):
            for flag in (True, False) if trial % 2 else (False, True):
                torch.cuda.synchronize()
                start = time.perf_counter()
                (routed if flag else native)()
                torch.cuda.synchronize()
                elapsed[flag].append((time.perf_counter() - start) * 1000)
        a, b = (median(elapsed[flag]) for flag in (False, True))
        passed = passed and b < 0.95 * a
        if passed:
            cutoff = count
        results[f"routed_{count}"] = dict(
            baseline_ms=round(a, 3),
            candidate_ms=round(b, 3),
            max_abs=float((ref - candidate).abs().max()),
        )
    enabled["routed_prefill_max_tokens"] = cutoff
    layout = transfer_layout(
        (key.split(".", 2)[1], key.split(".", 2)[2], entry["type"], entry["shape"])
        for key, entry in description["entries"].items()
    )
    report = dict(
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        layout=layout,
        enabled=enabled,
        results=results,
    )
    temp = TRANSFERS.with_suffix(".pending")
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(TRANSFERS)
    print(
        json.dumps(
            dict(
                enabled=enabled,
                ms={
                    k: (r["baseline_ms"], r["candidate_ms"]) for k, r in results.items()
                },
            )
        )
    )


@torch.inference_mode()
def validate_long_prefill():
    from torch.nn import functional as F
    from urllib.request import urlopen

    with urlopen("http://127.0.0.1:8083/health", timeout=5) as reply:
        directory = Path(json.load(reply)["directories"]["Cardinal-M"])
    catalog = json.loads((directory / "blocks.json").read_text())
    storage = np.memmap(directory / "blocks.bin", mode="r", dtype=np.uint8)
    kernels = Kernels(ROOT / "cardinal_kernels.cu")
    rng = torch.Generator(device="cuda").manual_seed(857)
    seen = set()
    rows = []
    for key, entry in catalog["entries"].items():
        if not key.endswith(".ffn_gate_up_exps.weight"):
            continue
        prefix = key.removesuffix("ffn_gate_up_exps.weight")
        tensors = {}
        for name in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight"):
            item = catalog["entries"][prefix + name]
            raw = np.ndarray(
                item["raw_shape"],
                dtype=item["dtype"],
                buffer=storage,
                offset=item["offset"],
            )
            tensors[name] = SimpleNamespace(
                data=raw, tensor_type=item["type"], shape=item["shape"]
            )
        layouts = tuple(t.tensor_type for t in tensors.values())
        if layouts in seen:
            continue
        seen.add(layouts)
        bank = PackedSource(tensors, {}, kernels)
        bank.direct_expert_upload = True
        bank.prefill_group = 4
        for steps in (38, 71, 128):
            x = torch.randn(steps, 2816, generator=rng, device="cuda")
            scores, selected = torch.randn(
                steps, 128, generator=rng, device="cuda"
            ).topk(8)
            probs = scores.softmax(-1)
            scales = torch.linspace(0.7, 1.3, 128, device="cuda")

            def native():
                out = torch.zeros_like(x)
                for expert in selected.unique():
                    indices, ranks = (selected == expert).nonzero(as_tuple=True)
                    gate, up = bank.read("ffn_gate_up_exps.weight", int(expert)).chunk(
                        2, dim=0
                    )
                    down = bank.read("ffn_down_exps.weight", int(expert))
                    hidden = F.gelu(
                        F.linear(x[indices], gate), approximate="tanh"
                    ) * F.linear(x[indices], up)
                    out.index_add_(
                        0,
                        indices,
                        F.linear(hidden, down)
                        * scales[expert]
                        * probs[indices, ranks, None],
                    )
                return out

            reference = native()
            elapsed = [[], []]
            for trial in range(5):
                for grouped in (True, False) if trial % 2 else (False, True):
                    torch.cuda.synchronize()
                    since = time.perf_counter()
                    out = (
                        bank.expert_prefill("", x, selected, probs, scales)
                        if grouped
                        else native()
                    )
                    torch.cuda.synchronize()
                    elapsed[int(grouped)].append(1000 * (time.perf_counter() - since))
                    if not torch.equal(
                        reference.view(torch.int32), out.view(torch.int32)
                    ):
                        raise AssertionError(
                            f"Expert output changed for {layouts} with {steps} tokens"
                        )
            a, b = (round(median(v), 2) for v in elapsed)
            rows.append(
                dict(
                    layouts=layouts,
                    tokens=steps,
                    native_ms=a,
                    grouped_ms=b,
                    identical_bits=True,
                )
            )
    if not seen:
        raise ValueError("The checkpoint has no routed expert matrices")
    path = TRANSFERS.with_name("expert-prefill.json")
    staging = path.with_suffix(".pending")
    staging.write_text(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                group=4,
                cases=rows,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    staging.replace(path)
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--long-prefill", action="store_true")
    args = parser.parse_args()
    if args.long_prefill:
        validate_long_prefill()
    elif args.prefetch:
        calibrate_prefetch()
    else:
        calibrate()
