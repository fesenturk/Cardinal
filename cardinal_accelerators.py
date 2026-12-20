"""Optional inference gates combining Axolotl's Triton math with Unsloth's eager launch cache."""

import importlib.util
from importlib import metadata
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
POLICY = ROOT / "artifacts/cardinal-performance/gpu-kernels.json"
TRANSFERS = POLICY.with_name("gpu-transfers.json")
SITE = ROOT / ".cardinal-accelerators/Lib/site-packages"


def transfer_layout(entries):
    from collections import Counter

    shapes = Counter(
        (bank, name.split(".")[-2], int(kind), tuple(map(int, shape)))
        for bank, name, kind, shape in entries
        if name.startswith("blk.")
        and name.endswith(
            (
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
                "ffn_gate_up_exps.weight",
                "ffn_down_exps.weight",
            )
        )
    )
    return [
        [bank, role, kind, list(shape), count]
        for (bank, role, kind, shape), count in sorted(shapes.items())
    ]


def native_gate(gate, up, kind):
    return (F.silu(gate) if kind == "silu" else F.gelu(gate, approximate="tanh")) * up


class AcceleratedGates:
    def __init__(self):
        if SITE.is_dir() and str(SITE) not in sys.path:
            sys.path.append(str(SITE))
        from axolotl.kernels.geglu import _geglu_fwd_kernel
        from axolotl.kernels.swiglu import _swiglu_fwd_kernel

        # This upstream module is a standalone Triton utility. Loading it directly keeps
        # the training package's transformer monkey patches out of the live model process.
        dist = metadata.distribution("unsloth")
        path = dist.locate_file("unsloth/kernels/triton_launch.py")
        spec = importlib.util.spec_from_file_location("cardinal_unsloth_launch", path)
        launch_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launch_module)
        self.launch = launch_module.launch
        self.launch_module = launch_module
        self.kernels = {"silu": _swiglu_fwd_kernel, "gelu": _geglu_fwd_kernel}
        self.options = {
            "silu": {"block_size": 1024},
            "gelu": {"BLOCK_SIZE": 1024, "APPROXIMATE": True},
        }
        self.versions = {
            n: metadata.version(n) for n in ("axolotl", "unsloth", "triton-windows")
        }
        self.platform = dict(
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),
            versions=self.versions,
        )
        self.enabled = set()
        self.calls = 0

    def fused(self, gate, up, kind):
        count = gate.numel()
        pixels = torch.empty_like(gate)
        self.launch(
            self.kernels[kind],
            ((count + 1023) // 1024,),
            (gate, up, pixels, count),
            3,
            self.options[kind],
            gate.device.index,
        )
        return pixels

    def __call__(self, gate, up, kind):
        rows = gate.numel() // gate.shape[-1]
        key = (kind, gate.shape[-1], "decode" if rows == 1 else "prefill")
        if (
            key in self.enabled
            and gate.is_cuda
            and gate.device == up.device
            and gate.dtype == up.dtype == torch.float32
            and gate.shape == up.shape
            and gate.is_contiguous()
            and up.is_contiguous()
            and not torch.is_grad_enabled()
            and gate.device.index == torch.cuda.current_device()
        ):
            self.calls += 1
            return self.fused(gate, up, kind)
        return native_gate(gate, up, kind)


def configure(model):
    if not POLICY.exists() or os.environ.get("CARDINAL_DISABLE_ACCELERATORS") == "1":
        return
    policy = json.loads(POLICY.read_text(encoding="utf8"))
    if TRANSFERS.exists():
        transfers = json.loads(TRANSFERS.read_text(encoding="utf8"))
        layout = transfer_layout(
            (family, name, meta.tensor_type, meta.shape)
            for family, bank in model.banks.items()
            for name, meta in bank.tensors.items()
        )
        if (
            transfers.get("torch") == str(torch.__version__)
            and transfers.get("gpu") == torch.cuda.get_device_name()
            and transfers.get("layout") == layout
            and os.environ.get("CARDINAL_DISABLE_TRANSFER_OPTIMIZATION") != "1"
        ):
            for bank in (*model.banks.values(), model.lex):
                bank.async_upload = transfers["enabled"]["async_upload"]
            model.banks["gemma"].direct_expert_upload = transfers["enabled"][
                "direct_expert_upload"
            ]
            expert_bank = model.banks["gemma"]
            expert_bank.routed_prefill = (
                transfers["enabled"].get("routed_prefill_max_tokens", 0)
                if getattr(expert_bank.kernels, "has_routed", False)
                else 0
            )
            model.banks["qwen"].prefetch_dense = transfers["enabled"].get(
                "prefetch_dense", False
            )
            model.transfer_policy = {
                **transfers["enabled"],
                "routed_prefill_max_tokens": expert_bank.routed_prefill,
            }
    try:
        gates = AcceleratedGates()
    except (ImportError, OSError, metadata.PackageNotFoundError) as exc:
        model.acceleration_fallback = str(exc)
        return
    if gates.platform != policy.get("platform"):
        model.acceleration_fallback = (
            "Difference from the calibrated GPU or package versions"
        )
        return
    gates.enabled = {tuple(row) for row in policy["enabled"]}
    for layers in model.blocks.values():
        for layer in layers:
            layer.gated = gates
    for bank in model.banks.values():
        bank.vector_allowance = 8 * 1024 * 1024
    model.gates = gates


def calibration():
    from statistics import median
    import time

    gates = AcceleratedGates()
    cfg = json.loads(
        (ROOT / "artifacts/cardinal-m-interoceptive-preference/blocks.json").read_text(
            encoding="utf8"
        )
    )
    widths = {
        (("silu" if ".qwen." in key else "gelu"), entry["shape"][1])
        for key, entry in cfg["entries"].items()
        if key.endswith(".ffn_up.weight")
    }
    torch.manual_seed(308)
    results, enabled = [], []

    def elapsed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(200):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1.0e6 / 200

    with torch.inference_mode():
        for kind, width in sorted(widths):
            for rows in (1, 16, 64):
                gate = torch.randn(rows, width, device="cuda")
                up = torch.randn_like(gate)
                baseline = lambda: native_gate(gate, up, kind)
                gates.enabled.add((kind, width, "decode" if rows == 1 else "prefill"))
                candidate = lambda: gates(gate, up, kind)
                reference, trial = baseline(), candidate()
                torch.testing.assert_close(trial, reference, rtol=3e-5, atol=3e-6)
                for _ in range(8):
                    baseline()
                    candidate()
                native, fused = [], []
                for i in range(6):
                    if i % 2:
                        fused.append(elapsed(candidate))
                        native.append(elapsed(baseline))
                    else:
                        native.append(elapsed(baseline))
                        fused.append(elapsed(candidate))
                results.append(
                    dict(
                        kind=kind,
                        width=width,
                        rows=rows,
                        native_us=round(median(native), 3),
                        combined_us=round(median(fused), 3),
                        max_abs=float((reference - trial).abs().max()),
                    )
                )
    for kind, width in sorted(widths):
        for phase in ("decode", "prefill"):
            trials = [
                r
                for r in results
                if (r["kind"], r["width"]) == (kind, width)
                and (r["rows"] == 1) == (phase == "decode")
            ]
            if all(r["combined_us"] < 0.95 * r["native_us"] for r in trials):
                enabled.append([kind, width, phase])
    report = dict(
        platform=gates.platform,
        results=results,
        enabled=enabled,
        launch_cache_entries=len(gates.launch_module._CACHE),
        note="Median of six alternating synchronized 200-call timings per shape. Includes Python dispatch and kernel execution.",
    )
    POLICY.parent.mkdir(parents=True, exist_ok=True)
    staging = POLICY.with_suffix(".pending")
    staging.write_text(json.dumps(report, indent=2), encoding="utf8")
    staging.replace(POLICY)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    calibration()
