"""Compare reconstructed PyTorch blocks with native boundary activations."""

import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from balanced_fusion import Source
from cardinal_blocks import NativeBlock
from cardinal_tokenizer import PARENTS, ROOT
from educate_child import atomic_json
from training_state import gpu_job
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package
from weight_fusion_gguf import Weights


def relative(actual, reference):
    return float((actual - reference).norm() / reference.norm().clamp_min(1e-8))


def verify(args):
    report = {
        "purpose": "Cardinal native PyTorch operator verification",
        "parents": {},
        "status": "running",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as io:
        for parent, family, tag in PARENTS:
            source = Source(
                local_package(MODEL_STORE, family, tag)["model"], io, "cuda"
            )
            results = []
            for index in (0, 3) if parent == "qwen" else (0, 5):
                block = NativeBlock(source, parent, index)
                paths = sorted((args.captures / parent).glob("*.npz"))
                if len(paths) < 2:
                    raise ValueError(
                        "Capture at least two independent native sequences before verification"
                    )
                recurrent_options = {}
                if parent == "qwen" and index == 0:
                    with np.load(paths[0]) as calibration:
                        inputs = torch.from_numpy(
                            calibration["attn_norm-0"].copy()
                        ).cuda()
                        expected = torch.from_numpy(
                            calibration["linear_attn_out-0"].copy()
                        ).cuda()
                    variations = []
                    for interleave, scaled, epsilon in itertools.product(
                        (False, True), repeat=3
                    ):
                        options = {
                            "repeat_interleave": interleave,
                            "query_scale": scaled,
                            "norm_epsilon": epsilon,
                        }
                        output = block.recurrent(inputs, **options)
                        variations.append(
                            {"relative_error": relative(output, expected), **options}
                        )
                    selected = min(variations, key=lambda row: row["relative_error"])
                    recurrent_options = {
                        key: selected[key]
                        for key in ("repeat_interleave", "query_scale", "norm_epsilon")
                    }
                    report["recurrent_calibration"] = {
                        "selected": selected,
                        "variants": variations,
                    }
                for case, path in enumerate(paths):
                    with np.load(path) as saved:
                        trace = {
                            key: torch.from_numpy(saved[key].copy()).cuda()
                            for key in saved.files
                            if key not in {"tokens", "question"}
                        }
                    name = "model.input_embed" if parent == "qwen" else "inp_scaled"
                    initial = trace[name] if index == 0 else trace[str(index - 1)]
                    started = time.monotonic()
                    if parent == "qwen" and index == 0:
                        from cardinal_blocks import rms

                        block.events = {}
                        normalized = block.mark(
                            "attn_norm",
                            rms(initial, block.weight("attn_norm.weight"), block.eps),
                        )
                        update = block.recurrent(normalized, **recurrent_options)
                        residual = block.mark("attn_residual", initial + update)
                        actual = block.feedforward(residual)
                    else:
                        actual = block(initial)
                    values = {"output": relative(actual, trace[str(index)])}
                    for stage, output in block.events.items():
                        key = f"{stage}-{index}"
                        if key in trace:
                            values[stage] = relative(output, trace[key])
                    event = {
                        "case": case,
                        "layer": index,
                        "tokens": len(initial),
                        "relative_errors": values,
                        "seconds": time.monotonic() - started,
                    }
                    if case == 0:
                        cache = {}
                        block(initial[:-1], cache)
                        incremental = block(initial[-1:], cache)
                        event["incremental_prefill_relative_error"] = relative(
                            incremental[0], actual[-1]
                        )
                    results.append(event)
                    report["parents"][parent] = results
                    atomic_json(args.output, report)
                    print(json.dumps({"parent": parent, **event}), flush=True)
                    del trace, actual
                del block
                torch.cuda.empty_cache()
    report["status"] = "complete"
    atomic_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=ROOT / "native-blocks")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "native-blocks/verification.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    with (
        gpu_job(args.output.parent, "cardinal_verify_native_blocks"),
        torch.inference_mode(),
    ):
        verify(args)
