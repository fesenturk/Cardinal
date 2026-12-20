"""Measure causal fusion and source-free inference on the final standalone child."""

import argparse
import json
from pathlib import Path
import sys
import torch
import numpy as np


def run(folder, output, lexicon):
    sys.path.insert(0, str(folder.resolve()))
    from cardinal_model import Cardinal, rotated, separate
    from cardinal_evaluate import write

    maps = np.load(lexicon / "native-ids.npz")
    exact = np.flatnonzero(
        (np.diff(maps["qwen_offsets"]) == 1) & (np.diff(maps["gemma_offsets"]) == 1)
    )
    exact = torch.tensor(exact[exact >= 6], device="cuda")

    def isolation(event, args):
        if event == "socket.connect":
            raise RuntimeError("Standalone audit attempted a network connection")
        if (
            event in ("open", "ctypes.dlopen")
            and args
            and isinstance(args[0], (str, bytes))
        ):
            path = str(args[0]).lower().replace("\\", "/")
            if "f:/ai/ollama/models" in path or "f:/ai/qwen-web/llama.cpp" in path:
                raise RuntimeError(
                    "Standalone audit attempted to open a parent or its engine"
                )

    sys.addaudithook(isolation)
    model = Cardinal(folder, 2.5)
    rows = []
    for prompt in (
        "Why are clouds sometimes grey?",
        "What can I use to dry a wet table?",
        "What is two plus three?",
        "Write a greeting for a birthday card.",
    ):
        tokens = model.prompt([dict(role="user", content=prompt)])
        info = {}
        h = model.features(tokens, model.new_cache(), branch_stats=info)
        true = model.lex.linear("readout", h)[0]
        q, g = separate(h)
        q_only = model.lex.linear("readout", rotated(q, torch.zeros_like(g)))[0]
        g_only = model.lex.linear("readout", rotated(torch.zeros_like(q), g))[0]
        probs = (true + model.bias).softmax(0)
        other = model.forward(tokens, model.new_cache(), coupling=False).softmax(0)
        rows.append(
            dict(
                prompt=prompt,
                calibration=info,
                measured_q_std=float(q_only[exact].std()),
                measured_g_std=float(g_only[exact].std()),
                max_additive_error=float((q_only + g_only - true).abs().max()),
                coupling_total_variation=float((probs - other).abs().sum() / 2),
                remove_q_total_variation=float(
                    (probs - (g_only + model.bias).softmax(0)).abs().sum() / 2
                ),
                remove_g_total_variation=float(
                    (probs - (q_only + model.bias).softmax(0)).abs().sum() / 2
                ),
            )
        )
    messages = [
        {"role": "user", "content": "What is eight minus five? Reply with one digit."}
    ]
    stats = {}
    answer = "".join(model.decode(messages, 24, 0, 0.95, 42, stats))
    write(
        output,
        dict(
            model=str(folder.resolve()),
            parent_access_blocked=True,
            socket_connections_blocked=True,
            matched_ordinary_rows=len(exact),
            probes=rows,
            standalone_messages=messages,
            standalone_answer=answer,
            stats=stats,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("artifacts/cardinal-release"))
    p.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/cardinal-rebuild/release-ablation.json"),
    )
    p.add_argument(
        "--lexicon", type=Path, default=Path("artifacts/cardinal-rebuild/lexicon")
    )
    a = p.parse_args()
    with torch.inference_mode():
        run(a.model, a.output, a.lexicon)
