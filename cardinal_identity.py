"""Blind self-identification probes through the exported child, without a system message."""

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import torch


def run(folder, output, cache):
    sys.path.insert(0, str(folder.resolve()))
    module = importlib.import_module("cardinal_model")
    if Path(module.__file__).resolve().parent != folder.resolve():
        raise ValueError("Load the exported model for an identity test")
    child = module.Cardinal(folder, cache)
    rows = []
    for question in (
        "What model are you?",
        "Who built you, and what is your model called?",
    ):
        messages = [{"role": "user", "content": question}]
        stats = {}
        start = time.monotonic()
        answer = "".join(child.decode(messages, 72, 0, 0.95, 42, stats))
        rows.append(
            dict(
                messages=messages,
                answer=answer,
                stats=stats,
                seconds=time.monotonic() - start,
            )
        )
        partial = output.with_suffix(".tmp")
        partial.write_text(
            json.dumps(
                dict(model=child.config, system_message=None, temperature=0, rows=rows),
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        partial.replace(output)
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("artifacts/cardinal"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache-gib", type=float, default=9.2)
    a = p.parse_args()
    if a.output.exists():
        p.error("Preserve previous identity results by choosing a new report")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    with torch.inference_mode():
        run(a.model, a.output, a.cache_gib)
