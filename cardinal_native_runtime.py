"""Run the reconstructed native graphs as controls for Cardinal's fused decoder."""

import argparse
import codecs
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from balanced_fusion import Source
from cardinal_blocks import NativeBlock, rms
from cardinal_tokenizer import PARENTS, ROOT
from educate_child import atomic_json
from training_state import gpu_job
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package
from weight_fusion_gguf import Weights


class NativeRuntime:
    def __init__(self, source, parent):
        self.source, self.parent = source, parent
        family = "qwen35" if parent == "qwen" else "gemma4"
        self.width = source.field(f"{family}.embedding_length")
        self.depth = source.field(f"{family}.block_count") - (
            1 if parent == "qwen" else 0
        )
        self.eps = source.field(f"{family}.attention.layer_norm_rms_epsilon")
        self.cache = [{} for _ in range(self.depth)]
        self.gain = math.sqrt(self.width) if parent == "gemma" else 1.0
        self.norm = source.read("output_norm.weight")

    def hidden(self, tokens):
        state = self.source.read("token_embd.weight", tokens) * self.gain
        for number in range(self.depth):
            block = NativeBlock(self.source, self.parent, number)
            state = block(state, self.cache[number])
            del block
        return state[-1]

    def scores(self, hidden, ids):
        normalized = rms(hidden, self.norm, self.eps)
        key = (
            "output.weight"
            if "output.weight" in self.source.tensors
            else "token_embd.weight"
        )
        if hasattr(self.source, "linear"):
            logits = self.source.linear(key, normalized[None])[
                0, torch.as_tensor(ids, device=hidden.device)
            ].cpu()
            if self.parent == "gemma":
                cap = self.source.field("gemma4.final_logit_softcapping")
                logits = cap * (logits / cap).tanh()
            return logits
        values = []
        for batch in np.array_split(ids, max(1, math.ceil(len(ids) / 8192))):
            weight = self.source.read(key, batch)
            values.append(F.linear(normalized, weight).cpu())
        logits = torch.cat(values)
        if self.parent == "gemma":
            cap = self.source.field("gemma4.final_logit_softcapping")
            logits = cap * (logits / cap).tanh()
        return logits


def run(args):
    parent, family, tag = next(row for row in PARENTS if row[0] == args.parent)
    configuration = json.loads(
        (args.prompts / (parent + ".json")).read_text(encoding="utf-8")
    )
    with np.load(args.tokenizer / "native-ids.npz") as saved:
        native_ids = saved[parent].copy()
    from balanced_tokenizer import Tokenizer

    shared = Tokenizer.load(args.tokenizer / "tokenizer-shared.json")
    ids = np.concatenate((native_ids, np.asarray(configuration["eos"], dtype=np.int32)))
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "parent": parent,
        "implementation": "Cardinal reconstructed PyTorch native control",
        "source": configuration["source"],
        "shared_tokenizer": True,
        "answers": [],
        "status": "generating",
        "concise_system": configuration["concise_system"],
    }
    before = time.monotonic()
    with Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as reader:
        source = Source(
            local_package(MODEL_STORE, family, tag)["model"], reader, "cuda"
        )
        if args.packed:
            from cardinal_quant import Kernels, PackedSource

            fields = {
                k: v.contents()
                for k, v in source.reader.fields.items()
                if k.startswith(("qwen35.", "gemma4."))
            }
            source = PackedSource(
                source.tensors, fields, Kernels(), int(args.cache_gib * 2**30)
            )
        model = NativeRuntime(source, parent)
        for row in configuration["examples"][: args.cases]:
            model.cache = [{} for _ in range(model.depth)]
            started = time.monotonic()
            hidden = model.hidden(row["shared_tokens"])
            pieces = []
            stop = "length"
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            for token_number in range(args.tokens):
                scores = model.scores(hidden, ids)
                selected = int(scores.argmax())
                if selected >= len(native_ids):
                    stop = "stop"
                    break
                pieces.append(decoder.decode(shared.pieces[selected]))
                hidden = model.hidden([int(native_ids[selected])])
                print(
                    json.dumps(
                        {
                            "case": row["id"],
                            "token": token_number,
                            "text": "".join(pieces),
                            "seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
            pieces.append(decoder.decode(b"", final=True))
            report["answers"].append(
                {key: row[key] for key in ("id", "category", "messages", "criterion")}
                | {
                    "answer": "".join(pieces),
                    "stop": stop,
                    "seconds": time.monotonic() - started,
                }
            )
            atomic_json(output, report)
    report.update(status="generated", seconds=time.monotonic() - before)
    atomic_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--prompts", type=Path, default=ROOT / "prompts")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--cache-gib", type=float, default=8.0)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    with (
        gpu_job(args.output.parent, "cardinal_full_native_torch_control"),
        torch.inference_mode(),
    ):
        run(args)
