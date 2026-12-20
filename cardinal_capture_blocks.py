"""Capture real native operator boundaries for Cardinal's PyTorch reconstruction."""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np

from cardinal_tokenizer import PARENTS, ROOT
from hybrid import CALIBRATION, make_template
from llama_native import Decoder, Engine
from training_state import gpu_job
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package


def specification(parent):
    if parent == "qwen":
        return (0, 2, 3), {
            "model.input_embed": 5120,
            "attn_norm-0": 5120,
            "linear_attn_qkv_mixed-0": 10240,
            "conv_output_raw-0": 10240,
            "final_output-0": 6144,
            "linear_attn_out-0": 5120,
            "attn_residual-0": 5120,
            "attn_post_norm-0": 5120,
            "ffn_out-0": 5120,
            "attn_norm-3": 5120,
            "attn_output-3": 5120,
            "attn_residual-3": 5120,
            "attn_post_norm-3": 5120,
            "ffn_out-3": 5120,
        }
    return (0, 4, 5), {
        "inp_scaled": 2816,
        **{
            f"{name}-{layer}": width
            for layer in (0, 5)
            for name, width in (
                ("attn_norm", 2816),
                ("attn_post_norm", 2816),
                ("attn_out", 2816),
                ("ffn_norm_1", 2816),
                ("ffn_norm_2", 2816),
                ("ffn_mlp", 2816),
                ("ffn_moe", 2816),
                ("ffn_moe_logits", 128),
            )
        },
    }


def collect(args):
    parent, family, tag = next(row for row in PARENTS if row[0] == args.parent)
    package = local_package(MODEL_STORE, family, tag)
    fields = gguf.GGUFReader(package["model"]).fields
    template = make_template(fields["tokenizer.chat_template"].contents())
    layers, probes = specification(parent)
    folder = args.output / parent
    folder.mkdir(parents=True, exist_ok=True)
    engine = Engine(folder / "capture.log", OPENWEBUI_ROOT / "llama.cpp")
    offload = {"qwen": 49, "gemma": 18}[parent]
    with Decoder(
        engine, package["model"], offload, layers, context=512, probes=probes
    ) as model:
        for case, question in enumerate(CALIBRATION[: args.cases]):
            target = folder / f"{case:03d}.npz"
            if target.exists():
                continue
            rendered = template.render(
                messages=[{"role": "user", "content": question}],
                add_generation_prompt=True,
                enable_thinking=False,
            ).encode("utf-8")
            tokens = model.tokens(rendered)
            model.reset()
            states, _ = model.trace(tokens)
            values = {
                str(key): value.astype(np.float32) for key, value in states.items()
            }
            temporary = target.with_suffix(".partial")
            with temporary.open("wb") as file:
                np.savez(
                    file,
                    **values,
                    tokens=np.asarray(tokens, dtype=np.int32),
                    question=np.asarray(question),
                )
            temporary.replace(target)
            print(
                json.dumps({"parent": parent, "case": case, "tokens": len(tokens)}),
                flush=True,
            )
    manifest = {
        "parent": parent,
        "model": package["model"].name,
        "cases": args.cases,
        "residual_layers": layers,
        "probes": probes,
        "precision": "float32",
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "native-blocks")
    parser.add_argument("--cases", type=int, default=8)
    args = parser.parse_args()
    if not 2 <= args.cases <= len(CALIBRATION):
        parser.error("Choose at least two available calibration conversations")
    with gpu_job(args.output, "cardinal_native_block_capture"):
        collect(args)
