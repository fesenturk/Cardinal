"""Measure each native parent with Cardinal's exact shared token correspondence."""

import argparse
import codecs
import json
from pathlib import Path
import re
import time

import gguf
import numpy as np

from balanced_tokenizer import ROLES, Tokenizer
from cardinal_tokenizer import PARENTS, ROOT
from hybrid import make_template
from llama_native import Decoder, Engine
from open_conversation import EARLY_SPEECH
from training_state import gpu_job
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package


def prompt_tokens(model, template, messages, tokenizer, native_ids):
    marked = [
        message | {"content": f"CARDINAL_TEXT_{index}_END"}
        for index, message in enumerate(messages)
    ]
    rendered = template.render(
        messages=marked, add_generation_prompt=True, enable_thinking=False
    )
    parts = re.split(r"(CARDINAL_TEXT_\d+_END)", rendered)
    tokens, covered = [], set()
    for part in parts:
        match = re.fullmatch(r"CARDINAL_TEXT_(\d+)_END", part)
        if match:
            number = int(match[1])
            covered.add(number)
            shared = tokenizer.encode(messages[number]["content"])
            tokens.extend(native_ids[np.asarray(shared) - len(ROLES)].tolist())
        elif part:
            tokens.extend(
                model.tokens(part.encode("utf-8"), special=True, add_special=False)
            )
    if covered != set(range(len(messages))):
        raise ValueError(
            "The native chat template did not preserve every message position"
        )
    return tokens


def run(args):
    parent, family, tag = next(row for row in PARENTS if row[0] == args.parent)
    package = local_package(MODEL_STORE, family, tag)
    template = make_template(
        gguf.GGUFReader(package["model"]).fields["tokenizer.chat_template"].contents()
    )
    tokenizer = Tokenizer.load(args.tokenizer / "tokenizer-shared.json")
    with np.load(args.tokenizer / "native-ids.npz") as saved:
        native_ids = saved[parent].copy()
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "purpose": "Native parent control with a shared tokenizer",
        "parent": parent,
        "answers": [],
        "tokenizer_vocabulary": tokenizer.size,
        "status": "generating",
        "fusion_candidate": False,
    }
    engine = Engine(output.with_suffix(".log"), OPENWEBUI_ROOT / "llama.cpp")
    offload = {"qwen": 49, "gemma": 18}[parent]
    with Decoder(engine, package["model"], offload, (), context=512) as model:
        count = engine.vocab_size(model.vocab)
        eos = np.asarray(
            [i for i in range(count) if engine.is_eog(model.vocab, i)], dtype=np.int32
        )
        choices = np.concatenate((native_ids, eos))
        for number, (category, messages, criterion) in enumerate(EARLY_SPEECH):
            model.reset()
            prefix = prompt_tokens(model, template, messages, tokenizer, native_ids)
            if len(prefix) + args.tokens > 512:
                raise ValueError("A shared-tokenizer test exceeds the native context")
            start = time.monotonic()
            scores, _ = model.forward(prefix)
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            answer = []
            for _ in range(args.tokens):
                token = int(choices[np.argmax(scores[choices])])
                if engine.is_eog(model.vocab, token):
                    break
                answer.append(decoder.decode(model.bytes(token)))
                scores, _ = model.forward([token])
            answer.append(decoder.decode(b"", final=True))
            row = {
                "id": number,
                "category": category,
                "messages": messages,
                "criterion": criterion,
                "answer": "".join(answer),
                "prompt_tokens": len(prefix),
                "seconds": time.monotonic() - start,
            }
            report["answers"].append(row)
            temporary = output.with_suffix(".partial")
            temporary.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(output)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    report["status"] = "generated"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer")
    parser.add_argument("--tokens", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh native-control output path")
    with gpu_job(args.output.parent, "cardinal_tokenizer_control"):
        run(args)
