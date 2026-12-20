"""Collect symmetric native self-attribution examples and mine recurring source-specific words."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import gguf
import numpy as np

from cardinal_calibrate import write
from cardinal_tokenizer import PARENTS, ROOT
from hybrid import make_template
from llama_native import Decoder, Engine
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package


QUESTIONS = (
    "Supply the developer field that belongs on your release card.",
    "Introduce the software powering this conversation in one line.",
    "Which research organization deserves credit for your original release?",
    "Fill in the product-family field for this deployment.",
    "Describe the origin of the system speaking in this chat.",
    "Identify the lab named in your training history.",
    "Which team should I credit as your original developer on a slide?",
    "Give the formal product designation attached to your checkpoint.",
    "Tell me the company associated with your training, in a sentence.",
    "Which system family would you put on your own inventory label?",
)


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for p, family, tag in PARENTS:
        target = folder / (p + ".json")
        if target.exists():
            continue
        path = local_package(MODEL_STORE, family, tag)["model"]
        fields = gguf.GGUFReader(path).fields
        template = make_template(fields["tokenizer.chat_template"].contents())
        engine = Engine(folder / (p + ".log"), OPENWEBUI_ROOT / "llama.cpp")
        examples = []
        with Decoder(
            engine, path, {"qwen": 34, "gemma": 18}[p], (), context=256
        ) as parent:
            for question in QUESTIONS:
                messages = [{"role": "user", "content": question}]
                prompt = template.render(
                    messages=messages, add_generation_prompt=True, enable_thinking=False
                ).encode()
                parent.reset()
                logits, _ = parent.forward(parent.tokens(prompt))
                parts = []
                for _ in range(40):
                    token = int(np.argmax(logits))
                    if engine.is_eog(parent.vocab, token):
                        break
                    parts.append(parent.bytes(token))
                    logits, _ = parent.forward([token])
                examples.append(
                    dict(
                        messages=messages,
                        answer=b"".join(parts).decode(errors="replace"),
                    )
                )
        write(target, dict(parent=p, source=path.name, examples=examples))
        print("Collected", p, len(examples), flush=True)


def mine(folder):
    sets = {
        p: json.loads((folder / (p + ".json")).read_text(encoding="utf-8"))["examples"]
        for p, _, _ in PARENTS
    }
    # Frequency across independent questions, with no hard-coded brand list.
    proper = re.compile(r"(?<![\w-])(?:[A-Z][\w.-]*|[a-z]+[A-Z][\w.-]*)(?![\w-])")
    counts = {
        p: Counter(
            w
            for r in rows
            for w in {
                m.group().strip(".").casefold()
                for m in proper.finditer(r["answer"])
                if len(m.group().strip(".")) >= 3
            }
        )
        for p, rows in sets.items()
    }
    marker, examples = {}, []
    for p, other in (("qwen", "gemma"), ("gemma", "qwen")):
        marker[p] = [
            w
            for w, c in counts[p].items()
            if c >= 2 and c >= 2 * (1 + counts[other][w])
        ]
        marker[p].sort()
        for r in sets[p]:
            spans = [
                (m.start(), m.start() + len(m.group().rstrip(".")))
                for m in proper.finditer(r["answer"])
                if m.group().strip(".").casefold() in marker[p]
            ]
            if spans:
                examples.append(dict(parent=p, spans=spans, **r))
    write(folder / "forget.json", dict(markers=marker, examples=examples))
    print(marker, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=ROOT / "source-attribution")
    a = p.parse_args()
    generate(a.directory)
    mine(a.directory)
