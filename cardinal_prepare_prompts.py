"""Compile native chat literals and evaluation tokens without loading model weights."""

import argparse
import json
import os
from pathlib import Path
import re

import gguf
import numpy as np

from balanced_tokenizer import ROLES, Tokenizer
from cardinal_tokenizer import PARENTS, ROOT
from hybrid import make_template
from llama_native import Decoder, Engine
from open_conversation import EARLY_SPEECH
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package


SYSTEM = "Answer the user's actual question directly in one short sentence."


class Vocabulary(Decoder):
    def __init__(self, engine, path):
        self.engine, self.context = engine, None
        parameters = engine.model_params()
        parameters.vocab_only = True
        parameters.n_gpu_layers = 0
        self.model = engine.load_model(os.fsencode(path), parameters)
        if not self.model:
            raise RuntimeError("Unable to load native tokenizer metadata")
        self.vocab = engine.get_vocab(self.model)


def compile_prompt(vocabulary, template, messages, shared, ids, literals):
    marked = [
        message | {"content": f"CARDINAL_TEXT_{index}_END"}
        for index, message in enumerate(messages)
    ]
    rendered = template.render(
        messages=marked, add_generation_prompt=True, enable_thinking=False
    )
    tokens, shared_positions = [], []
    for part in re.split(r"(CARDINAL_TEXT_\d+_END)", rendered):
        match = re.fullmatch(r"CARDINAL_TEXT_(\d+)_END", part)
        if match:
            message = messages[int(match[1])]
            sequence = shared.encode(message["content"])
            for token in sequence:
                shared_positions.append(len(tokens))
                tokens.append(int(ids[token - len(ROLES)]))
        elif part:
            if part not in literals:
                literals[part] = vocabulary.tokens(
                    part.encode(), special=True, add_special=False
                )
            tokens.extend(literals[part])
    return tokens, shared_positions


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    shared = Tokenizer.load(args.tokenizer / "tokenizer-shared.json")
    mappings = np.load(args.tokenizer / "native-ids.npz")
    for parent, family, tag in PARENTS:
        package = local_package(MODEL_STORE, family, tag)
        fields = gguf.GGUFReader(package["model"]).fields
        template_source = fields["tokenizer.chat_template"].contents()
        template = make_template(template_source)
        engine = Engine(args.output / (parent + ".log"), OPENWEBUI_ROOT / "llama.cpp")
        examples, literals = [], {}
        with Vocabulary(engine, package["model"]) as native:
            for case, (category, messages, criterion) in enumerate(EARLY_SPEECH):
                if args.concise:
                    messages = [{"role": "system", "content": SYSTEM}, *messages]
                rendered = template.render(
                    messages=messages, add_generation_prompt=True, enable_thinking=False
                ).encode()
                original = native.tokens(rendered)
                same, positions = compile_prompt(
                    native, template, messages, shared, mappings[parent], literals
                )
                examples.append(
                    {
                        "id": case,
                        "category": category,
                        "messages": messages,
                        "criterion": criterion,
                        "native_tokens": original,
                        "shared_tokens": same,
                        "shared_positions": positions,
                    }
                )
            for system in (False, True):
                for turns in range(1, 8, 2):
                    messages = [
                        {
                            "role": "user" if i % 2 == 0 else "assistant",
                            "content": "Sample.",
                        }
                        for i in range(turns)
                    ]
                    if system:
                        messages.insert(0, {"role": "system", "content": SYSTEM})
                    compile_prompt(
                        native, template, messages, shared, mappings[parent], literals
                    )
            count = engine.vocab_size(native.vocab)
            eos = [i for i in range(count) if engine.is_eog(native.vocab, i)]
        result = {
            "parent": parent,
            "examples": examples,
            "native_literals": literals,
            "native_template": template_source,
            "eos": eos,
            "native_vocabulary": count,
            "source": package["model"].name,
            "concise_system": SYSTEM if args.concise else None,
        }
        destination = args.output / (parent + ".json")
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "parent": parent,
                    "examples": len(examples),
                    "chat_literals": len(literals),
                }
            ),
            flush=True,
        )
    mappings.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "prompts")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer")
    parser.add_argument("--concise", action="store_true")
    args = parser.parse_args()
    prepare(args)
