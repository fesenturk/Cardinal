"""Audit native token aliases and capture paired content activations for Cardinal."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import gguf
import numpy as np

from balanced_tokenizer import ParentVocabulary, ROLES, Tokenizer, token_bytes, RESERVED
from cardinal_prepare_prompts import Vocabulary, compile_prompt, SYSTEM
from cardinal_tokenizer import PARENTS, ROOT
from hybrid import make_template
from llama_native import Decoder, Engine
from open_conversation import final_prompts, normalize_text, reserved_prompts
from training_state import gpu_job
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package


DEPTHS = {
    "qwen": (7, 15, 23, 31, 39, 47, 55, 63),
    "gemma": (3, 7, 11, 15, 19, 23, 27, 29),
}


def write(path, value):
    partial = path.with_suffix(".tmp")
    partial.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    partial.replace(path)


def audit():
    folder = ROOT / "lexicon"
    folder.mkdir(parents=True, exist_ok=True)
    lookups, report = {}, {}
    originals = np.load(ROOT / "tokenizer/native-ids.npz")
    old = Tokenizer.load(ROOT / "tokenizer/tokenizer-shared.json")
    for parent, family, tag in PARENTS:
        path = local_package(MODEL_STORE, family, tag)["model"]
        fields = gguf.GGUFReader(path).fields
        kinds = fields["tokenizer.ggml.token_type"].contents()
        names = fields["tokenizer.ggml.tokens"].contents()
        encoding = fields["tokenizer.ggml.model"].contents()
        engine = Engine(folder / f"{parent}.log", OPENWEBUI_ROOT / "llama.cpp")
        ids, ranks, quality = {}, {}, {}
        discrepancies, aliases = 0, 0
        with Vocabulary(engine, path) as native:
            for i, (name, kind) in enumerate(zip(names, kinds, strict=True)):
                if kind not in (1, 6) or not name or RESERVED.fullmatch(name):
                    continue
                piece = native.bytes(i)
                discrepancies += piece != token_bytes(name, encoding)
                if not piece:
                    continue
                if piece in ids:
                    aliases += 1
                preference = (kind != 1, i)
                if piece not in ids or preference < quality[piece]:
                    ids[piece], quality[piece] = i, preference
            old_byte_errors = sum(
                native.bytes(int(i)) != p
                for p, i in zip(old.pieces, originals[parent], strict=True)
            )
        from types import SimpleNamespace

        metadata = ParentVocabulary.read(
            SimpleNamespace(field=lambda key: fields[key].contents())
        )
        for p, i in ids.items():
            ranks[p] = metadata.ranks.get(p, i / len(names))
        lookups[parent] = ParentVocabulary(
            ids, ranks, metadata.controls, len(names), metadata.merges
        )
        report[parent] = {
            "source": path.name,
            "ordinary_aliases": aliases,
            "declared_byte_errors": discrepancies,
            "old_shared_byte_errors": old_byte_errors,
            "old_shared_nonpreferred_rows": int(
                sum(ids.get(p) != i for p, i in zip(old.pieces, originals[parent]))
            ),
        }
    first, second = lookups.values()
    union = Tokenizer.combine(first, second)
    common = sorted(first.ids.keys() & second.ids.keys(), key=lambda p: (len(p), p))
    shared = Tokenizer(
        common, [1 + 0.5 * (first.ranks[p] + second.ranks[p]) for p in common]
    )
    if any(bytes([i]) not in shared.ids for i in range(256)):
        raise ValueError("Native token maps do not cover every byte")
    union.save(folder / "tokenizer-union.json")
    shared.save(folder / "tokenizer-shared.json")
    maps = {}
    for name, vocab in lookups.items():
        rows, offsets = vocab.lexical_rows(union.pieces)
        maps[name + "_rows"], maps[name + "_offsets"] = rows, offsets
        maps[name] = np.array([vocab.ids[p] for p in common], dtype=np.int32)
    np.savez(folder / "native-ids.npz", **maps)
    write(
        folder / "audit.json",
        dict(parents=report, shared=shared.size, union=union.size),
    )
    print(json.dumps(report), flush=True)


def conversations():
    lessons = json.loads(
        Path("artifacts/predictive-distillation/lessons.json").read_text(
            encoding="utf-8"
        )
    )["rows"]
    exclude = final_prompts() | reserved_prompts()
    seen, chosen = set(), []
    random.Random(16011).shuffle(lessons)
    for split, count in (("train", 128), ("validation", 32)):
        candidates = [r for r in lessons if r["split"] == split]
        selected = 0
        for r in candidates:
            msgs = r["messages"]
            key = normalize_text(msgs[-1]["content"])
            if key in seen or any(
                normalize_text(m["content"]) in exclude
                for m in msgs
                if m["role"] == "user"
            ):
                continue
            if sum(len(m["content"]) for m in msgs) + len(r["answer"]) > 490:
                continue
            seen.add(key)
            chosen.append(
                dict(split=split, id=r["id"], messages=msgs, answer=r["answer"])
            )
            selected += 1
            if selected == count:
                break
        if selected < 8:
            raise ValueError(f"Insufficient {split} conversations: {selected}")
    return chosen


def capture(parent):
    folder = ROOT / "alignment" / parent
    folder.mkdir(parents=True, exist_ok=True)
    _, family, tag = next(x for x in PARENTS if x[0] == parent)
    path = local_package(MODEL_STORE, family, tag)["model"]
    fields = gguf.GGUFReader(path).fields
    template = make_template(fields["tokenizer.chat_template"].contents())
    tokenizer = Tokenizer.load(ROOT / "lexicon/tokenizer-shared.json")
    ids = np.load(ROOT / "lexicon/native-ids.npz")[parent]
    engine = Engine(folder / "trace.log", OPENWEBUI_ROOT / "llama.cpp")
    records = conversations()
    literals = {}
    with Decoder(
        engine, path, {"qwen": 48, "gemma": 18}[parent], DEPTHS[parent], context=256
    ) as native:
        for index, row in enumerate(records):
            target = folder / f"{index:03}.npz"
            digest = hashlib.sha256(
                json.dumps(row, sort_keys=True).encode()
            ).hexdigest()
            if target.exists():
                with np.load(target) as existing:
                    if str(existing["digest"]) == digest:
                        continue
            tokens, pos = compile_prompt(
                native, template, row["messages"], tokenizer, ids, literals
            )
            # Only positions carrying actual matched content enter the fit.
            reply = tokenizer.encode(row["answer"])
            pos.extend(range(len(tokens), len(tokens) + len(reply)))
            tokens.extend(int(ids[t - len(ROLES)]) for t in reply)
            if len(tokens) > 256:
                raise ValueError(f"Conversation {index} exceeds trace limit")
            keep = np.unique(
                np.linspace(0, len(pos) - 1, min(28, len(pos))).astype(int)
            )
            pos = np.array(pos)[keep]
            native.reset()
            states, _ = native.trace(tokens)
            with target.with_suffix(".tmp").open("wb") as stream:
                np.savez(
                    stream,
                    **{
                        str(i): states[layer][pos].astype(np.float16)
                        for i, layer in enumerate(DEPTHS[parent])
                    },
                    digest=digest,
                    split=row["split"],
                    content_index=keep,
                )
            target.with_suffix(".tmp").replace(target)
            if index % 20 == 0:
                print(parent, index + 1, "/", len(records), flush=True)
    write(
        folder / "manifest.json",
        {"depths": DEPTHS[parent], "source": path.name, "records": records},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "capture"))
    parser.add_argument("--parent", choices=tuple(DEPTHS))
    args = parser.parse_args()
    if args.action == "audit":
        audit()
    else:
        with gpu_job(ROOT, "cardinal_alignment_capture"):
            capture(args.parent)
