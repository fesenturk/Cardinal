"""Materialize Cardinal's coupled text decoder and its joint lexical operators."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

from balanced_tokenizer import Tokenizer, ROLES
from cardinal_calibrate import DEPTHS, write
from cardinal_correspondence import fit, couple, metrics
from cardinal_tokenizer import PARENTS, ROOT
from weight_fusion_components import MODEL_STORE, OPENWEBUI_ROOT, local_package
from weight_fusion_gguf import Weights


OUT = Path("artifacts/cardinal")
RUNTIME = (
    "cardinal_model.py",
    "cardinal_quant.py",
    "cardinal_kernels.cu",
    "cardinal_blocks.py",
    "cardinal_correspondence.py",
    "balanced_tokenizer.py",
)


def inputs():
    return {
        p: gguf.GGUFReader(local_package(MODEL_STORE, f, t)["model"])
        for p, f, t in PARENTS
    }


def pack_blocks(folder):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "blocks.bin"
    readers = inputs()
    info, fields, provenance = {}, {}, {}
    for name, family, tag in PARENTS:
        source = readers[name]
        fields[name] = {
            k: v.contents()
            for k, v in source.fields.items()
            if k.startswith(("qwen35.", "gemma4."))
        }
        pkg = local_package(MODEL_STORE, family, tag)
        provenance[name] = {
            k: {"digest": p.name, "bytes": p.stat().st_size} for k, p in pkg.items()
        }
        if "license" in pkg:
            shutil.copyfile(pkg["license"], folder / (name + "-LICENSE.txt"))
    checksum = hashlib.sha256()
    with target.with_suffix(".partial").open("wb") as f:
        for stage in range(8):
            for name in ("qwen", "gemma"):
                ends = DEPTHS[name]
                start, end = (0 if not stage else ends[stage - 1] + 1), ends[stage]
                for t in readers[name].tensors:
                    parts = t.name.split(".")
                    is_block = parts[0] == "blk" and start <= int(parts[1]) <= end
                    is_global = stage == 0 and t.name in (
                        "output_norm.weight",
                        "rope_freqs.weight",
                    )
                    if not (is_block or is_global):
                        continue
                    key = f"{stage}.{name}.{t.name}"
                    view = memoryview(np.asarray(t.data)).cast("B")
                    info[key] = dict(
                        offset=f.tell(),
                        bytes=len(view),
                        shape=list(map(int, t.shape)),
                        raw_shape=list(t.data.shape),
                        dtype=str(t.data.dtype),
                        type=int(t.tensor_type),
                    )
                    for off in range(0, len(view), 32 << 20):
                        chunk = view[off : off + (32 << 20)]
                        f.write(chunk)
                        checksum.update(chunk)
            print("Packed stage", stage + 1, flush=True)
    target.with_suffix(".partial").replace(target)
    write(
        folder / "blocks.json",
        {
            "entries": info,
            "fields": fields,
            "depths": DEPTHS,
            "sources": provenance,
            "bytes": target.stat().st_size,
            "sha256": checksum.hexdigest(),
        },
    )


def lexical_indices(maps, parent, indices):
    offsets, rows = maps[parent + "_offsets"], maps[parent + "_rows"]
    starts, lengths = offsets[indices], offsets[indices + 1] - offsets[indices]
    flat = (
        np.repeat(starts, lengths)
        + np.arange(lengths.sum())
        - np.repeat(lengths.cumsum() - lengths, lengths)
    )
    return rows[flat], lengths


def aggregate(reader, tensor, indices, lengths):
    native, inverse = np.unique(indices, return_inverse=True)
    arr = reader.dequantize(tensor, tensor.data[native])
    expanded = arr[inverse]
    if np.all(lengths == 1):
        return torch.from_numpy(expanded).to("cuda")
    values = (
        np.add.reduceat(expanded, np.r_[0, np.cumsum(lengths[:-1])], axis=0)
        / lengths[:, None]
    )
    return torch.from_numpy(values.astype(np.float32)).to("cuda")


def rotate(q, g):
    n = g.shape[-1]
    return torch.cat(
        ((q[:, :n] + g) * math.sqrt(0.5), q[:, n:], (q[:, :n] - g) * math.sqrt(0.5)),
        dim=-1,
    )


def chat_pairs():
    # Both native tokenizers use the same control sequence lengths for these templates.
    prompts = [
        json.loads(
            (ROOT / "prompts-verified" / f"{p}.json").read_text(encoding="utf-8")
        )
        for p in ("qwen", "gemma")
    ]
    templates = []
    for conf in prompts:
        literals = conf["native_literals"]
        role = "assistant" if conf["parent"] == "qwen" else "model"

        def opened(name):
            return next(
                v
                for k, v in literals.items()
                if k.endswith(name + "\n") and len(v) == 3
            )

        user, system = opened("user"), opened("system")
        cont = next(
            v for k, v in literals.items() if k.endswith("user\n") and len(v) > 3
        )
        gen = next(v for k, v in literals.items() if role + "\n" in k and len(v) > 5)
        templates.append(
            dict(
                user=user, system=system, assistant=gen[2:5], end=cont[:-3], gen=gen[5:]
            )
        )
    indexed, codes = [], {}
    for key in templates[0]:
        codes[key] = []
        for pair in zip(templates[0][key], templates[1][key], strict=True):
            if pair not in indexed:
                indexed.append(pair)
            codes[key].append(indexed.index(pair))
    return indexed, codes


def pack_lexicon(folder):
    torch.manual_seed(16011)
    lex = ROOT / "lexicon"
    token = Tokenizer.load(lex / "tokenizer-union.json")
    tables = inputs()
    named = {
        name: {t.name: t for t in source.tensors} for name, source in tables.items()
    }
    pairs, roles = chat_pairs()
    vocab = token.size
    maps = dict(np.load(lex / "native-ids.npz"))
    ids = np.arange(len(ROLES), vocab)
    exact = np.ones(len(ids), dtype=bool)
    for p in ("qwen", "gemma"):
        exact &= np.diff(maps[p + "_offsets"])[len(ROLES) :] == 1
    anchors = np.random.default_rng(16011).choice(ids[exact], 6144, replace=False)
    validation = {}
    for parent in ("qwen", "gemma"):
        eos = json.loads(
            (ROOT / "prompts-verified" / (parent + ".json")).read_text(encoding="utf-8")
        )["eos"]
        # Use each chat template's actual end-of-turn rather than padding or end-of-text.
        ids_end = pairs[roles["end"][0]][0 if parent == "qwen" else 1]
        if ids_end not in eos:
            raise ValueError("Chat terminator is not an EOG")
    penalty = np.zeros(vocab + len(pairs), dtype=np.float32)
    for parent in ("qwen", "gemma"):
        # One physical union row for each byte string. Charge a continuation cost
        # when the other native spelling needs additional autoregressive steps.
        penalty[:vocab] -= 2.5 * (np.diff(maps[parent + "_offsets"]) - 1)
    penalty[: len(ROLES)] = -1e4
    penalty[1] = 0
    penalty[vocab:] = -1e4
    np.save(folder / "lexical-bias.npy", penalty)
    for kind in ("embedding", "readout"):
        target = folder / (kind + ".q8")
        matrices = []
        for parent in ("qwen", "gemma"):
            key = (
                "output.weight"
                if kind == "readout" and "output.weight" in named[parent]
                else "token_embd.weight"
            )
            matrices.append(named[parent][key])
        with Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as handler:

            def fetch(indices):
                return [
                    aggregate(handler, t, *lexical_indices(maps, p, indices))
                    for p, t in zip(("qwen", "gemma"), matrices)
                ]

            x, y = fetch(anchors)
            fitted = fit(x[:-1024], y[:-1024], components=256, matched=192)
            validation[kind] = metrics(x[-1024:], y[-1024:], fitted)
            sums = hashlib.sha256()
            with target.with_suffix(".partial").open("wb") as f:

                def put(a, b):
                    a, b = couple(a, b, fitted)
                    joint = rotate(a, b)
                    if kind == "readout":
                        joint *= 0.5
                    packed = handler.quantize_q8(joint.cpu().numpy())
                    data = memoryview(packed).cast("B")
                    f.write(data)
                    sums.update(data)

                for start in range(0, vocab, 1536):
                    batch = np.arange(start, min(vocab, start + 1536))
                    a, b = fetch(batch)
                    if start == 0:
                        for out, t, i in zip((a, b), matrices, (0, 1)):
                            end = pairs[roles["end"][0]][i]
                            out[1] = torch.from_numpy(
                                handler.dequantize(t, t.data[[end]])
                            )[0].to("cuda")
                    put(a, b)
                literal = np.asarray(pairs)
                put(
                    *(
                        torch.from_numpy(
                            handler.dequantize(t, t.data[literal[:, i]])
                        ).to("cuda")
                        for i, t in enumerate(matrices)
                    )
                )
            target.with_suffix(".partial").replace(target)
            validation[kind]["sha256"] = sums.hexdigest()
            print(kind, validation[kind], flush=True)
    shutil.copyfile(lex / "tokenizer-union.json", folder / "tokenizer.json")
    write(
        folder / "lexical.json",
        dict(
            vocabulary=vocab,
            rows=vocab + len(pairs),
            roles={k: [vocab + i for i in seq] for k, seq in roles.items()},
            validation=validation,
        ),
    )


def finish(folder):
    metadata = json.loads((folder / "blocks.json").read_text())
    lexical = json.loads((folder / "lexical.json").read_text())
    shutil.copyfile(
        ROOT / "alignment/correspondence.safetensors",
        folder / "correspondence.safetensors",
    )
    from safetensors import safe_open

    with safe_open(str(folder / "correspondence.safetensors"), framework="numpy") as f:
        align_count = sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
    total = (
        sum(math.prod(t["shape"]) for t in metadata["entries"].values())
        + 2 * lexical["rows"] * 7936
        + align_count
    )
    for name in RUNTIME:
        shutil.copyfile(Path(__file__).with_name(name), folder / name)
    write(
        folder / "config.json",
        dict(
            architecture="cardinal-coupled-text-v1",
            parameters=total,
            model_id="cardinal",
            display_name="Cardinal",
            context=1024,
            text_only=True,
            blocks_sha256=metadata["sha256"],
            widths=[5120, 2816],
            groups=8,
            shared_rank=192,
            amplitude_weights=[math.sqrt(0.5)] * 2,
            readout_weights=[0.5, 0.5],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("blocks", "lexicon", "finish"))
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        {"blocks": pack_blocks, "lexicon": pack_lexicon, "finish": finish}[a.action](
            a.output
        )
