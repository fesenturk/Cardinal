"""Calibrate and train the full-size child with balanced local teacher data."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from balanced_architecture import Quinella, norm
from balanced_tokenizer import EOS, ROLES
from fullsize_weights import pack_four_bit, QuantizedTensor
from recovery_data import HELD_OUT


def records(data):
    path = data / "training-responses.jsonl"
    if not path.exists():
        path = data / "teacher-responses.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sequences(model, row):
    prefix = model.prompt(
        row.get("messages") or [{"role": "user", "content": row["prompt"]}]
    )
    observed = row.get("observed_reply_tokens", ())
    if observed:
        if any(not len(ROLES) <= token < model.tokenizer.size for token in observed):
            raise ValueError("A recorded reply prefix uses an invalid text token")
        if model.tokenizer.decode(observed) != row["observed_reply"]:
            raise ValueError(
                "The recorded reply prefix belongs to a different tokenizer"
            )
        prefix.extend(observed)
    target = model.tokenizer.encode(row["answer"])
    # A token budget can cut a teacher answer mid-sentence. Do not teach the
    # child to end there. Legacy records have unknown termination provenance.
    if row.get("finish_reason") == "stop" or row.get("curated_end_of_response", False):
        target.append(EOS)
    return prefix + target[:-1], len(prefix) - 1, target


def sample_loss(model, samples):
    total, count, correct = 0.0, 0, 0
    with torch.inference_mode():
        for row in samples:
            sequence, offset, targets = sequences(model, row)
            hidden = model.prefill(sequence, [{} for _ in model.layers])
            picks = list(range(offset, len(hidden), max(1, len(targets) // 8)))[:8]
            selected = torch.tensor(
                [targets[index - offset] for index in picks], device=model.device
            )
            logits = model.text.linear(
                "output", norm(hidden[picks], model.text["output_norm"])
            ).float()
            loss = F.cross_entropy(logits, selected, reduction="sum")
            if not torch.isfinite(loss):
                return {"loss": None, "tokens": count, "correct": correct}
            total += float(loss)
            count += len(selected)
            correct += int((logits.argmax(dim=-1) == selected).sum())
    return {"loss": total / count, "tokens": count, "correct": correct}


def calibrate(args):
    dataset = records(args.data)
    samples = [
        row
        for parent in ("qwen", "gemma")
        for row in [
            item
            for item in dataset
            if item["split"] == "validation" and item["parent"] == parent
        ][:3]
    ]
    if {row["parent"] for row in samples} != {"qwen", "gemma"}:
        raise ValueError("Calibration requires held-out examples from both parents")
    model = Quinella(args.directory)
    options = [
        {
            "embedding_gain": math.sqrt(model.config["width"]),
            "attention_gain": 1.0,
            "ffn_gain": 1.0,
        },
        {
            "embedding_gain": math.sqrt(model.config["width"]),
            "attention_gain": 1.0,
            "ffn_gain": 0.1,
        },
        {
            "embedding_gain": math.sqrt(model.config["width"]),
            "attention_gain": 0.1,
            "ffn_gain": 0.1,
        },
        {"embedding_gain": 1.0, "attention_gain": 0.1, "ffn_gain": 0.1},
        {"embedding_gain": 8.0, "attention_gain": 0.3, "ffn_gain": 0.3},
    ]
    results = []
    for candidate in options:
        model.configure(candidate)
        result = candidate | sample_loss(model, samples)
        results.append(result)
        print(json.dumps(result), flush=True)
    valid = [row for row in results if row["loss"] is not None]
    if not valid:
        raise ValueError("All activation calibrations produced nonfinite loss")
    chosen = min(valid, key=lambda row: row["loss"])
    calibration = {key: chosen[key] for key in options[0]}
    (args.directory / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n"
    )
    (args.data / "calibration-results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


def features(args):
    rows = records(args.data)
    model = Quinella(args.directory)
    output = args.data / "features"
    output.mkdir(exist_ok=True)
    identity = {
        "calibration": model.calibration,
        "config": model.config,
        "sequence_format": 2,
        "arithmetic_precision": str(model.dtype),
        "records": rows,
    }
    education = args.directory / "education.json"
    if education.exists():
        identity["education"] = json.loads(education.read_text())
    signature = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    for row in rows:
        target = output / f"{row['parent']}-{row['case']:04d}.safetensors"
        if target.is_file():
            from safetensors import safe_open

            with safe_open(str(target), framework="pt") as saved:
                if saved.metadata()["calibration"] == signature:
                    continue
        sequence, offset, ids = sequences(model, row)
        start = time.monotonic()
        with torch.inference_mode():
            states = model.prefill(sequence, [{} for _ in model.layers])[offset:]
            values = norm(states, model.text["output_norm"])
            if not values.isfinite().all():
                raise ValueError(
                    f"Nonfinite hidden states for {row['parent']} case {row['case']}"
                )
            tensors = {
                "hidden": values.to("cpu", torch.float16).contiguous(),
                "target": torch.tensor(ids),
            }
        if len(values) != len(ids):
            raise ValueError("Teacher-forcing features have the wrong sequence length")
        temporary = target.with_suffix(".partial")
        save_file(
            tensors,
            str(temporary),
            metadata={
                "parent": row["parent"],
                "split": row["split"],
                "calibration": signature,
            },
        )
        temporary.replace(target)
        print(
            f"Captured {row['parent']} case {row['case']} ({len(ids)} tokens, {time.monotonic() - start:.1f}s)",
            flush=True,
        )


def feature_dataset(path, device):
    from safetensors import safe_open

    groups = {
        (split, parent): [[], []]
        for split in ("train", "validation")
        for parent in ("qwen", "gemma")
    }
    signatures = set()
    for filename in sorted(path.glob("*.safetensors")):
        with safe_open(str(filename), framework="pt", device="cpu") as source:
            meta = source.metadata()
            signatures.add(meta["calibration"])
            x, y = groups[(meta["split"], meta["parent"])]
            x.append(source.get_tensor("hidden"))
            y.append(source.get_tensor("target"))
    if any(not x for x, _ in groups.values()):
        raise ValueError("Both parents need training and validation features")
    if len(signatures) != 1:
        raise ValueError(
            "Feature files come from different calibration/data versions; regenerate them"
        )
    return {
        key: (torch.cat(x).to(device), torch.cat(y).to(device))
        for key, (x, y) in groups.items()
    }


def train(args):
    device = torch.device("cuda")
    groups = feature_dataset(args.data / "features", device)
    base_path = args.directory / "weights/text.output.before-recovery.safetensors"
    if not base_path.exists():
        base_path = args.directory / "weights/text.output.safetensors"
    base = load_file(str(base_path))["weight"].to(device)
    width = base.shape[1]
    transform = torch.nn.Linear(
        width, width, bias=False, device=device, dtype=torch.float32
    )
    with torch.no_grad():
        transform.weight.copy_(torch.eye(width, device=device) * args.initial_scale)
    identity = transform.weight.detach().clone()
    optimizer = torch.optim.AdamW(
        transform.parameters(), lr=args.learning_rate, weight_decay=0
    )
    random = torch.Generator(device=device).manual_seed(576918)
    history = []
    best = float("inf")

    def logits(x):
        return F.linear(transform(x.float()).to(base.dtype), base).float()

    def evaluate():
        result = {}
        with torch.no_grad():
            for parent in ("qwen", "gemma"):
                x, y = groups[("validation", parent)]
                total = 0.0
                for start in range(0, len(x), 32):
                    total += float(
                        F.cross_entropy(
                            logits(x[start : start + 32]),
                            y[start : start + 32],
                            reduction="sum",
                        )
                    )
                result[parent] = total / len(x)
        return result

    initial = evaluate()
    print("Initial validation " + json.dumps(initial), flush=True)
    for step in range(args.steps + 1):
        if step % 25 == 0 or step == args.steps:
            validation = evaluate()
            combined = (validation["qwen"] + validation["gemma"]) * 0.5
            row = {
                "step": step,
                "validation": validation,
                "equal_parent_loss": combined,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if combined < best:
                best = combined
                save_file(
                    {"transform": transform.weight.detach().cpu().contiguous()},
                    str(args.data / "readout-transform.safetensors"),
                )
        if step == args.steps:
            break
        losses = []
        optimizer.zero_grad(set_to_none=True)
        for parent in ("qwen", "gemma"):
            x, y = groups[("train", parent)]
            indices = torch.randint(len(x), (32,), generator=random, device=device)
            losses.append(F.cross_entropy(logits(x[indices]), y[indices]))
        regularizer = 0.001 * (transform.weight - identity).square().sum() / width
        loss = 0.5 * (losses[0] + losses[1]) + regularizer
        if not loss.isfinite():
            raise ValueError("Recovery training diverged")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(transform.parameters(), 1.0)
        optimizer.step()
    result = {
        "initial": initial,
        "validation": history,
        "selected_loss": best,
        "initial_scale": args.initial_scale,
        "learning_rate": args.learning_rate,
        "base_head": base_path.name,
        "parent_loss_coefficients": [0.5, 0.5],
        "tokens": {
            f"{key[0]}_{key[1]}": len(value[1]) for key, value in groups.items()
        },
    }
    (args.data / "readout-training.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


def fold(args):
    source = args.directory / "weights/text.output.safetensors"
    backup = args.directory / "weights/text.output.before-recovery.safetensors"
    # Every refit starts from the preserved birth head, so the transform is
    # never accidentally applied twice to an already transformed matrix.
    transform = load_file(str(args.data / "readout-transform.safetensors"))[
        "transform"
    ].cuda()
    weights = load_file(str(backup if backup.is_file() else source))["weight"]
    recovered = torch.empty_like(weights)
    with torch.inference_mode():
        for start in range(0, len(weights), 2048):
            span = slice(start, start + 2048)
            recovered[span] = (weights[span].cuda().float() @ transform).half().cpu()
    raw_temp = source.with_suffix(".partial")
    qpath = args.directory / "q4/text.output.safetensors"
    qtemp = qpath.with_suffix(".partial")
    save_file({"weight": recovered}, str(raw_temp))
    packed, scales, _ = pack_four_bit(recovered)
    save_file({"packed": packed, "scales": scales}, str(qtemp))
    if source.resolve().parent != (args.directory / "weights").resolve():
        raise ValueError("Unexpected model destination")
    if not backup.is_file():
        source.replace(backup)
    raw_temp.replace(source)
    qtemp.replace(qpath)
    (args.directory / "recovery.json").write_text(
        (args.data / "readout-training.json").read_text()
    )


def evaluate_generation(args):
    model = Quinella(args.directory)
    results = []
    for prompt in HELD_OUT:
        stats = {}
        start = time.monotonic()
        answer = "".join(
            model.decode(
                [{"role": "user", "content": prompt}], args.tokens, 0, 0.95, 42, stats
            )
        )
        row = {
            "prompt": prompt,
            "answer": answer,
            "seconds": time.monotonic() - start,
            "stats": stats,
        }
        results.append(row)
        print(json.dumps(row), flush=True)
        (args.directory / args.results).write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )


def validate_head(args):
    """Check the materialized four-bit head, rather than only the training transform."""
    device = torch.device("cuda")
    groups = feature_dataset(args.data / "features", device)
    index = json.loads((args.directory / "weights.index.json").read_text())
    head = QuantizedTensor(
        index["tensors"]["text.output"], args.directory / "q4", device, torch.float16
    )
    result = {}
    with torch.inference_mode():
        for parent in ("qwen", "gemma"):
            values, targets = groups["validation", parent]
            loss, correct = 0.0, 0
            for start in range(0, len(values), 32):
                expected = targets[start : start + 32]
                logits = head.linear(values[start : start + 32]).float()
                loss += float(F.cross_entropy(logits, expected, reduction="sum"))
                correct += int((logits.argmax(-1) == expected).sum())
            result[parent] = {
                "loss": loss / len(values),
                "correct": correct,
                "tokens": len(values),
            }
    (args.directory / "quantized-head-validation.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("calibrate", "features", "train", "fold", "evaluate", "validate-head"),
    )
    parser.add_argument(
        "--directory", type=Path, default=Path("artifacts/quinella-27b")
    )
    parser.add_argument("--data", type=Path, default=Path("artifacts/recovery"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--initial-scale", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=0.00003)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--results", default="recovered-generation.json")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.manual_seed(576918)
    actions = {
        "calibrate": calibrate,
        "features": features,
        "train": train,
        "fold": fold,
        "evaluate": evaluate_generation,
        "validate-head": validate_head,
    }
    actions[args.action](args)


if __name__ == "__main__":
    main()
