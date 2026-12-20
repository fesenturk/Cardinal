"""Train the fused child, then fold learned corrections into a standalone checkpoint.

Training uses equally weighted Qwen and Gemma examples. Neither parent is opened
by this program. Quantized frozen operators are reconstructed during backward;
activation checkpointing bounds memory on JET's 16 GiB GPU.
"""

import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from balanced_architecture import Quinella, norm
from fullsize_weights import pack_four_bit, QuantizedTensor
from recover_child import records, sequences
from training_state import gpu_job


TARGETS = (
    "query",
    "key",
    "value",
    "attention_out",
    "temporal_gate",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "router",
)


def atomic_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


class Correction(torch.nn.Module):
    def __init__(self, shape, rank, device, dtype):
        super().__init__()
        output, width = shape
        self.compute_dtype = dtype
        self.a = torch.nn.Parameter(
            torch.randn(rank, width, device=device, dtype=torch.float32)
            / math.sqrt(width)
        )
        self.b = torch.nn.Parameter(
            torch.zeros(output, rank, device=device, dtype=torch.float32)
        )

    def forward(self, value):
        return F.linear(F.linear(value, self.a.to(value.dtype)), self.b.to(value.dtype))

    def embedding(self, index):
        return (self.b[index] @ self.a).to(self.compute_dtype)


def attach(model, rank):
    adapters = {}
    for index, layer in enumerate(model.layers):
        for name in TARGETS:
            correction = Correction(
                layer.data[name].shape, rank, model.device, model.dtype
            )
            layer.adapters[name] = correction
            adapters[f"text.block.{index}.{name}"] = correction
    for name in ("token_embedding", "output"):
        correction = Correction(
            model.text.data[name].shape, rank, model.device, model.dtype
        )
        model.text.adapters[name] = correction
        adapters["text." + name] = correction
    return adapters


def forward(model, tokens):
    state = model.text.embedding("token_embedding", tokens) * model.embedding_gain
    for index, layer in enumerate(model.layers):
        phase = None
        window = model.config["context"]
        if index % 2:
            local = index % 4 == 1
            phase = model.local_phase if local else model.phase
            if local:
                window = model.config["sliding_window"]

        def run(value, block=layer, position=phase, limit=window):
            return block.sequence(
                value, {}, model.heads, position, limit, model.config["active_experts"]
            )

        state = (
            checkpoint(run, state, use_reentrant=False)
            if torch.is_grad_enabled()
            else run(state)
        )
    return state


def response_loss(model, row, maximum=32, generator=None):
    sequence, offset, target = sequences(model, row)
    if len(sequence) > model.config["context"]:
        raise ValueError("Education example exceeds the child context")
    hidden = forward(model, sequence)[offset:]
    targets = torch.tensor(target, device=model.device)
    if len(target) > maximum:
        if generator is None:
            indices = (
                torch.linspace(0, len(target) - 1, maximum, device=model.device)
                .round()
                .long()
            )
        else:
            indices = torch.randperm(
                len(target), generator=generator, device=model.device
            )[:maximum]
        hidden, targets = hidden[indices], targets[indices]
    logits = model.text.linear(
        "output", norm(hidden, model.text["output_norm"])
    ).float()
    return F.cross_entropy(logits, targets)


def signature(directory):
    # The head can change during the preceding readout recovery stage.
    digest = hashlib.sha256()
    for name in (
        "config.json",
        "weights.index.json",
        "calibration.json",
        "recovery.json",
    ):
        path = directory / name
        if path.exists():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def weight_revision(base_signature, correction_path, encoding):
    with correction_path.open("rb") as source:
        correction_digest = hashlib.file_digest(source, "sha256").hexdigest()
    stamp = f"{base_signature}:{encoding}:{correction_digest}"
    return hashlib.sha256(stamp.encode("ascii")).hexdigest()


def train(args):
    torch.manual_seed(args.seed)
    dataset = records(args.data)
    groups = {
        (split, parent): [
            row for row in dataset if row["split"] == split and row["parent"] == parent
        ]
        for split in ("train", "validation")
        for parent in ("qwen", "gemma")
    }
    if any(not group for group in groups.values()):
        raise ValueError("Each parent must supply both training and validation records")
    if len(groups["train", "qwen"]) != len(groups["train", "gemma"]):
        raise ValueError("Complete both parent collections before education")
    train_prompts = {r["prompt"] for p in ("qwen", "gemma") for r in groups["train", p]}
    validation_prompts = {
        r["prompt"] for p in ("qwen", "gemma") for r in groups["validation", p]
    }
    if train_prompts & validation_prompts:
        raise ValueError("Training and validation prompts overlap")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model = Quinella(
        args.directory,
        training=True,
        reserve_gib=9 if args.rank >= 32 else 7,
        precision=args.precision,
    )
    curriculum = {}
    if args.curriculum:
        for split in ("train", "validation"):
            curriculum[split] = [
                json.loads(line)
                for line in (args.curriculum / (split + ".jsonl"))
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            if not curriculum[split]:
                raise ValueError(
                    "The curriculum needs separate training and validation examples"
                )

    def fits(row):
        return len(sequences(model, row)[0]) <= args.sequence_limit

    if curriculum:
        curriculum["validation"] = [
            row for row in curriculum["validation"] if fits(row)
        ][: args.validation_cases]
        if not curriculum["validation"]:
            raise ValueError(
                "No curriculum validation example fits the training sequence limit"
            )
    adapters = attach(model, args.rank)
    parameters = [
        parameter for adapter in adapters.values() for parameter in adapter.parameters()
    ]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=0.01, eps=1e-6
    )
    generator = torch.Generator(device=model.device).manual_seed(args.seed)
    sampler = random.Random(args.seed)
    history = []
    begin, best, stale = 0, float("inf"), 0
    base_signature = signature(args.directory)
    training_identity = {
        "records": dataset,
        "curriculum": None,
        "sequence_limit": args.sequence_limit,
        "learning_rate": args.learning_rate,
        "rank": args.rank,
    }
    if args.precision != "bfloat16":
        training_identity["precision"] = args.precision
    if args.curriculum_weight != 0.5:
        training_identity["curriculum_weight"] = args.curriculum_weight
    if args.curriculum:
        training_identity["curriculum"] = json.loads(
            (args.curriculum / "provenance.json").read_text()
        )
    training_signature = hashlib.sha256(
        json.dumps(training_identity, sort_keys=True).encode()
    ).hexdigest()
    resume = args.output / "latest.pt"
    if resume.exists():
        saved = torch.load(resume, map_location=model.device, weights_only=True)
        if (
            saved["base_signature"] != base_signature
            or saved["rank"] != args.rank
            or saved.get("training_signature") != training_signature
        ):
            raise ValueError(
                "Resume checkpoint belongs to a different model or correction rank"
            )
        for name, adapter in adapters.items():
            adapter.load_state_dict(saved["adapters"][name])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator"].cpu())
        sampler.setstate(saved["sampler"])
        begin, best, stale, history = (
            saved["step"],
            saved["best"],
            saved["stale"],
            saved["history"],
        )
        report = json.loads((args.output / "training.json").read_text())
        report["status"] = "running"
        atomic_json(args.output / "training.json", report)

    def evaluate():
        result = {}
        with torch.no_grad():
            for parent in ("qwen", "gemma"):
                rows = groups["validation", parent][: args.validation_cases]
                result[parent] = sum(
                    float(response_loss(model, row)) for row in rows
                ) / len(rows)
            if curriculum:
                result["curriculum"] = sum(
                    float(response_loss(model, row)) for row in curriculum["validation"]
                ) / len(curriculum["validation"])
        return result

    def save(step, status, validation):
        nonlocal best, stale
        combined = (validation["qwen"] + validation["gemma"]) * 0.5
        if curriculum:
            combined = (
                1 - args.curriculum_weight
            ) * combined + args.curriculum_weight * validation["curriculum"]
        record = {
            "step": step,
            "validation": validation,
            "equal_parent_loss": combined,
            "seconds_this_run": time.monotonic() - started,
        }
        history.append(record)
        if combined < best:
            best, stale = combined, 0
            values = {
                name + "." + key: value.detach().cpu().contiguous()
                for name, adapter in adapters.items()
                for key, value in adapter.state_dict().items()
            }
            path = args.output / "best.partial"
            save_file(
                values,
                str(path),
                metadata={
                    "base_signature": base_signature,
                    "rank": str(args.rank),
                    "step": str(step),
                },
            )
            path.replace(args.output / "best.safetensors")
        else:
            stale += 1
        state = {
            "step": step,
            "best": best,
            "stale": stale,
            "history": history,
            "base_signature": base_signature,
            "training_signature": training_signature,
            "rank": args.rank,
            "adapters": {
                name: adapter.state_dict() for name, adapter in adapters.items()
            },
            "optimizer": optimizer.state_dict(),
            "generator": generator.get_state(),
            "sampler": sampler.getstate(),
        }
        temporary = resume.with_suffix(".partial")
        torch.save(state, temporary)
        temporary.replace(resume)
        atomic_json(
            args.output / "training.json",
            {
                "status": status,
                "base_directory": str(args.directory.resolve()),
                "base_signature": base_signature,
                "rank": args.rank,
                "trainable_parameters": sum(p.numel() for p in parameters),
                "arithmetic_precision": args.precision,
                "parent_loss_coefficients": [0.5, 0.5],
                "learning_rate": args.learning_rate,
                "loss_weights": {
                    "qwen": (1 - args.curriculum_weight) / 2,
                    "gemma": (1 - args.curriculum_weight) / 2,
                    "curriculum": args.curriculum_weight,
                }
                if curriculum
                else {"qwen": 0.5, "gemma": 0.5},
                "curriculum": training_identity["curriculum"],
                "training_records": {
                    p: len(groups["train", p]) for p in ("qwen", "gemma")
                },
                "validation_records": {
                    p: min(args.validation_cases, len(groups["validation", p]))
                    for p in ("qwen", "gemma")
                },
                "best_loss": best,
                "history": history,
                "selected_step": min(
                    history, key=lambda item: item["equal_parent_loss"]
                )["step"],
                "quality_gate": "Unseen free-generation evaluation is required; loss alone does not establish conversation quality.",
            },
        )
        print(json.dumps(record | {"status": status}), flush=True)

    if begin == 0:
        save(0, "running", evaluate())
    for step in range(begin + 1, args.steps + 1):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        losses = {}
        for parent in ("qwen", "gemma"):
            row = sampler.choice(groups["train", parent])
            loss = response_loss(model, row, generator=generator)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite education loss")
            losses[parent] = float(loss.detach())
            (
                loss * ((1 - args.curriculum_weight) / 2 if curriculum else 0.5)
            ).backward()
        if curriculum:
            for attempt in range(100):
                row = sampler.choice(curriculum["train"])
                if fits(row):
                    break
            else:
                raise ValueError(
                    "Could not sample a curriculum example within the sequence limit"
                )
            loss = response_loss(model, row, generator=generator)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite curriculum loss")
            losses["curriculum"] = float(loss.detach())
            (loss * args.curriculum_weight).backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            parameters, 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        progress = {
            "step": step,
            "target_steps": args.steps,
            "training": losses,
            "gradient_norm": float(gradient),
            "seconds": time.monotonic() - start,
        }
        atomic_json(args.output / "progress.json", progress)
        print(json.dumps(progress), flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            save(step, "complete" if step == args.steps else "running", evaluate())
            if stale >= args.patience:
                report = json.loads((args.output / "training.json").read_text())
                report["status"] = "early_stopped"
                atomic_json(args.output / "training.json", report)
                break


def copy_package_file(source, destination):
    if Path(source).parent.name in ("weights", "q4"):
        try:
            return os.link(source, destination)
        except OSError as error:
            if error.errno not in (errno.EPERM, errno.EACCES, errno.EXDEV) and getattr(
                error, "winerror", None
            ) not in (5, 17, 50, 1314):
                raise
    import shutil

    return shutil.copy2(source, destination)


def fold(args):
    """Materialize a complete independent package, leaving the birth checkpoint intact."""
    from safetensors import safe_open
    import shutil

    if args.destination.exists():
        raise ValueError("Choose a new destination for the educated checkpoint")
    with safe_open(
        str(args.output / "best.safetensors"), framework="pt", device="cpu"
    ) as source:
        metadata = source.metadata()
        if metadata["base_signature"] != signature(args.directory):
            raise ValueError("Corrections do not belong to this source model")
    corrections = load_file(str(args.output / "best.safetensors"))
    index = json.loads((args.directory / "weights.index.json").read_text())
    export_encoding = getattr(args, "export_encoding", "fp16")
    temporary = args.destination.with_name(args.destination.name + ".partial")
    if temporary.exists():
        raise ValueError(f"Incomplete export already exists at {temporary}")
    shutil.copytree(args.directory, temporary, copy_function=copy_package_file)
    names = sorted({name.rsplit(".", 1)[0] for name in corrections})
    for number, name in enumerate(names, 1):
        raw = temporary / "weights" / (name + ".safetensors")
        # The frozen base used during training is the runtime representation,
        # not necessarily the original FP16 build tensor.
        quantized = QuantizedTensor(
            index["tensors"][name], args.directory / "q4", "cpu", torch.float32
        )
        value = torch.empty(tuple(index["tensors"][name]["shape"]), dtype=torch.float16)
        a, b = corrections[name + ".a"].float(), corrections[name + ".b"].float()
        for start in range(0, value.shape[0], 2048):
            span = slice(start, start + 2048)
            value[span] = (quantized.rows(span) + b[span] @ a).half()
        if not value.isfinite().all():
            raise ValueError("Folding produced nonfinite weights")
        path = raw.with_suffix(".partial")
        save_file({"weight": value}, str(path))
        path.replace(raw)
        qpath = temporary / "q4" / (name + ".safetensors")
        path = qpath.with_suffix(".partial")
        if export_encoding == "q4":
            packed, scales, _ = pack_four_bit(value)
            save_file({"packed": packed, "scales": scales}, str(path))
            index["tensors"][name]["encoding"] = "q4_symmetric"
        else:
            copy_package_file(raw, path)
            index["tensors"][name]["encoding"] = "fp16"
        path.replace(qpath)
        if number % 50 == 0 or number == len(names):
            print(f"Folded {number}/{len(names)} operators", flush=True)
    report = json.loads((args.output / "training.json").read_text())
    report["selected_step"] = int(metadata["step"])
    report["folded_operators"] = len(names)
    report["export_encoding"] = export_encoding
    report["fold_base"] = (
        "Dequantized runtime weights, matching the frozen training base"
    )
    atomic_json(temporary / "weights.index.json", index)
    config = json.loads((temporary / "config.json").read_text())
    config["inference_precision"] = "float32"
    config["weight_revision"] = weight_revision(
        metadata["base_signature"], args.output / "best.safetensors", export_encoding
    )
    config["weights_index_sha256"] = hashlib.sha256(
        (temporary / "weights.index.json").read_bytes()
    ).hexdigest()
    atomic_json(temporary / "config.json", config)
    atomic_json(temporary / "education.json", report)
    temporary.replace(args.destination)


def evaluate_checkpoint(args):
    """Evaluate a training checkpoint before spending time materializing its weights."""
    from safetensors import safe_open
    from recovery_data import HELD_OUT

    model = Quinella(args.directory, precision=args.precision)
    adapters = attach(model, args.rank)
    path = args.output / "best.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as saved:
        metadata = saved.metadata()
        if metadata["base_signature"] != signature(args.directory):
            raise ValueError("Evaluation checkpoint has a different base model")
    saved = load_file(str(path))
    for name, adapter in adapters.items():
        adapter.load_state_dict({key: saved[name + "." + key] for key in ("a", "b")})
    results = []
    for prompt in HELD_OUT[: args.cases]:
        stats = {}
        start = time.monotonic()
        answer = "".join(
            model.decode(
                [{"role": "user", "content": prompt}],
                args.tokens,
                0,
                0.95,
                args.seed,
                stats,
            )
        )
        row = {
            "prompt": prompt,
            "answer": answer,
            "seconds": time.monotonic() - start,
            "stats": stats,
        }
        print(json.dumps(row), flush=True)
        results.append(row)
        atomic_json(
            args.output / args.results,
            {"selected_step": int(metadata["step"]), "answers": results},
        )


def run(args):
    """Complete a bounded education run, export, audit, generate, and optionally install."""
    import gc
    import subprocess
    from audit_child import audit
    from recover_child import evaluate_generation

    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / "run-status.json"
    status = {
        "status": "running",
        "stage": "training",
        "parameters": json.loads((args.directory / "config.json").read_text())[
            "parameters"
        ],
        "conversation_ready": False,
        "target_steps": args.steps,
        "destination": str(args.destination.resolve()),
    }
    atomic_json(status_path, status)
    try:
        import urllib.request
        import urllib.error

        request = urllib.request.Request(
            "http://127.0.0.1:8082/v1/unload",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                response.read()
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ConnectionRefusedError):
                raise
        train(args)
        gc.collect()
        torch.cuda.empty_cache()
        status["stage"] = "export"
        atomic_json(status_path, status)
        fold(args)
        status["stage"] = "integrity_check"
        atomic_json(status_path, status)
        audit(args.destination)
        status["stage"] = "generation_tests"
        atomic_json(status_path, status)
        from types import SimpleNamespace

        evaluate_generation(
            SimpleNamespace(
                directory=args.destination,
                data=args.data,
                tokens=args.tokens,
                results="educated-generation.json",
            )
        )
        gc.collect()
        torch.cuda.empty_cache()
        if args.install_openwebui:
            status["stage"] = "install_experimental_checkpoint"
            atomic_json(status_path, status)
            subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(Path(__file__).resolve().parent / "install-openwebui.ps1"),
                    "-Directory",
                    str(args.destination.resolve()),
                ],
                check=True,
            )
        status.update(
            status="complete",
            stage="awaiting_output_review",
            note="Training and execution finished. Conversation quality requires reviewing educated-generation.json.",
        )
        atomic_json(status_path, status)
    except Exception as error:
        status.update(status="failed", error=str(error))
        atomic_json(status_path, status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "fold", "evaluate", "run"))
    parser.add_argument(
        "--directory", type=Path, default=Path("artifacts/quinella-27b")
    )
    parser.add_argument("--data", type=Path, default=Path("artifacts/recovery"))
    parser.add_argument("--curriculum", type=Path)
    parser.add_argument("--curriculum-weight", type=float, default=0.5)
    parser.add_argument("--sequence-limit", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("artifacts/education"))
    parser.add_argument(
        "--destination", type=Path, default=Path("artifacts/quinella-27b-educated")
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument(
        "--precision", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    parser.add_argument("--export-encoding", choices=("fp16", "q4"), default="fp16")
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--validate-every", type=int, default=25)
    parser.add_argument("--validation-cases", type=int, default=3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=576918)
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--results", default="generation.json")
    parser.add_argument("--install-openwebui", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.steps,
            args.rank,
            args.validate_every,
            args.validation_cases,
            args.patience,
        )
        < 1
    ):
        parser.error("Counts must be positive")
    if not 0 <= args.curriculum_weight < 1:
        parser.error(
            "The curriculum weight must leave a positive contribution for both parents"
        )
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    with gpu_job(args.directory, args.action):
        {"train": train, "fold": fold, "evaluate": evaluate_checkpoint, "run": run}[
            args.action
        ](args)


if __name__ == "__main__":
    main()
