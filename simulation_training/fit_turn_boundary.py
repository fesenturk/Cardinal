"""Fit an optional linear turn-ending logit correction on an existing local resident."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

if __package__:
    from .hf_backend import load_adapter
    from .run import digest, dump
else:
    from hf_backend import load_adapter
    from run import digest, dump


@torch.inference_mode()
def observe(adapter, row):
    prompt, answers, state = adapter.encode_pair(row)
    tokens = answers[0]
    closing = adapter.preferred_end_positions(row["messages"], tokens)
    if not closing:
        raise ValueError(f"No template stop in preferred reply {row['id']}")
    # A token after the first valid stop is never visited in free decoding.
    end = closing[0]
    if end < 1:
        raise ValueError("The gold dialogue must contain a nonempty spoken answer")
    captured = []
    hook = adapter.model.get_output_embeddings().register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach().cpu().float())
    )
    try:
        logits = adapter._logits(prompt + tokens[:end], state).detach().float().cpu()
    finally:
        hook.remove()
    length = end + 1
    hidden = captured[0][0, -length:].clone()
    scores = logits[-length:]
    stop = tokens[end]
    highest_stop = scores[:, stop].clone()
    scores[:, stop] = -torch.inf
    # Exact greedy threshold against every competing token in the model vocabulary.
    margin = highest_stop - scores.max(1).values
    return dict(
        id=row["id"],
        split=row["split"],
        group=row["group"],
        hidden=hidden,
        margin=margin,
        stop=stop,
        length=length,
    )


def assemble(paths):
    hidden = torch.cat([p["hidden"] for p in paths])
    margin = torch.cat([p["margin"] for p in paths])
    lengths = torch.tensor([p["length"] for p in paths])
    owner = torch.repeat_interleave(torch.arange(len(paths)), lengths)
    first = lengths.cumsum(0) - lengths
    is_start = torch.zeros(len(hidden), dtype=torch.bool)
    is_start[first] = True
    end = torch.zeros_like(is_start)
    end[lengths.cumsum(0) - 1] = True
    replay = torch.tensor([r["group"] == "replay" for r in paths])[owner]
    return hidden, margin, is_start, end, replay


def measure(margin, blank, terminal, replay):
    stops = margin > 0
    return dict(
        correct_ends=int(stops[terminal].sum()),
        gold_ends=int(terminal.sum()),
        premature=int(stops[~terminal].sum()),
        nonterminal=int((~terminal).sum()),
        blank=int(stops[blank].sum()),
        replay_premature=int((stops & replay & ~terminal).sum()),
        mean_end_margin=float(margin[terminal].mean()),
    )


def calibrate(train, validation):
    x, base, blank, end, replay = assemble(train)
    vx, vb, vblank, vend, vreplay = assemble(validation)
    mean = x.mean(0)
    scale = (x - mean).square().mean(0).sqrt().clamp_min(0.05)
    x = (x - mean) / scale
    vx = (vx - mean) / scale
    weight = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.AdamW([weight, bias], lr=0.012, weight_decay=0.04)
    incumbent = measure(vb, vblank, vend, vreplay)
    best_key = None
    best = None
    for step in range(201):
        with torch.no_grad():
            if step % 5 == 0:
                for strength in (0.35, 0.5, 0.65, 0.8, 1.0):
                    current = measure(
                        vb + strength * (vx @ weight + bias), vblank, vend, vreplay
                    )
                    if (
                        current["blank"] > incumbent["blank"]
                        or current["replay_premature"] > incumbent["replay_premature"]
                        or current["premature"] > incumbent["premature"]
                    ):
                        continue
                    key = (
                        current["correct_ends"],
                        -current["premature"],
                        -float((strength * (vx @ weight + bias)).square().mean()),
                    )
                    if best_key is None or key > best_key:
                        best_key = key
                        physical = (strength * weight / scale).clone()
                        intercept = (strength * bias - physical @ mean).clone()
                        best = (step, strength, physical, intercept, current)
        delta = x @ weight + bias
        margin = base + delta
        # The blank prefix also protects the first spoken token, including its polarity.
        loss = (
            0.55 * F.softplus(2 - margin[end]).mean()
            + 0.27 * F.softplus(3 + margin[~end]).mean()
            + 0.09 * F.softplus(5 + margin[blank]).mean()
            + 0.09 * F.softplus(4 + margin[replay & ~end]).mean()
            + 0.0015 * delta[~end].square().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    step, strength, weight, bias, selected = best
    report = dict(
        step=step,
        strength=strength,
        incumbent=incumbent,
        selected=selected,
        fit_selection="Maximize validation gold turn endings with no additional premature, blank, or replay stops",
    )
    return weight[None].contiguous(), bias[None].contiguous(), report


@contextmanager
def intervene(adapter, ids, weight, bias):
    def add(_module, inputs, scores):
        result = scores.clone()
        change = inputs[0].float() @ weight.to(inputs[0].device).T + bias.to(
            inputs[0].device
        )
        result[..., ids] += change.to(result.dtype)
        return result

    handle = adapter.model.get_output_embeddings().register_forward_hook(add)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def turns(adapter, controls, budget):
    out = []
    for row in controls:
        result = adapter.generate_result(
            row["messages"], row.get("state"), max_new_tokens=budget
        )
        out.append(dict(id=row["id"], group=row["group"], **result))
    return out


def run(source, destination, device, budget, *, compare_before_dialogue=False):
    if destination.exists() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose an unused output directory outside the parent run")
    if device == "cpu":
        torch.set_num_threads(4)
    report = json.loads((source / "run.json").read_text(encoding="utf8"))
    model = (source / report["source"]["directory"]).resolve()
    previous = source / "adapter"
    dataset = source / "preferences.jsonl"
    if digest(dataset) != report["preferences_sha256"]:
        raise ValueError("The prepared training file does not match its checksum")
    rows = [
        json.loads(s)
        for s in dataset.read_text(encoding="utf8").splitlines()
        if s.strip()
    ]
    if set(r["split"] for r in rows) != {"train", "validation"}:
        raise ValueError("Expected only public training and validation splits")
    for name, expected in report["adapter_files"].items():
        if digest(previous / name) != expected:
            raise ValueError("The source adapter has changed")
    if (previous / "turn_boundary.safetensors").is_file() != (
        "turn_boundary.safetensors" in report["adapter_files"]
    ):
        raise ValueError("A turn boundary is missing or was added after the saved fit")
    adapter = load_adapter(previous, device=device, model=model)
    paths = [observe(adapter, row) for row in rows]
    ids = torch.tensor(sorted({p["stop"] for p in paths}), dtype=torch.long)
    if len(ids) != 1:
        raise ValueError(
            "This trainer fits one model-specific assistant turn delimiter"
        )
    train = [p for p in paths if p["split"] == "train"]
    validation = [p for p in paths if p["split"] == "validation"]
    weight, bias, fit = calibrate(train, validation)
    print(json.dumps(fit), flush=True)
    # All free controls are public validation rows; they do not update weights.
    controls = [r for r in rows if r["split"] == "validation"]
    before = turns(adapter, controls, budget)
    with intervene(adapter, ids.tolist(), weight, bias):
        after = turns(adapter, controls, budget)
    if adapter.boundary is not None:
        old_ids, old_weight, old_bias = (
            value.detach().cpu() for value in adapter.boundary
        )
        all_ids = torch.unique(torch.cat([old_ids, ids]), sorted=True)
        merged_weight = weight.new_zeros(len(all_ids), weight.shape[1])
        merged_bias = bias.new_zeros(len(all_ids))
        for token_ids, w, b in ((old_ids, old_weight, old_bias), (ids, weight, bias)):
            indexes = torch.searchsorted(all_ids, token_ids)
            merged_weight.index_add_(0, indexes, w)
            merged_bias.index_add_(0, indexes, b)
        ids, weight, bias = all_ids, merged_weight, merged_bias
    for label, seq in (("incumbent", before), ("candidate", after)):
        fit[label + "_free"] = dict(
            turns=len(seq),
            stopped=sum(q["finish_reason"] == "stop" for q in seq),
            blank=sum(not q["text"].strip() for q in seq),
            mean_generated_tokens=sum(q["generated_tokens"] for q in seq) / len(seq),
        )
    fit.update(
        train_paths=len(train),
        validation_paths=len(validation),
        stop_ids=ids.tolist(),
        training_states=sum(p["length"] for p in train),
        validation_states=sum(p["length"] for p in validation),
        validation_replies=[
            dict(incumbent=a, candidate=b) for a, b in zip(before, after)
        ],
        transform="logits[...,ids] += hidden.float() @ weight.T + bias",
        generation_budget=budget,
        parent_run_sha256=digest(source / "run.json"),
        parent_adapter_sha256=digest(previous / "adapter.safetensors"),
        trainer_sha256=digest(Path(__file__)),
    )
    inherited_boundary = previous / "turn_boundary.safetensors"
    if inherited_boundary.is_file():
        fit["parent_boundary_sha256"] = digest(inherited_boundary)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "run"
        stage.mkdir()
        shutil.copytree(previous, stage / "adapter")
        shutil.copy2(dataset, stage / "preferences.jsonl")
        output = stage / "adapter/turn_boundary.safetensors"
        save_file(dict(ids=ids, weight=weight, bias=bias), str(output))
        fit["head_sha256"] = digest(output)
        dump(stage / "turn-boundary-training.json", fit)
        if compare_before_dialogue:
            shutil.copy2(source / "run.json", stage / "dialogue-fit.json")
            report["dialogue_fit_receipt"] = dict(
                file="dialogue-fit.json", sha256=fit["parent_run_sha256"]
            )
        if not compare_before_dialogue:
            report["parent_adapter"] = dict(
                directory=str(previous.resolve()),
                config_sha256=digest(previous / "adapter_config.json"),
                weights_sha256=digest(previous / "adapter.safetensors"),
            )
            if inherited_boundary.is_file():
                report["parent_adapter"]["boundary_sha256"] = fit[
                    "parent_boundary_sha256"
                ]
        elif report.get("parent_adapter"):
            parent = report["parent_adapter"]
            parent["directory"] = str((source / parent["directory"]).resolve())
        report["source"]["directory"] = str(model)
        report["adapter_files"][output.name] = fit["head_sha256"]
        report["turn_boundary"] = dict(
            file=output.name,
            receipt="turn-boundary-training.json",
            receipt_sha256=digest(stage / "turn-boundary-training.json"),
        )
        report["status"] = (
            "candidate awaiting independent generated-conversation evaluation"
        )
        dump(stage / "run.json", report)
        stage.rename(destination)
    print(
        json.dumps(
            {k: fit[k] for k in ("head_sha256", "incumbent_free", "candidate_free")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--tokens", type=int, default=36)
    args = cli.parse_args()
    run(args.source.resolve(), args.destination.resolve(), args.device, args.tokens)
