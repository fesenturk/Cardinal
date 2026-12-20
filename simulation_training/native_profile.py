"""Fit the native expression and physiological readouts of a local coupled-text checkpoint."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from simulation_training.run import digest, prepare


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    temp.replace(path)


def verified(path):
    report = json.loads((path / "native-profile-fit.json").read_text(encoding="utf8"))
    for name, expected in report["candidate_files"].items():
        if Path(name).name != name or digest(path / name) != expected:
            raise ValueError(f"Native candidate file failed checksum: {name}")
    return report


def paired_generator(path, device="auto", *, loader=None):
    if device not in ("auto", "cuda") and loader is None:
        raise ValueError("The packed native runtime requires CUDA")
    report = verified(path)
    source = (path / Path(report["source"])).resolve()
    for name, expected in report["source_files"].items():
        if Path(name).name != name or digest(source / name) != expected:
            raise ValueError(f"Native source file failed checksum: {name}")
    model, _ = (loader or open_model)(source, report["cache_gib"])
    config = json.loads((path / "config.json").read_text(encoding="utf8"))
    original = (model.config, model.expression, model.somatic)
    model_device = model.bias.device.type
    modified = (
        config,
        load_file(str(path / config["expression_weights"]), device=model_device),
        load_file(str(path / config["somatic_weights"]), device=model_device),
    )
    names = (report["checkpoint_alias"] + "-reference", report["checkpoint_alias"])
    fingerprint = hashlib.sha256(
        json.dumps(report["source_files"], sort_keys=True).encode()
    ).hexdigest()
    fingerprints = {
        names[0]: fingerprint,
        names[1]: digest(path / "native-profile-fit.json"),
    }

    @torch.inference_mode()
    def generate(
        alias, messages, state, limit, *, temperature=0.0, top_p=0.95, seed=42
    ):
        if alias not in names or not 0 < limit <= model.config["context"]:
            raise ValueError("Unknown native model alias or unsupported token budget")
        if state is not None and (
            not isinstance(state, dict) or set(state) - set(config["somatic_channels"])
        ):
            raise ValueError("Unknown native physiological channel")
        try:
            model.config, model.expression, model.somatic = (
                modified if alias == names[1] else original
            )
            values = (
                [float(state.get(k, 0.0)) for k in config["somatic_channels"]]
                if state
                else None
            )
            model.set_physiology(values)
            stats = {}
            words = "".join(
                model.decode(messages, limit, temperature, top_p, seed, stats)
            )
            return dict(
                text=words,
                finish_reason=stats["stop"],
                generated_tokens=stats["completion_tokens"],
            )
        finally:
            model.set_physiology(None)
            model.config, model.expression, model.somatic = original

    return names, fingerprints, generate


def open_model(source, budget):
    if (
        json.loads((source / "config.json").read_text(encoding="utf8")).get(
            "architecture"
        )
        != "cardinal-coupled-text-v1"
    ):
        raise ValueError("Expected a cardinal-coupled-text-v1 native checkpoint")
    sys.path.insert(0, str(source))
    try:
        runtime = importlib.import_module("cardinal_model")
        if Path(runtime.__file__).resolve().parent != source:
            raise ValueError(
                "Start the native fit in a fresh interpreter to load the specified checkpoint runtime"
            )
        if not all(
            hasattr(runtime.Cardinal, method)
            for method in ("features", "readout", "set_physiology")
        ):
            raise ValueError(
                "This source runtime does not implement native expression and somatic readouts"
            )
        return runtime.Cardinal(source, budget), runtime.EOS
    finally:
        sys.path.pop(0)


def package_native(root, destination, qualification=None):
    report = verified(root)
    source = (root / Path(report["source"])).resolve()
    if (
        destination.exists()
        or destination.is_relative_to(root)
        or destination.is_relative_to(source)
    ):
        raise ValueError(
            "Choose an unused destination outside the native training and source directories"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "bundle"
        reference = stage / "reference"
        reference.mkdir(parents=True)
        for name in report["candidate_files"]:
            shutil.copy2(root / name, stage / name)
        for name, expected in report["source_files"].items():
            if Path(name).name != name or digest(source / name) != expected:
                raise ValueError(f"Native reference checksum mismatch at {name}")
            if report["candidate_files"].get(name) == expected:
                try:
                    os.link(stage / name, reference / name)
                except OSError:
                    shutil.copy2(stage / name, reference / name)
            else:
                shutil.copy2(source / name, reference / name)
            if digest(reference / name) != expected:
                raise ValueError(f"Copied native reference differs at {name}")
        original = digest(root / "native-profile-fit.json")
        if qualification:
            receipt = json.loads(qualification.read_text(encoding="utf8"))
            compared = qualification.with_name("comparison.json")
            if (
                receipt.get("qualified") is not True
                or receipt.get("manifest_sha256") != original
                or receipt.get("comparison_sha256") != digest(compared)
            ):
                raise ValueError(
                    "Native qualification does not match the fitted checkpoint and comparison"
                )
            shutil.copy2(qualification, stage / "qualification.json")
            shutil.copy2(compared, stage / "comparison.json")
        report.update(source="reference", source_run_sha256=original)
        atomic_json(stage / "native-profile-fit.json", report)
        verified(stage)
        stage.rename(destination)
    return destination


def random_basis(width, rank, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(
        torch.randn(width, min(rank, width), generator=generator), mode="reduced"
    ).Q.contiguous()


def prior_rows(head, name, ids, shape):
    result = torch.zeros((len(ids), *shape), dtype=torch.float32)
    if head is not None:
        values = head[name].detach().cpu()
        index = {v: i for i, v in enumerate(head["ids"].tolist())}
        for j, token in enumerate(ids):
            if token in index:
                result[j] = values[index[token]]
    return result


@torch.inference_mode()
def capture(model, eos, records, channels, expression_basis, somatic_basis):
    rows = []
    for row in records:
        good = model.tokenizer.encode(row["chosen"]) + [eos]
        bad = model.tokenizer.encode(row["rejected"]) + [eos]
        divergence = next(
            (i for i, (a, b) in enumerate(zip(good, bad)) if a != b), None
        )
        if divergence is None:
            raise ValueError(f"Indistinguishable native token sequences at {row['id']}")
        messages = row["messages"]
        cache = model.new_cache(messages)
        encoded = model.prompt(messages) + good[:divergence]
        if len(encoded) + cache.get("initial_positions", 0) >= model.config["context"]:
            raise ValueError(f"Native context limit exceeded at {row['id']}")
        values = row.get("state") or {}
        if set(values) - set(channels):
            raise ValueError(f"Unknown physiological channel at {row['id']}")
        state = torch.tensor(
            [values.get(axis, 0.0) for axis in channels], dtype=torch.float32
        )
        model.set_physiology(state.tolist() if values else None)
        hidden = model.features(encoded, cache)
        scores = model.readout(hidden, cache)
        preferred, rejected = good[divergence], bad[divergence]
        margin = float(scores[preferred] - scores[rejected])
        if (
            not torch.isfinite(scores[[preferred, rejected]]).all()
            or not torch.isfinite(hidden).all()
        ):
            raise ValueError(
                f"Nonfinite native activation or preference score at {row['id']}"
            )
        if "distilled" in cache:
            d = model.distilled
            z = (hidden * d["inverse_scale"] - d["center"]) @ d["basis"]
            hidden = hidden + cache["distilled"] * (z @ d["projection"] + d["shift"])
        hidden = hidden[0].cpu().float()
        state = state / state.norm().clamp_min(1.0)
        # A newly installed expression gate has zero weights and bias, giving .5.
        gate = float(cache["expression"].item()) if "expression" in cache else 0.5
        rows.append(
            dict(
                id=row["id"],
                group=row["group"],
                split=row["split"],
                weight=row["weight"],
                **{k: row[k] for k in ("family", "birth_key") if k in row},
                good=preferred,
                bad=rejected,
                margin=margin,
                expression=(hidden @ expression_basis) * gate,
                somatic=torch.outer(state, hidden @ somatic_basis).flatten(),
            )
        )
    model.set_physiology(None)
    return rows


def fit(rows, somatic, config):
    train = torch.tensor([r["split"] == "train" for r in rows])
    ids = sorted({r[k] for r in rows if r["split"] == "train" for k in ("good", "bad")})
    ix = {token: i + 1 for i, token in enumerate(ids)}
    good, bad = [torch.tensor([ix.get(r[k], 0) for r in rows]) for k in ("good", "bad")]
    x = torch.stack([r["expression"] for r in rows])
    s = torch.stack([r["somatic"] for r in rows])
    base = torch.tensor([r["margin"] for r in rows])
    weights = torch.tensor([r["weight"] for r in rows])
    if __package__:
        from .individuality import targets
    else:
        from individuality import targets
    offsets, individuals = targets(rows, base)
    personal = torch.tensor([r["group"] == "individuality" for r in rows])
    individual_target = base + base.new_tensor(offsets)
    de = torch.nn.Parameter(torch.zeros(len(ids), x.shape[1]))
    ds = torch.nn.Parameter(torch.zeros(len(ids), s.shape[1]))
    prior = prior_rows(somatic, "weight", ids, (s.shape[1],))

    def update(indices):
        present = (indices > 0).float()
        indices = (indices - 1).clamp_min(0)
        raw = (prior[indices] * s).sum(1)
        body = (raw + (ds[indices] * s).sum(1)).clamp(-9.0, 9.0) - raw.clamp(-9.0, 9.0)
        return present * ((de[indices] * x).sum(1) + body)

    def measure():
        margins = base + update(good) - update(bad)
        losses = torch.where(
            personal, (margins - individual_target).square(), F.softplus(-margins)
        )
        return (
            (losses[train] * weights[train]).mean(),
            (losses[~train] * weights[~train]).mean(),
            margins,
        )

    opt = torch.optim.Adam((de, ds), lr=float(config.get("native_lr", 0.015)))
    with torch.no_grad():
        before, old_validation, _ = measure()
    best = float(old_validation)
    best_weights = (de.detach().clone(), ds.detach().clone())
    selected = 0
    for step in range(1, int(config.get("native_steps", 80)) + 1):
        objective = measure()[0] + float(config.get("native_l2", 0.01)) * (
            de.square().mean() + ds.square().mean()
        )
        opt.zero_grad()
        objective.backward()
        opt.step()
        with torch.no_grad():
            valid = float(measure()[1])
            if valid < best:
                best = valid
                selected = step
                best_weights = (de.detach().clone(), ds.detach().clone())
    with torch.no_grad():
        de.copy_(best_weights[0])
        ds.copy_(best_weights[1])
        after, _, margins = measure()
    groups = {}
    for group in sorted({r["group"] for r in rows}):
        groups[group] = {}
        for split in ("train", "validation"):
            mask = torch.tensor(
                [r["group"] == group and r["split"] == split for r in rows]
            )
            groups[group][split] = dict(
                count=int(mask.sum()),
                total_weight=float(weights[mask].sum()),
                preferred_before=int((base[mask] > 0).sum()),
                preferred_after=int((margins[mask] > 0).sum()),
            )
    return (
        ids,
        *best_weights,
        dict(
            objective="domain-balanced logistic preference at the first unequal native token; EOS eligible",
            train_before=float(before),
            train_after=float(after),
            validation_before=float(old_validation),
            validation_after=best,
            selected_step=selected,
            groups=groups,
            individuality=individuals,
        ),
    )


def merged(head, field, ids, update):
    original = head["ids"].cpu().tolist() if head is not None else []
    union = sorted(set(original).union(ids))
    values = prior_rows(head, field, union, tuple(update.shape[1:]))
    index = {token: i for i, token in enumerate(union)}
    values[torch.tensor([index[token] for token in ids])] += update
    return dict(
        ids=torch.tensor(union, dtype=torch.long), **{field: values.contiguous()}
    )


def train_native(profile_path, source, destination, alias=None, *, loader=open_model):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError(
            "Choose an unused destination outside the native source checkpoint"
        )
    profile, records, receipt = prepare(Path(profile_path).resolve())
    settings = profile.get("training", {})
    source_before = {
        p.name: digest(p)
        for p in sorted(source.iterdir())
        if p.is_file() and p.name != "native-profile-fit.json"
    }
    cache_gib = float(settings.get("native_cache_gib", 9.2))
    model, eos = loader(source, cache_gib)
    if model.config["architecture"] != "cardinal-coupled-text-v1":
        raise ValueError("Unsupported native graph")
    if model.expression is None and getattr(model, "pragmatic", None) is not None:
        raise ValueError(
            "This source has a pragmatic head without an expression gate; its activation must be preserved separately"
        )
    from cardinal_regulation import AXES

    channels = list(model.config.get("somatic_channels", AXES))
    if "shared_lexical_width" in model.config:
        width = model.config["shared_lexical_width"]
    else:
        width = sum(model.config["widths"])
    seed = int(settings.get("seed", 971))
    if __package__:
        from .individuality import self_chosen
    else:
        from individuality import self_chosen

    def sample_own(prompt, draw_seed):
        stats = {}
        reply = "".join(
            model.decode(
                [dict(role="user", content=prompt)],
                min(48, model.config["context"] // 2),
                0.85,
                0.92,
                draw_seed,
                stats,
            )
        )
        return dict(
            text=reply,
            finish_reason=stats["stop"],
            generated_tokens=stats["completion_tokens"],
        )

    authored, source_choices = self_chosen(records, sample_own)
    records = [*records, *authored]
    rank = int(settings.get("native_rank", 8))
    if not 1 <= rank <= width:
        raise ValueError("native_rank must fit the native hidden width")
    eb = random_basis(width, rank, seed)
    sb = (
        model.somatic["basis"].detach().cpu()
        if model.somatic is not None
        else random_basis(width, rank, seed + 1)
    )
    rows = capture(model, eos, records, channels, eb, sb)
    ids, de, ds, stats = fit(rows, model.somatic, settings)
    stats["self_authored"] = source_choices
    expr = merged(model.expression, "delta", ids, de @ eb.T)
    if model.expression is None:
        embed_width = width
        expr.update(weight=torch.zeros(1, 3 * embed_width), bias=torch.zeros(1))
    else:
        expr.update(
            {k: v.detach().cpu() for k, v in model.expression.items() if k not in expr}
        )
    som = merged(model.somatic, "weight", ids, ds)
    som["basis"] = sb.contiguous()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "checkpoint"
        stage.mkdir()
        for path in source.iterdir():
            if path.is_file() and path.name not in (
                "config.json",
                "native-profile-fit.json",
                "profile-expression.safetensors",
                "profile-somatic.safetensors",
            ):
                try:
                    os.link(path, stage / path.name)
                except OSError:
                    shutil.copy2(path, stage / path.name)
        config = dict(model.config)
        config.update(
            model_id=alias or profile["resident"],
            display_name=profile["resident"],
            somatic_channels=channels,
            expression_weights="profile-expression.safetensors",
            somatic_weights="profile-somatic.safetensors",
        )
        for name, head in (("expression", expr), ("somatic", som)):
            previous = int(model.config.get(name + "_parameters", 0))
            config[name + "_parameters"] = sum(
                v.numel() for v in head.values() if v.is_floating_point()
            )
            if "parameters" in config:
                config["parameters"] += config[name + "_parameters"] - previous
            save_file(head, str(stage / config[name + "_weights"]))
            actual = load_file(str(stage / config[name + "_weights"]))
            if actual.keys() != head.keys() or any(
                not torch.equal(actual[k], head[k]) for k in head
            ):
                raise RuntimeError("Native readout export differs from the fit")
        atomic_json(stage / "config.json", config)
        outputs = {p.name: digest(p) for p in sorted(stage.iterdir()) if p.is_file()}
        original_files = {
            p.name: (
                outputs[p.name]
                if p.name in outputs and (stage / p.name).samefile(p)
                else digest(p)
            )
            for p in sorted(source.iterdir())
            if p.is_file() and p.name != "native-profile-fit.json"
        }
        if original_files != source_before:
            raise RuntimeError("The native source changed during fitting")
        receipt.update(
            source=str(source),
            source_files=original_files,
            checkpoint_alias=config["model_id"],
            cache_gib=cache_gib,
            status="native candidate awaiting independent generated-conversation evaluation",
            candidate_files=outputs,
            fit=stats,
            scope="native packed text graph; complete generated replies require a separate held-out comparison",
        )
        atomic_json(stage / "native-profile-fit.json", receipt)
        stage.rename(destination)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--alias")
    args = parser.parse_args()
    outcome = train_native(args.profile, args.checkpoint, args.output, args.alias)
    print(json.dumps(outcome["fit"], indent=2))
