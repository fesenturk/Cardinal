"""Prepare a balanced in-world preference dataset and fit a local model after fusion."""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile


HERE = Path(__file__).resolve().parent
DOMAINS = {"identity", "perspective", "emotion", "agency", "replay"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def expand(text, profile):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Every utterance must contain text")
    for name in ("resident", "place"):
        text = text.replace("{{" + name + "}}", profile[name])
    if "{{" in text or "}}" in text:
        raise ValueError("Unknown curriculum placeholder")
    return text.strip()


def conversation_key(messages):
    return tuple(
        (m["role"], " ".join(m["content"].casefold().split())) for m in messages
    )


def audit_template(config):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"], local_files_only=True, trust_remote_code=False
    )
    original = tokenizer.chat_template
    selected = config.get("chat_template") or tokenizer.get_chat_template()
    marker = "ResidentAuditMarker7291"
    question = {"role": "user", "content": marker}

    def render(template, messages):
        return tokenizer.apply_chat_template(
            messages, chat_template=template, tokenize=False, add_generation_prompt=True
        )

    source = render(tokenizer.get_chat_template(), [question]) if original else None
    user_only = render(selected, [question])
    if user_only.count(marker) != 1:
        raise ValueError("The model template lost or duplicated the input turn")
    reason = (
        "profile-supplied token format"
        if config.get("chat_template")
        else "model token format"
    )
    # Some model templates inject a prose system instruction into every user-only
    # turn. Detect text that disappears when the first system message is empty.
    # Wrapping that template keeps its role delimiters and supplies zero instruction text.
    try:
        empty = render(selected, [{"role": "system", "content": ""}, question])
    except Exception as exc:
        if type(exc).__module__.split(".")[0] != "jinja2" and not isinstance(
            exc, ValueError
        ):
            raise
        empty = None
    if empty is not None:
        normal_prefix, blank_prefix = (s.split(marker)[0] for s in (user_only, empty))
        diff = SequenceMatcher(None, normal_prefix, blank_prefix, autojunk=False)
        removed = " ".join(
            normal_prefix[x:y]
            for tag, x, y, _, _ in diff.get_opcodes()
            if tag in ("delete", "replace")
        )
        if len(re.findall(r"\b[^\W\d_]+\b", removed)) >= 4:
            wrapper = "{% if messages and messages[0]['role'] != 'system' %}{% set messages = [{'role':'system','content':''}] + messages %}{% endif %}"
            selected = wrapper + selected
            if render(selected, [question]) != empty:
                raise ValueError(
                    "Template default could not be isolated. Supply a token-format-only chat_template"
                )
            reason = "empty instruction prevents the source template from adding implicit prose"
    config["chat_template"] = selected
    return dict(
        source_user_only=source,
        effective_user_only=render(selected, [question]),
        selection=reason,
        effective_sha256=hashlib.sha256(selected.encode()).hexdigest(),
    )


def prepare(profile_path):
    profile = json.loads(profile_path.read_text(encoding="utf8"))
    for name in ("resident", "place"):
        if not isinstance(profile.get(name), str) or not profile[name].strip():
            raise ValueError(f"The profile requires a nonempty {name}")
    curriculum = (
        (profile_path.parent / profile["curriculum"]).resolve()
        if "curriculum" in profile
        else HERE / "curriculum.jsonl"
    )
    states = profile.get("states", {})
    records, prompts, inputs, identifiers = [], {}, set(), set()
    counts = {split: Counter() for split in ("train", "validation")}
    contrasts = defaultdict(list)
    for line in curriculum.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        group, split, ident = row["group"], row["split"], row["id"]
        if (
            split not in counts
            or not isinstance(group, str)
            or not group
            or not isinstance(ident, str)
            or not ident
            or ident in identifiers
        ):
            raise ValueError(f"Invalid split, group, or duplicate id at {ident!r}")
        messages = [
            {"role": m["role"], "content": expand(m["content"], profile)}
            for m in row["messages"]
        ]
        if len(messages) % 2 != 1 or any(
            m["role"] != ("assistant" if i % 2 else "user")
            for i, m in enumerate(messages)
        ):
            raise ValueError(
                f"Expected alternating dialogue ending in the visitor's turn at {ident}"
            )
        key = conversation_key(messages)
        if prompts.setdefault(key, split) != split:
            raise ValueError(f"Training/validation dialogue overlap at {ident}")
        chosen, rejected = (
            expand(row[name], profile) for name in ("chosen", "rejected")
        )
        if chosen.casefold() == rejected.casefold():
            raise ValueError(f"Indistinguishable alternatives at {ident}")
        state = row.get("state")
        if isinstance(state, str):
            state = states[state]
        if state is not None:
            if (
                not isinstance(state, dict)
                or not state
                or not all(
                    isinstance(k, str)
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(v)
                    for k, v in state.items()
                )
            ):
                raise ValueError(f"Expected finite named numerical state at {ident}")
        state_key = json.dumps(state, sort_keys=True)
        if (key, state_key) in inputs:
            raise ValueError(f"Duplicate input or conflicting preference at {ident}")
        inputs.add((key, state_key))
        identifiers.add(ident)
        example = dict(
            id=ident,
            group=group,
            split=split,
            messages=messages,
            chosen=chosen,
            rejected=rejected,
        )
        if state is not None:
            example["state"] = state
        if row.get("pair_id"):
            example["pair_id"] = row["pair_id"]
            contrasts[(split, example["pair_id"])].append(
                (key, state_key, chosen, rejected)
            )
        records.append(example)
        counts[split][group] += 1
    for split, distribution in counts.items():
        if (
            not DOMAINS.issubset(distribution)
            or distribution.keys() != counts["train"].keys()
        ):
            raise ValueError(
                f"{split} requires examples of every configured domain, including {sorted(DOMAINS)}"
            )
    for pair_id, pair in contrasts.items():
        if len(pair) != 2:
            raise ValueError(f"Incomplete state crossover {pair_id}")
        a, b = pair
        if a[0] != b[0] or a[1] == b[1] or a[2:] != b[2:][::-1]:
            raise ValueError(
                f"Expected identical dialogue with reversed preferences under different states at {pair_id}"
            )
    if any(not any(k[0] == split for k in contrasts) for split in counts):
        raise ValueError(
            "Include at least one paired physiological intervention in each split"
        )
    if profile.get("individuality", True):
        if __package__:
            from .individuality import records as individual_records
        else:
            from individuality import records as individual_records
        for row in individual_records(profile):
            key = conversation_key(row["messages"])
            if key in prompts or row["id"] in identifiers:
                raise ValueError("Individuality probe overlaps curriculum")
            prompts[key] = row["split"]
            identifiers.add(row["id"])
            counts[row["split"]][row["group"]] += 1
            records.append(row)
    for row in records:
        freq = counts[row["split"]]
        row["weight"] = freq.total() / (len(freq) * freq[row["group"]])
    report = dict(
        resident=profile["resident"],
        place=profile["place"],
        counts=counts,
        dialogue_count=len(prompts),
        paired_interventions=len(contrasts),
        weighting="Equal total weight per domain within each split",
        curriculum_sha256=digest(curriculum),
        profile_sha256=digest(profile_path),
        individuality_sha256=digest(HERE / "individuality.py")
        if profile.get("individuality", True)
        else None,
    )
    return profile, records, report


def run(profile_path, destination, *, fit, model_override=None):
    profile_path, destination = profile_path.resolve(), destination.resolve()
    profile, records, report = prepare(profile_path)
    config = dict(profile.get("training", {}))
    model = None
    if fit:
        value = model_override or config.get("model")
        if not value:
            raise ValueError(
                "Supply --model pointing to the local fused checkpoint or set training.model"
            )
        model = (
            model_override.resolve()
            if model_override
            else (profile_path.parent / value).resolve()
        )
        if not (model / "config.json").is_file():
            raise ValueError(f"Missing local checkpoint configuration in {model}")
        if destination.is_relative_to(model):
            raise ValueError("Choose a run directory outside the source checkpoint")
        if (
            json.loads((model / "config.json").read_text(encoding="utf8")).get(
                "architecture"
            )
            == "cardinal-coupled-text-v1"
        ):
            if __package__:
                from .native_profile import train_native
            else:
                from native_profile import train_native
            return train_native(
                profile_path, model, destination, config.get("model_alias")
            )
        config["model"] = str(model)
        if config.get("resume_from"):
            prior = (profile_path.parent / config["resume_from"]).resolve()
            config["resume_from"] = str(prior)
            report["parent_adapter"] = dict(
                directory=str(prior),
                config_sha256=digest(prior / "adapter_config.json"),
                weights_sha256=digest(prior / "adapter.safetensors"),
            )
            if (prior / "turn_boundary.safetensors").is_file():
                report["parent_adapter"]["boundary_sha256"] = digest(
                    prior / "turn_boundary.safetensors"
                )
    if destination.exists():
        raise FileExistsError(
            f"Use a new output directory; this run already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".resident-"
    ) as scratch:
        stage = Path(scratch) / "run"
        stage.mkdir()
        dataset = stage / "preferences.jsonl"
        dataset.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
            encoding="utf8",
        )
        report["preferences_sha256"] = digest(dataset)
        if fit:
            if __package__:
                from .hf_backend import train
            else:
                from hf_backend import train
            report["template"] = audit_template(config)
            source_files = sorted(
                p
                for p in model.iterdir()
                if p.is_file()
                and p.suffix
                in {
                    ".safetensors",
                    ".bin",
                    ".json",
                    ".model",
                    ".txt",
                    ".jinja",
                    ".tiktoken",
                }
            )
            differences = {}
            for path in source_files:
                stat = path.stat()
                differences[path.name] = [stat.st_size, stat.st_mtime_ns, digest(path)]
            report["source"] = dict(directory=str(model), files=differences)
            adapter = stage / "adapter"
            report["fit"] = train(config, records, adapter)
            for path in source_files:
                stat = path.stat()
                if [stat.st_size, stat.st_mtime_ns] != differences[path.name][:2]:
                    raise RuntimeError(
                        f"The input checkpoint changed during training: {path.name}"
                    )
            report["adapter_files"] = {
                str(p.relative_to(adapter)): digest(p)
                for p in adapter.rglob("*")
                if p.is_file()
            }
            if not report["adapter_files"]:
                raise RuntimeError("Training produced no reloadable files")
            report["status"] = (
                "candidate awaiting independent generated-conversation evaluation"
            )
        else:
            report["status"] = "prepared dataset"
        dump(stage / "run.json", report)
        stage.rename(destination)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("profile", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        help="Local fused Transformers or cardinal-coupled-text-v1 checkpoint",
    )
    args = parser.parse_args()
    result = run(
        args.profile, args.output, fit=args.action == "train", model_override=args.model
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "counts": result["counts"],
                "output": str(args.output.resolve()),
            }
        )
    )
