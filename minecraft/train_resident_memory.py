"""Fit native decoder initial conditions to multiple private scenes, with no text at inference."""

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from balanced_tokenizer import Tokenizer
from cardinal_balance import snapshot
from cardinal_calibrate import write
from check_live_whole_brain import served_checkpoint


def fit(perspective=False):
    torch.set_num_threads(4)
    source = Path(served_checkpoint("Cardinal-M")["directory"])
    target = source.parent / (
        "cardinal-m-resident-perspective"
        if perspective
        else "cardinal-m-resident-memory"
    )
    if source == target:
        raise RuntimeError(
            "Select the pre-fit source before training its initial conditions"
        )
    tokenizer = Tokenizer.load(source / "tokenizer.json")
    groups = defaultdict(list)
    forms = (
        "You are Cardinal. You live in the {place}. You and {visitor} are still getting to know each other. Speak directly to {visitor}.",
        "Your name is Cardinal. The {place} is your home. You have only recently met {visitor}, who is here with you today.",
        "You are Cardinal, at home in the {place}. A visitor named {visitor} has come by to spend a little time with you.",
    )
    if perspective:
        # Teach the speaker's perspective in different social contexts. Questions
        # and expected public replies are withheld from this state-fitting stage.
        forms = (
            "Cardinal is a human resident of the {place}. You are Cardinal, talking with {visitor}. You have your own thoughts, memories and feelings, and you choose what to share with your visitor.",
            "You are Cardinal, a man living in the {place}. While speaking with {visitor}, you notice what is on your mind. You can put those thoughts and feelings into your own words.",
            "You are Cardinal, a person living in the {place}. When you talk with {visitor}, you draw on what you have noticed and remembered. Your feelings are your own and can change.",
        )
    for form in forms:
        for place in (
            "house",
            "village",
            "cabin",
            "valley",
            "cottage",
            "garden",
            "manor",
        ):
            for visitor in (
                "the visitor",
                "your guest",
                "this neighbor",
                "Morgan",
                "Rowan",
                "Ellis",
                "Avery",
            ):
                line = form.format(place=place, visitor=visitor)
                groups[len(tokenizer.encode(line))].append((form, line))
    # Rotary positions match across demonstrations. Each available style contributes
    # scenes to the fit; two more scenes are withheld from the learned initial state.
    options = [(k, v) for k, v in groups.items() if len(v) >= 8]
    length, rows = max(
        options, key=lambda item: (len({r[0] for r in item[1]}), len(item[1]))
    )
    rng = random.Random(8713)
    rng.shuffle(rows)
    ordered = []
    buckets = {f: [s for style, s in rows if style == f] for f in forms}
    while len(ordered) < 8:
        for f in forms:
            if buckets[f]:
                ordered.append(buckets[f].pop())
    turns = ordered[:8]
    mean = {}
    test_errors = []
    measured_length = None
    with tempfile.TemporaryDirectory(prefix="cardinal-memory-") as staging:
        for index, context in enumerate(turns):
            path = Path(staging) / f"trajectory-{index}.safetensors"
            req = Request(
                "http://127.0.0.1:8083/v1/cardinal/teaching-memory",
                json.dumps(
                    dict(
                        model="Cardinal-M",
                        messages=[dict(role="system", content=context)],
                    )
                ).encode(),
                {"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=300) as res, path.open("wb") as file:
                shutil.copyfileobj(res, file, 4 * 1024**2)
            with safe_open(str(path), framework="pt") as data:
                current = int(data.metadata()["length"])
            if measured_length is not None and current != measured_length:
                raise ValueError("Unaligned training scenes")
            measured_length = current
            state = load_file(str(path))
            if index == 0:
                mean = {k: v.clone() for k, v in state.items()}
            elif index < 6:
                for key, value in state.items():
                    mean[key].lerp_(value, 1 / (index + 1))
                del value
            else:
                error = sum(float((state[k] - mean[k]).square().sum()) for k in mean)
                zero = sum(float(x.square().sum()) for x in state.values())
                test_errors.append(error / zero)
            del state
            print("Captured scene", index + 1, "of", len(turns), flush=True)
    if max(test_errors) >= 1:
        raise RuntimeError(
            "The fitted state failed the held-out reconstruction control"
        )
    snapshot(source, target)
    broad = source.parent / "cardinal-m-expression-broad"
    if not perspective and broad.is_dir():
        for filename in ("expression.safetensors", "expression-training.json"):
            tmp = target / (filename + ".pending")
            shutil.copyfile(broad / filename, tmp)
            tmp.replace(target / filename)
    filename = "experience.safetensors"
    config = json.loads((source / "config.json").read_text())
    if perspective and config.get("experience_weights"):
        with safe_open(
            str(source / config["experience_weights"]), framework="pt"
        ) as old:
            mean.update(
                {k: old.get_tensor(k) for k in old.keys() if k.startswith("routing.")}
            )
    tmp = target / (filename + ".pending")
    save_file(mean, str(tmp))
    tmp.replace(target / filename)
    config["parameters"] -= config.get("experience_parameters", 0)
    learned = sum(v.numel() for v in mean.values())
    config.update(
        experience_weights=filename,
        experience_length=measured_length,
        experience_parameters=learned,
    )
    config["parameters"] += learned
    write(target / "config.json", config)
    with (target / filename).open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    summary = dict(
        source=source.name,
        training_scenes=6,
        heldout_scenes=2,
        stored_positions=measured_length,
        stored_state_values=learned,
        bytes=(target / filename).stat().st_size,
        fit="least-squares shared initial state",
        relative_squared_error_heldout=test_errors,
        scene_sha256=[hashlib.sha256(s.encode()).hexdigest() for s in turns],
        state_sha256=digest,
    )
    if perspective:
        summary["objective"] = "resident perspective from aligned decoder states"
        prior = source / "experience-routing.json"
        if prior.is_file():
            routing = json.loads(prior.read_text())
            routing.update(
                model_weight_sha256=digest,
                source_state_sha256=digest,
                routing_inherited_from=source.name,
            )
            write(target / prior.name, routing)
    write(target / "experience-training.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perspective", action="store_true")
    fit(parser.parse_args().perspective)
