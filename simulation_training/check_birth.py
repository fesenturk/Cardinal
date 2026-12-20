"""Verify a real local two-checkpoint build using explicitly labeled participant fixtures."""

import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from cardinal_chat_delivery import ChatDelivery
from simulation_training.offspring import local_child
from simulation_training.pair import run_pair
from simulation_training.run import dump


def run(source, output):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    delivery = ChatDelivery(output / "encounters.sqlite")
    models = ["SmolLM2-135M", "SmolLM2-135M-Instruct"]
    people = [
        dict(id=n, adult=True, adult_scenes=True, checkpoint=m)
        for n, m in zip(("Rowan", "Ellis"), models)
    ]
    registry = {
        m: dict(
            model=str((source / m).resolve()),
            basis="SmolLM2-135M base and instruct descendant",
        )
        for m in models
    }

    # Test the success path independently of whether a particular running character wants a child.
    def fixture(person, other, activity, question, options):
        return next(
            choice
            for choice in ("invite", "accept", "finish", "create child")
            if choice in options
        )

    report = run_pair(
        delivery, "private-lab", "paired-birth-v1", people, "private intimacy", fixture
    )
    child = local_child(delivery, "private-lab", report["scene"], registry, output)
    lineage = json.loads((child / "lineage.json").read_text(encoding="utf8"))
    exact = closer_a = closer_b = 0
    with (
        safe_open(str(source / models[0] / "model.safetensors"), framework="pt") as a,
        safe_open(str(source / models[1] / "model.safetensors"), framework="pt") as b,
        safe_open(str(child / "model.safetensors"), framework="pt") as c,
    ):
        for k in c.keys():
            ca, cb, cc = (h.get_tensor(k) for h in (a, b, c))
            if not torch.equal(cc, ((ca.float() + cb.float()) * 0.5).to(cc.dtype)):
                raise ValueError(f"Unequal midpoint for {k}")
            exact += 1
            closer_a += not torch.equal(cc, ca)
            closer_b += not torch.equal(cc, cb)
    tokenizer = AutoTokenizer.from_pretrained(
        child, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        child, local_files_only=True, trust_remote_code=False, dtype=torch.float32
    ).eval()
    if not closer_a or not closer_b:
        raise ValueError("The built checkpoint cloned a parent")
    samples = []
    for question in (
        "Name one fruit that grows on a tree.",
        "What comes after Monday?",
    ):
        chat = tokenizer.apply_chat_template(
            [dict(role="user", content=question)],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = tokenizer(chat, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            logits = model(**inp).logits[:, -1]
            generated = model.generate(
                **inp,
                max_new_tokens=22,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite child logits")
        words = tokenizer.decode(
            generated[0, inp.input_ids.shape[1] :], skip_special_tokens=True
        ).strip()
        if not words:
            raise ValueError("Empty child generation")
        samples.append(dict(question=question, reply=words))
    result = dict(
        approval_source="controlled bilateral participant fixtures",
        encounter=report,
        child=str(child),
        parameters=lineage["components"]["model"]["parameters"],
        tensors_checked=exact,
        tensors_different_from_first=closer_a,
        tensors_different_from_second=closer_b,
        weight_sha256=lineage["files"]["model.safetensors"],
        samples=samples,
    )
    dump(output / "verification.json", result)
    print(json.dumps(result), flush=True)


def model_decisions(source, output):
    """An independent run scores choices using each actual parent's own next-token logits."""
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    db = ChatDelivery(output / "model-decisions.sqlite")
    labels = ("SmolLM2-135M", "SmolLM2-135M-Instruct")
    people = [
        dict(id=name, checkpoint=model, adult=True, adult_scenes=True)
        for name, model in zip(("Rowan", "Ellis"), labels)
    ]
    cache = {}
    measurements = []

    def select(person, other, activity, question, options):
        name = person["checkpoint"]
        if name not in cache:
            cache[name] = (
                AutoTokenizer.from_pretrained(source / name, local_files_only=True),
                AutoModelForCausalLM.from_pretrained(
                    source / name, local_files_only=True, dtype=torch.float32
                ).eval(),
            )
        tok, model = cache[name]
        request = f"You are {person['id']}. {other['id']} is another adult resident. Activity: {activity}. {question}\n"
        keys = "ABC"[: len(options)]
        request += (
            "\n".join(f"{letter}. {choice}" for letter, choice in zip(keys, options))
            + "\nChoose one letter."
        )
        prompt = (
            tok.apply_chat_template(
                [dict(role="user", content=request)],
                tokenize=False,
                add_generation_prompt=True,
            )
            if tok.chat_template
            else request + "\nAnswer:"
        )
        tokens = tok(prompt, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            logits = model(**tokens).logits[0, -1]
        ids = [tok.encode(letter, add_special_tokens=False) for letter in keys]
        if any(len(t) != 1 for t in ids):
            raise ValueError("Choice labels must be single tokens")
        scores = logits[[t[0] for t in ids]].softmax(0)
        measurements.append(
            dict(
                model=name,
                question=question,
                scores=dict(zip(options, scores.tolist())),
            )
        )
        return options[int(scores.argmax())]

    stamp = output / "independent-decisions.json"
    if stamp.exists():
        return
    outcome = run_pair(
        db,
        "two-parent-decoder-lab",
        "one-designated-trial",
        people,
        "sharing a kiss",
        select,
    )
    dump(
        stamp,
        dict(
            method="One run using each parent's own forced-choice logits, option order as recorded",
            outcome=outcome,
            measurements=measurements,
        ),
    )
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--model-decisions",
        action="store_true",
        help="Observe what the two local models independently choose",
    )
    a = p.parse_args()
    if a.model_decisions:
        model_decisions(a.source, a.output)
    else:
        run(a.source, a.output)
