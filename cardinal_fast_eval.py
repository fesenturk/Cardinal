"""Schedule independent decoder requests layer by layer while reusing packed GPU transfers."""

import argparse
import codecs
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from cardinal_evaluate import SUITES, FINAL_PASS, identity, write, suite_cases
from cardinal_profile import chat_messages, INSTRUCTION
from training_state import gpu_job


def grouped_step(model, module, tokens, caches):
    joint = [model.lex.read("embedding", [t]) for t in tokens]
    states = []
    for x in joint:
        if getattr(model, "shared", None):
            q, g = [
                x @ model.shared["embedding." + p + "s"]
                + model.shared["embedding." + p + "m"]
                for p in ("q", "g")
            ]
        else:
            q, g = module.separate(x)
        states.append([q, g * math.sqrt(g.shape[-1])])
    for n, correspondence in enumerate(model.maps):
        for col, (p, layers) in enumerate(model.blocks.items()):
            bank = model.banks[p]
            start = model.depths[p][n - 1] + 1 if n else 0
            for i in range(start, model.depths[p][n] + 1):
                layer = layers[i]
                retained, remaining = bank.cache.copy(), bank.remaining
                # Temporarily keep this one layer's packed matrices until every request used them.
                bank.remaining += 512 << 20
                try:
                    for state, c in zip(states, caches):
                        state[col] = layer(state[col], c[p][i])
                        layer.events.clear()
                finally:
                    layer.weights.clear()
                    bank.cache, bank.remaining = retained, remaining
        for j, (q, g) in enumerate(states):
            if model.config.get("cancel_internal"):
                states[j] = list(module.couple(q, g, correspondence, cancel=True))
            else:
                states[j] = list(module.couple(q, g, correspondence))
    logits = []
    for state, cache in zip(states, caches, strict=True):
        q, g = [module.rms(v, field) for v, field in zip(state, model.norms)]
        if getattr(model, "shared", None):
            a, b = [
                v @ model.shared["readout." + p + "s"].T
                for v, p in ((q, "q"), (g, "g"))
            ]
            sq, sg = [v.norm(dim=-1, keepdim=True).clamp_min(1e-8) for v in (a, b)]
            gain = (sg / sq).sqrt()
            a, b = a * gain, b / gain
            h = a + b
            if model.config.get("cancel_disagreement"):
                common = module.constructive(a, b) * 2
                h = common * (
                    h.norm(dim=-1, keepdim=True)
                    / common.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                )
        else:
            if model.energy is not None:
                sq, sg = [
                    (v @ model.energy[p]).norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    for v, p in ((q, "q"), (g, "g"))
                ]
                gain = (sg / sq).sqrt()
                q, g = q * gain, g / gain
            h = module.rotated(q, g)
        logits.append(
            model.readout(h, cache)
            if hasattr(model, "readout")
            else model.lex.linear("readout", h)[0] + model.bias
        )
    return logits


def run(args):
    sys.path.insert(0, str(args.model.resolve()))
    mod = importlib.import_module("cardinal_model")
    if Path(mod.__file__).resolve().parent != args.model.resolve():
        raise ValueError("The archived Cardinal loader was not selected")
    child = mod.Cardinal(args.model, args.cache_gib)
    args.output.mkdir(parents=True, exist_ok=True)
    check = identity(args.model)
    for suite in args.suites:
        cases = suite_cases(suite)
        path = args.output / (suite + ".json")
        sig = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
        report = dict(
            suite=suite,
            sha256=sig,
            checkpoint=str(args.model),
            checkpoint_signature=check,
            status="generating",
            temperature=0,
            token_budget=args.tokens,
            answers=[],
            review="pending",
            generation_mode="guarded_greedy" if args.guarded else "raw_greedy",
            chat_instruction=INSTRUCTION if args.chat_profile else None,
        )
        if suite == "final":
            report["pass_criteria"] = FINAL_PASS
        if path.exists():
            prior = json.loads(path.read_text(encoding="utf-8"))
            if (
                any(
                    prior[k] != report[k]
                    for k in ("sha256", "checkpoint_signature", "token_budget")
                )
                or prior.get("generation_mode", "raw_greedy")
                != report["generation_mode"]
            ):
                raise ValueError(
                    "The existing evaluation was generated with different settings"
                )
            if prior.get("chat_instruction") != report["chat_instruction"]:
                raise ValueError(
                    "The existing evaluation used a different chat profile"
                )
            if prior["status"] == "generated":
                continue
            report = prior
        done = {r["id"] for r in report["answers"]}
        remaining = [i for i in range(len(cases)) if i not in done]
        for start in range(0, len(remaining), args.batch):
            ids = remaining[start : start + args.batch]
            active = []
            for i in ids:
                messages = (
                    chat_messages(cases[i][1]) if args.chat_profile else cases[i][1]
                )
                prompt = child.prompt(messages)
                c = (
                    child.new_cache(messages)
                    if hasattr(child, "expression")
                    else child.new_cache()
                )
                scores = child.forward(prompt, c)
                active.append(
                    dict(
                        id=i,
                        cache=c,
                        scores=scores,
                        prior=len(prompt),
                        pieces=[],
                        start=time.monotonic(),
                        reader=codecs.getincrementaldecoder("utf-8")("strict"),
                        redirect={},
                        diverged=False,
                    )
                )
            for step in range(args.tokens):
                continuing = []
                for item in active:
                    token = int(item["scores"].argmax())
                    if (
                        child.config.get("decoding_policy") == "utf8-cycle-v1"
                        and not item["diverged"]
                    ):
                        from cardinal_generation import safe_next

                        allowed = safe_next(
                            item["scores"],
                            child.tokenizer,
                            item["pieces"],
                            item["reader"],
                            args.tokens - step,
                            0,
                            0.95,
                            None,
                            item["redirect"],
                        )
                        if args.guarded:
                            token = allowed
                        elif allowed != token:
                            item["diverged"] = True
                        if token != 1 and not item["diverged"]:
                            item["reader"].decode(child.tokenizer.bytes(token))
                    if token != 1:
                        item["pieces"].append(token)
                    if token == 1 or step == args.tokens - 1:
                        i = item["id"]
                        category, messages, criterion = cases[i]
                        actual = (
                            chat_messages(messages) if args.chat_profile else messages
                        )
                        row = dict(
                            id=i,
                            category=category,
                            messages=actual,
                            criterion=criterion,
                            answer=child.tokenizer.decode(item["pieces"]),
                            seconds=time.monotonic() - item["start"],
                            stats=dict(
                                prompt_tokens=item["prior"],
                                completion_tokens=len(item["pieces"]),
                                stop="stop" if token == 1 else "length",
                                guard_would_change_raw=item["diverged"],
                                **item["redirect"],
                            ),
                        )
                        report["answers"].append(row)
                        report["answers"].sort(key=lambda r: r["id"])
                        write(path, report)
                        print(suite, i, row["answer"], flush=True)
                    else:
                        item["last"] = token
                        continuing.append(item)
                active = continuing
                if not active:
                    break
                reference = []
                if step == 0 and "serial_check" not in report:
                    for entry in active[:2]:
                        copied = {
                            p: [dict(layer) for layer in layers]
                            for p, layers in entry["cache"].items()
                        }
                        reference.append(child.forward([entry["last"]], copied))
                next_scores = grouped_step(
                    child,
                    mod,
                    [it["last"] for it in active],
                    [it["cache"] for it in active],
                )
                if reference:
                    errors = [
                        float((a - b).abs().max())
                        for a, b in zip(reference, next_scores)
                    ]
                    if max(errors) > 1e-3 or any(
                        a.argmax() != b.argmax() for a, b in zip(reference, next_scores)
                    ):
                        raise ValueError(
                            f"Grouped inference disagrees with the serial loader: {errors}"
                        )
                    report["serial_check"] = errors
                for item, scores in zip(active, next_scores):
                    item["scores"] = scores
        report["status"] = "generated"
        write(path, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suites", nargs="+", choices=("fresh", "blind", "self_setting", *SUITES)
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--cache-gib", type=float, default=8)
    p.add_argument("--tokens", type=int, default=72)
    p.add_argument("--guarded", action="store_true")
    p.add_argument("--chat-profile", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(8)
    with torch.inference_mode(), gpu_job(args.model, "cardinal_grouped_evaluation"):
        run(args)
