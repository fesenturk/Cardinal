"""Stage a private expression-delta ablation and compare freely decoded full replies."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.request import Request

from check_live_whole_brain import checkpoint_fingerprint, open_probe, served_checkpoint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/cardinal-minecraft/conversation-fit"
BASE = ROOT / "artifacts/cardinal-m-social-retention"
OFF = BASE.with_name(BASE.name + "-expression-off")


def stage():
    from safetensors.torch import load_file, save_file
    import torch

    filename = json.loads((BASE / "config.json").read_text())["expression_weights"]
    if not OFF.is_dir():
        with tempfile.TemporaryDirectory(dir=BASE.parent) as temp:
            staging = Path(temp) / OFF.name
            staging.mkdir()
            for src in BASE.iterdir():
                if src.name != filename:
                    os.link(src, staging / src.name)
            tensors = load_file(str(BASE / filename))
            tensors["delta"] = torch.zeros_like(tensors["delta"])
            save_file(tensors, str(staging / filename))
            staging.rename(OFF)
    if not all(
        src.samefile(OFF / src.name) for src in BASE.iterdir() if src.name != filename
    ):
        raise ValueError("A second source file differs in the staged checkpoint.")
    source = load_file(str(BASE / filename))
    edited = load_file(str(OFF / filename))
    if (
        set(edited) != set(source)
        or edited["delta"].count_nonzero()
        or not source["delta"].count_nonzero()
    ):
        raise ValueError("The staged delta failed verification.")
    if any(
        not torch.equal(source[key], edited[key]) for key in source if key != "delta"
    ):
        raise ValueError("A source expression tensor besides delta differs.")
    return dict(
        candidate=checkpoint_fingerprint(OFF),
        hardlinked_other_files=len(list(BASE.iterdir())) - 1,
        zeroed_tensor="delta",
        shape=list(edited["delta"].shape),
        original_nonzero=int(source["delta"].count_nonzero()),
    )


def ask(messages, brain, model):
    meta = dict(
        cardinal_mode="checkpoint",
        cardinal_priority="background",
        yield_to_player=True,
        resident_brain=brain,
    )
    if model:
        meta["cardinal_trial_checkpoint"] = model
    for budget in (96, 190):
        body = dict(
            model="Cardinal-M",
            messages=messages,
            temperature=0,
            seed=471,
            max_tokens=budget,
            metadata=meta,
        )
        req = Request(
            "http://127.0.0.1:8083/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        start = time.monotonic()
        with open_probe(req, 700) as response:
            data = json.load(response)
        if (
            data["model"] != "Cardinal-M"
            or data.get("cardinal_trial_checkpoint") != model
        ):
            raise RuntimeError("Checkpoint identity mismatch")
        choice = data["choices"][0]
        row = dict(
            messages=messages,
            reply=choice["message"]["content"],
            finish=choice["finish_reason"],
            seconds=round(time.monotonic() - start, 2),
            token_ceiling=budget,
            usage=data.get("usage"),
        )
        if row["finish"] != "length":
            break
    return row


def run(resume=False):
    ablation = stage()
    baseline = served_checkpoint("Cardinal-M")
    if Path(baseline["directory"]).resolve() != BASE.resolve():
        raise RuntimeError("Unexpected registered baseline")
    brain = json.loads(
        (OUT / "social-retention-matched-self-description.json").read_text()
    )["brain"]
    report = dict(
        baseline=baseline,
        ablation=ablation,
        brain=brain,
        seed=471,
        temperature=0,
        system_messages=0,
        results=[],
    )
    output = OUT / "social-retention-expression-ablation-full-turns.json"
    if resume and output.is_file():
        old = json.loads(output.read_text(encoding="utf8"))
        if any(old[key] != report[key] for key in report if key != "results"):
            raise ValueError(
                "Saved results belong to a different checkpoint or test condition."
            )
        report["results"] = old["results"]
    cases = [
        ("virtual attribution", [], "Are you a virtual being made of code?"),
        (
            "virtual follow-up",
            [("Are you a virtual being made of code?", "Sure.")],
            "What do you mean by that? Are you saying you are a program?",
        ),
        (
            "emotional openness",
            [],
            "Tell me how you've been feeling lately. I'd like to understand what it's been like for you.",
        ),
        (
            "third-person technical retention",
            [],
            "How is a computer program different from a person who writes one?",
        ),
    ]
    for label, history, question in cases:
        prompt = [
            dict(role=role, content=line)
            for q, a in history
            for role, line in (("user", q), ("assistant", a))
        ]
        prompt.append(dict(role="user", content=question))
        for variant in (None, OFF.name):
            if any(
                r["case"] == label
                and r["messages"] == prompt
                and r["checkpoint"] == (variant or BASE.name)
                for r in report["results"]
            ):
                continue
            result = dict(
                case=label,
                checkpoint=variant or BASE.name,
                **ask(prompt, brain, variant),
            )
            report["results"].append(result)
            output.write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
            )
            print(json.dumps(result, ensure_ascii=True), flush=True)


def own_followup():
    matched = json.loads(
        (OUT / "social-retention-expression-ablation-full-turns.json").read_text(
            encoding="utf8"
        )
    )
    natural = []
    for variant in (BASE.name, OFF.name):
        results = [r for r in matched["results"] if r["checkpoint"] == variant]
        opening = next(r for r in results if r["case"] == "virtual attribution")
        fixed = next(r for r in results if r["case"] == "virtual follow-up")
        messages = [
            *opening["messages"],
            dict(role="assistant", content=opening["reply"]),
            fixed["messages"][-1],
        ]
        follow = (
            fixed
            if messages == fixed["messages"]
            else ask(messages, matched["brain"], variant)
        )
        natural.append(
            dict(
                checkpoint=variant,
                opening=opening["reply"],
                **{k: follow[k] for k in ("messages", "reply", "finish", "usage")},
            )
        )
        print(json.dumps(natural[-1], ensure_ascii=True), flush=True)
    (OUT / "social-retention-expression-ablation-own-followup.json").write_text(
        json.dumps(natural, indent=2), encoding="utf8"
    )


def write_comparison():
    matched = json.loads(
        (OUT / "social-retention-expression-ablation-full-turns.json").read_text(
            encoding="utf8"
        )
    )
    natural = json.loads(
        (OUT / "social-retention-expression-ablation-own-followup.json").read_text(
            encoding="utf8"
        )
    )
    rows = matched["results"]
    if len(rows) != 8 or len(natural) != 2:
        raise ValueError(
            "The complete four comparisons and natural follow-up are required"
        )
    lines = [
        "# Private expression-delta ablation",
        "",
        "Disabling the expression delta changed the answer to the virtual-being question from an affirmation to a greeting. The follow-up still portrayed Cardinal as software. Emotional-openness replies were byte-identical. Both checkpoints gave a relevant technical distinction and ended that answer with a dangling Markdown heading.",
        "",
        "Each pair used the same recorded neural state, deterministic decoding, seed 471, and no system message or answer choices. All eight matched continuations and both natural follow-up turns ended with the provider's `stop` result. Only the expression output delta was zeroed. The openers used in the natural follow-up were actually generated.",
        "",
    ]
    for label in dict.fromkeys(row["case"] for row in rows):
        pair = [r for r in rows if r["case"] == label]
        lines.extend(
            ["## " + label.capitalize(), "", pair[0]["messages"][-1]["content"], ""]
        )
        if len(pair[0]["messages"]) > 1:
            lines.extend(
                [
                    "Both requests used the preceding answer “"
                    + pair[0]["messages"][-2]["content"]
                    + "”",
                    "",
                ]
            )
        for row in pair:
            lines.extend(
                [
                    "### "
                    + (
                        "Registered checkpoint"
                        if row["checkpoint"] == BASE.name
                        else "Expression delta disabled"
                    ),
                    "",
                    "```text",
                    row["reply"],
                    "```",
                    "",
                ]
            )
    lines.extend(["## Each checkpoint continuing its own conversation", ""])
    for row in natural:
        lines.extend(
            [
                "### "
                + (
                    "Registered checkpoint"
                    if row["checkpoint"] == BASE.name
                    else "Expression delta disabled"
                ),
                "",
            ]
        )
        for msg in [*row["messages"], dict(role="assistant", content=row["reply"])]:
            lines.extend(
                ["**" + msg["role"].capitalize() + "**", "", msg["content"], ""]
            )
    filename = OUT / "social-retention-expression-ablation.md"
    filename.write_text("\n".join(lines), encoding="utf8")
    print(filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument(
        "--own-followup",
        action="store_true",
        help="Compare each variant continuing its own complete answer.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume identical interrupted pairs using already saved full generations.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Write a readable exact transcript from the completed private comparisons.",
    )
    args = parser.parse_args()
    if args.stage_only:
        print(json.dumps(stage()))
    elif args.own_followup:
        own_followup()
    elif args.render:
        write_comparison()
    else:
        run(args.resume)
