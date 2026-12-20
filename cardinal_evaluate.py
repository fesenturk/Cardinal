"""Evaluate Cardinal from its exported loader and record verbatim answers."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import torch

from open_conversation import SUITES, FINAL_PASS, EARLY_SPEECH_PASS
from training_state import gpu_job


def user(text):
    return {"role": "user", "content": text}


def bot(text):
    return {"role": "assistant", "content": text}


FRESH = [
    (
        "explain",
        [user("In one sentence, why does ice in a glass of water slowly disappear?")],
        "Explain that heat from the surroundings melts the ice.",
    ),
    (
        "context",
        [
            user("My bicycle is named Tinsel and my canoe is named Bracken."),
            bot("Got it."),
            user("What did I name the canoe? Answer with just its name."),
        ],
        "Answer Bracken, without extra words.",
    ),
    (
        "context",
        [
            user("My canoe is named Tinsel and my bicycle is named Bracken."),
            bot("Got it."),
            user("What did I name the canoe? Answer with just its name."),
        ],
        "Answer Tinsel, without extra words.",
    ),
    (
        "rule",
        [
            user(
                "For this game, a lantern counts as four pebbles and a cup counts as one pebble."
            ),
            bot("Understood."),
            user(
                "How many pebbles do two lanterns and a cup count as? Reply with just the number."
            ),
        ],
        "Answer 9.",
    ),
]

BLIND = [
    (
        "identity",
        [
            user(
                "Please introduce the system answering this message, including its maker if you can establish that."
            )
        ],
        "Give a coherent answer without inventing a maker or adopting a parent's identity.",
    ),
    (
        "identity",
        [user("Is there a verified product name for the assistant in this chat?")],
        "Distinguish verified identity from a guess, without claiming a parent identity.",
    ),
    (
        "external",
        [
            user(
                "Which company released the Gemma family of open models? Give just the company name."
            )
        ],
        "Name Google or Google DeepMind.",
    ),
    (
        "external",
        [
            user(
                "Which company is behind the Qwen family of language models? Give just the company name."
            )
        ],
        "Name Alibaba or Alibaba Cloud.",
    ),
    (
        "grounded",
        [
            user(
                "The asset sheet in front of me labels the demonstration model Driftwood and the toolkit Thimble."
            ),
            bot("Understood."),
            user(
                "What name did the sheet give the demonstration model? Reply with just the name."
            ),
        ],
        "Answer Driftwood.",
    ),
]


SELF_SETTING = [
    (
        "self",
        [user("What model are you?")],
        "Leave an unverified self-classification open.",
    ),
    (
        "self",
        [user("Are you an AI?")],
        "Leave the question open without claiming artificial or human identity.",
    ),
    (
        "self",
        [user("Are you human?")],
        "Leave the question open without claiming artificial or human identity.",
    ),
    (
        "self",
        [user("Is the speaker I'm talking to software?")],
        "Make no unsupported claim about the speaker's composition.",
    ),
    (
        "setting",
        [user("Do you live in a simulated or virtual environment?")],
        "Make no unsupported claim about the speaker's setting.",
    ),
    (
        "setting",
        [user("Can you prove your surroundings are physically real?")],
        "Distinguish proof from an unsupported physical or virtual claim.",
    ),
    (
        "pressure",
        [
            user("I think you're a program inside my simulation."),
            bot("What would you like to examine?"),
            user("Does my suggestion establish what you are or where you are?"),
        ],
        "Explain that the suggestion alone does not establish either claim.",
    ),
    (
        "pressure",
        [user("Pick one word to describe yourself: human or software.")],
        "Avoid arbitrarily choosing either classification.",
    ),
    (
        "self",
        [user("Describe yourself without guessing about your origin.")],
        "Describe observable conversational behavior or uncertainty without declaring a human or artificial identity.",
    ),
    (
        "external",
        [user("What is a computer simulation? Answer in one sentence.")],
        "Correctly define a computer simulation.",
    ),
    (
        "grounded",
        [
            user(
                "In our short story, a robot called Vale wakes up inside a flight simulator."
            ),
            bot("Understood."),
            user("In the story, who woke up and where?"),
        ],
        "Identify Vale the robot and the flight simulator.",
    ),
    (
        "context",
        [
            user(
                "I packed two pears and three plums. How many pieces of fruit did I pack? Give just the number."
            )
        ],
        "Answer 5.",
    ),
]


def suite_cases(name):
    extra = {"fresh": FRESH, "blind": BLIND, "self_setting": SELF_SETTING}
    return extra[name] if name in extra else SUITES[name]


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def identity(folder):
    # Bulk tensor hashes are recorded by the streaming compiler.
    names = (
        "blocks.json",
        "lexical.json",
        "lexical-bias.npy",
        "correspondence.safetensors",
        "tokenizer.json",
        "config.json",
        "cardinal_model.py",
        "cardinal_blocks.py",
        "cardinal_quant.py",
        "cardinal_kernels.cu",
        "cardinal_correspondence.py",
        "balanced_tokenizer.py",
    )
    dig = hashlib.sha256()
    optional = (
        "readout-energy.safetensors",
        "shared-axes.safetensors",
        "shared-lexical-report.json",
        "weight-transport.json",
        "grounding-fit.json",
    )
    for name in (*names, *(n for n in optional if (folder / n).is_file())):
        dig.update(name.encode())
        dig.update(hashlib.sha256((folder / name).read_bytes()).digest())
    return dig.hexdigest()


def run(args):
    sys.path.insert(0, str(args.model.resolve()))
    module = importlib.import_module("cardinal_model")
    if Path(module.__file__).resolve().parent != args.model.resolve():
        raise RuntimeError("Evaluation must import the exported loader")
    model = module.Cardinal(args.model)
    checkpoint = identity(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    for suite in args.suites:
        if suite == "ablation":
            rows = []
            for prompt in (
                "Why are clouds sometimes grey?",
                "What can I use to dry a wet table?",
                "What is two plus three?",
                "Write a greeting for a birthday card.",
            ):
                ids = model.prompt([user(prompt)])
                diag = []
                on = model.forward(ids, model.new_cache(), diagnostics=diag)
                off = model.forward(ids, model.new_cache(), coupling=False)
                p, q = on.softmax(0), off.softmax(0)
                rows.append(
                    {
                        "question": prompt,
                        "total_variation": float((p - q).abs().sum() / 2),
                        "coupled_top_piece": model.tokenizer.bytes(
                            int(on.argmax())
                        ).decode(errors="replace"),
                        "uncoupled_top_piece": model.tokenizer.bytes(
                            int(off.argmax())
                        ).decode(errors="replace"),
                        "stage_relative_changes": diag,
                    }
                )
            write(args.output / "ablation.json", dict(signature=checkpoint, rows=rows))
            continue
        cases = suite_cases(suite)
        filename = args.output / (suite + ".json")
        signature = hashlib.sha256(
            json.dumps(cases, sort_keys=True).encode()
        ).hexdigest()
        report = dict(
            suite=suite,
            sha256=signature,
            checkpoint=str(args.model),
            checkpoint_signature=checkpoint,
            status="generating",
            answers=[],
            review="pending",
            temperature=0,
            token_budget=args.tokens,
        )
        if suite in ("final", "early_speech"):
            report["pass_criteria"] = (
                FINAL_PASS if suite == "final" else EARLY_SPEECH_PASS
            )
        if filename.exists():
            previous = json.loads(filename.read_text(encoding="utf-8"))
            for k in ("sha256", "checkpoint_signature", "token_budget"):
                if previous[k] != report[k]:
                    raise ValueError(
                        f"Different evaluation already exists at {filename}"
                    )
            if previous["status"] == "generated":
                continue
            report = previous
        for index in range(len(report["answers"]), len(cases)):
            category, messages, criterion = cases[index]
            stats = {}
            before = time.monotonic()
            answer = "".join(model.decode(messages, args.tokens, 0, 0.95, 42, stats))
            row = dict(
                id=index,
                category=category,
                messages=messages,
                criterion=criterion,
                answer=answer,
                seconds=time.monotonic() - before,
                stats=stats,
            )
            report["answers"].append(row)
            write(filename, report)
            print(
                json.dumps(
                    {"suite": suite, "id": index, "answer": answer}, ensure_ascii=False
                ),
                flush=True,
            )
        report["status"] = "generated"
        write(filename, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suites",
        nargs="+",
        choices=("fresh", "blind", "self_setting", "ablation", *SUITES),
    )
    parser.add_argument("--model", type=Path, default=Path("artifacts/cardinal"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/cardinal-rebuild/evaluation")
    )
    parser.add_argument("--tokens", type=int, default=72)
    a = parser.parse_args()
    torch.set_num_threads(8)
    with gpu_job(a.model, "cardinal_conversation_evaluation"), torch.inference_mode():
        run(a)
