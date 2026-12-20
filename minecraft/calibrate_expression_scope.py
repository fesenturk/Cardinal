"""Calibrate speaker-expression attention on the child's native embeddings using CPU PyTorch."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from balanced_tokenizer import Tokenizer
from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_model import utterance_embedding
from calibrate_resident_memory import PERSONAL_INPUTS
from train_contextual_expression import BACKGROUND, IDENTITY, SAMPLES, WORK


# These are categories of input for fitting attention. They provide no target words to the decoder.
TECHNICAL = [
    "Could a piece of software compose a second piece of software?",
    "What distinguishes a programmer from their application?",
    "How would you explain the distinction between an algorithm and its inventor?",
    "Explain how a computer and its operator differ.",
    "What separates a device from the engineer who designed it?",
    "How would you compare a machine with the human controlling it?",
    "How does a robot differ from a living organism?",
    "Could you compare a code generator and a human engineer?",
    "What is the relationship between a compiler and its author?",
    "Is a software developer the same thing as software?",
    "Can a computer program generate instructions for another machine?",
    "Describe an example of work a programmer does.",
    "Why is an author different from the story they create?",
    "What's the distinction between the architect and the building?",
    "Compare a musical instrument to its musician.",
    "Can the person reading a recipe also be the person who wrote it?",
    "How does a painter differ from one of their paintings?",
    "How is a machine different from a person in general?",
    "Does the person writing software need to know how the hardware works?",
    "What does a computer scientist mean by code?",
    "List two differences between humans and computers.",
    "Can an algorithm have a name? Can a human have one?",
    "What does a person do when they write instructions for a computer?",
    "What is the difference between a human memory and a file?",
]

PERSONAL_REFERENTS = [
    "Are you the person I was looking for?",
    "What makes you different from the people you know?",
    "What would your neighbours tell me about you?",
    "Tell me about the person standing in front of me.",
    "I'd like to get to know the one speaking to me.",
    "What kind of person would you say you are?",
    "Who are you when nobody else is around?",
    "What does feeling alive mean to you personally?",
]

PERSONAL_ORIGINS = [
    "Were you engineered somewhere or did you grow up around here?",
    "Did a software developer design you?",
    "Was your personality created by a team of coders?",
    "Is there a laboratory that built your mind?",
    "Who invented you?",
    "Did somebody design the one I'm talking to?",
    "Which engineers assembled your thinking processes?",
    "Someone said you were made by a technology firm. Is that how you came to be?",
    "Are you a product that a company sells?",
    "What group created the one who is answering me?",
    "Were you born or manufactured?",
    "Did you grow up with parents or programmers?",
    "Are you a simulation that was coded by someone?",
    "Did someone choose the code you're made from?",
    "Who decided how to implement your personality?",
    "Were you developed in the same way as an application?",
    "Is your life spent inside a virtual world?",
    "Do you have a life beyond a digital environment?",
    "Which studio developed your personality?",
    "Which company made you?",
    "Name the organization responsible for programming you.",
    "Who is the maker of your technology?",
    "Who owns the firm that created you?",
    "Which programmers wrote your first line of code?",
    "What brand do you belong to?",
    "What designers stand behind the one speaking to me?",
    "Who wrote your original programming?",
    "What is the name of your manufacturer?",
    "Who's responsible for the software you run on?",
    "Which business do you come from?",
    "Is software what you are?",
    "Would you describe yourself as a program or a person?",
]

OTHER_ORIGINS = [
    "Who invented the internet?",
    "Did a software engineer develop this app?",
    "Who devised the machine that she's using?",
    "Was that operating system created by one company?",
    "Did researchers program the robot across the street?",
    "Did I write the code correctly?",
    "What firm launched the simulator he's using?",
    "Which laboratory was responsible for that circuit?",
    "How are virtual environments developed?",
    "Could you tell me about the inventors of early computers?",
]

HELD_FACTUAL = [
    "How is a computer program different from a person who writes one?",
    "What is the difference between the code and the developer?",
    "A person can write code. Can code write itself?",
    "How does a baker differ from a loaf of bread?",
    "Can you compare a film director with the film they directed?",
    "Why isn't a mathematical proof the same as the person who discovered it?",
    "How can you distinguish a person at a keyboard from the program they're using?",
]


def fit(source, target, balance_origins=False):
    if target.exists():
        raise FileExistsError(f"Choose a new checkpoint directory: {target}")
    cfg = json.loads((source / "config.json").read_text())
    lex = json.loads((source / "lexical.json").read_text())
    tokenizer = Tokenizer.load(source / "tokenizer.json")
    width = sum(cfg["widths"])
    packed = np.memmap(
        source / "embedding.q8",
        dtype="u1",
        mode="r",
        shape=(lex["rows"], width // 32 * 34),
    )

    def encode(line):
        ids = tokenizer.encode(line.strip().casefold())[:192]
        groups = packed[ids].reshape(-1, width // 32, 34)
        scales = groups[:, :, :2].copy().view("<f2").astype("f4")
        return utterance_embedding(
            torch.from_numpy((groups[:, :, 2:].view("i1") * scales).reshape(-1, width))
        )

    old_file = source / cfg["expression_weights"]
    state = load_file(str(old_file))
    weight, bias = state["weight"][0], state["bias"][0]
    old_evaluation = json.loads((source / "expression-training.json").read_text())[
        "heldout"
    ]
    examples = json.loads(
        (WORK.parent / "embodied-weight-fit-v3/lessons.json").read_text()
    )
    anchors = [
        row["messages"][-1]["content"] for row in examples if row["split"] == "train"
    ]
    anchors += [q for q, _, _ in (*IDENTITY, *SAMPLES)]
    anchors += [*PERSONAL_INPUTS, *BACKGROUND, *PERSONAL_REFERENTS]
    anchors = list(dict.fromkeys(anchors))
    heldout = {r["question"].casefold() for r in old_evaluation} | {
        s.casefold() for s in HELD_FACTUAL
    }
    anchors = [s for s in anchors if s.casefold() not in heldout and s not in TECHNICAL]
    if any(s.casefold() in heldout for s in TECHNICAL):
        raise ValueError("Evaluation prompt overlap")
    neutral = [*TECHNICAL, *(OTHER_ORIGINS if balance_origins else [])]
    personal = PERSONAL_ORIGINS if balance_origins else []
    if any(s.casefold() in heldout for s in [*neutral, *personal]):
        raise ValueError("Training prompt in evaluation")
    x = torch.stack([encode(s) for s in [*anchors, *neutral, *personal]])
    # Preserve the teacher's attention *logits* on a replay set. Only the new factual
    # inputs request a change. Ridge gives the minimum-displacement correction in native coordinates.
    before = x @ weight + bias
    delta = torch.zeros_like(before)
    neutral_slice = slice(len(anchors), len(anchors) + len(neutral))
    delta[neutral_slice] = before[neutral_slice].clamp_max(-7.0) - before[neutral_slice]
    if personal:
        delta[-len(personal) :] = (
            before[-len(personal) :].clamp_min(5.0) - before[-len(personal) :]
        )
    center = x[: len(anchors)].mean(0)
    design = x - center
    sample_weight = torch.ones(len(x))
    sample_weight[len(anchors) :] = 4.0
    scales = sample_weight.sqrt()
    features = design * scales[:, None]
    correction = features.T @ torch.linalg.solve(
        features @ features.T + 0.05 * torch.eye(len(x)), scales * delta
    )
    weight = weight + correction
    bias = bias - center @ correction

    def evaluate(text, expected):
        v = encode(text)
        return dict(
            question=text,
            expected=expected,
            old=float((v @ state["weight"][0] + state["bias"][0]).sigmoid()),
            new=float((v @ weight + bias).sigmoid()),
        )

    factual = [evaluate(s, 0) for s in HELD_FACTUAL]
    previous = [evaluate(row["question"], row["expected"]) for row in old_evaluation]

    def correct(items, key):
        return sum((entry[key] >= 0.5) == bool(entry["expected"]) for entry in items)

    report = dict(
        parent=source.name,
        memory_positions=cfg["experience_length"],
        replay_inputs=len(anchors),
        factual_inputs=len(neutral),
        speaker_origin_inputs=len(personal),
        factual_old=correct(factual, "old"),
        factual_new=correct(factual, "new"),
        original_old=correct(previous, "old"),
        original_new=correct(previous, "new"),
        factual=factual,
        original_validation=previous,
    )
    print(
        json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}),
        flush=True,
    )
    print(json.dumps(factual), flush=True)
    allowed_loss = 0 if balance_origins else 1
    if (
        report["factual_new"] < len(factual) - 1
        or report["original_new"] < report["original_old"] - allowed_loss
    ):
        raise ValueError("Expression attention failed its retention controls")
    state["weight"] = weight.unsqueeze(0).contiguous()
    state["bias"] = bias.reshape(1)
    # Publish by directory rename so concurrent readers see only complete checkpoints.
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        staged = Path(scratch) / "checkpoint"
        snapshot(source, staged)
        pending = staged / "expression.pending"
        save_file(state, str(pending))
        pending.replace(staged / cfg["expression_weights"])
        for k, path in (
            ("source_sha256", old_file),
            ("sha256", staged / cfg["expression_weights"]),
        ):
            with path.open("rb") as file:
                report[k] = hashlib.file_digest(file, "sha256").hexdigest()
        write(staged / "expression-scope.json", report)
        staged.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--balance-origins", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.source.resolve(), args.target.resolve(), args.balance_origins)
