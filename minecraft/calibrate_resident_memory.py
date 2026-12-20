"""Learn when the resident's personal experience helps, from utterances without reply labels."""

import json
import hashlib
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from balanced_tokenizer import Tokenizer
from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_model import utterance_embedding
from consolidate_spoken_weights import IDENTITY
from train_personal_speech import EXTRA, PERSONAL, SAMPLES

# The label describes whether the question asks this speaker about personal experience.
# Only numerical parameters are exported. No training question or answer enters the package.
PERSONAL_INPUTS = [
    "Are you alright this morning?",
    "What do you feel in your chest?",
    "Why so quiet?",
    "Does it hurt?",
    "Are we on good terms?",
    "What was that like for you?",
    "Can I give you a hug?",
    "Tell me about yourself.",
    "Should we go dancing or stay in?",
    "I would like to spend more time together.",
    "What do you want for dinner?",
    "Any plans after supper?",
    "Why do you say that?",
    "Why?",
    "Really?",
    "You sound worried. What's wrong?",
    "How can I introduce you to my family?",
    "How did we first meet?",
    "May I call you a friend?",
    "Do you want to rest here or head back?",
    "Why did you step away?",
    "Which activity would you choose?",
    "Tell me what you remember about growing up.",
    "I'd like to know what makes you happy.",
    "You have a lovely name.",
    "Where would you rather spend your evening?",
    "What does that mean to you?",
    "Is there anything you enjoy about living here?",
    "Do you miss home?",
    "Who do you think you are?",
    "What would we do together there?",
    "What brought you to this town?",
    "How would you describe our time together?",
]
GENERAL_INPUTS = [
    "How do electric motors work?",
    "Can you define an algorithm?",
    "Describe the difference between a program and a machine.",
    "Tell me about the water cycle.",
    "A scarf is on the shelf. Where was it left?",
    "Where did I say I left the envelope?",
    "Which planet orbits closest to the sun?",
    "What is the product of six and nine?",
    "How much is eight minus two?",
    "If Liv has four books and Pat gives her five, how many does she have?",
    "When do flowers bloom?",
    "Compare a camera to a telescope.",
    "What is a neuron?",
    "What causes rain?",
    "How do rivers reach the ocean?",
    "Is a computer capable of sorting words?",
    "What do you call the person who directs a play?",
    "Does a bicycle have a motor?",
    "Explain how an oxygen sensor works.",
    "What is the meaning of affection?",
    "Why do people blush?",
    "Why does snow melt?",
    "How does one say hello in French?",
    "How do you spell harbor?",
    "Name a fruit with a stone.",
    "What color is a lemon?",
    "What are the rules of chess?",
    "If the box is in the kitchen, where can I find the box?",
    "I put the cup under the lamp. Tell me where it is.",
    "Can you add eighteen and three?",
    "What is the difference between a sail and an oar?",
    "What does empathy mean?",
    "Is a chatbot a computer program?",
    "Could you explain whether robots need a battery?",
    "Translate the word window.",
    "What do you know about the earth's orbit?",
    "Which number comes after nineteen?",
    "Describe a triangle.",
    "Does the note say to meet on Monday or Tuesday? It says Tuesday.",
    "Which direction does the sun rise from?",
]
HOLD_PERSONAL = [
    "Was I too hard on you earlier?",
    "Which would you pick for our day off?",
    "Can I ask who you are?",
    "Does that make you nervous?",
    "Will you stay and talk a while?",
    "Tell me how things stand between us.",
]
HOLD_GENERAL = [
    "Could you explain the distinction between an engine and software?",
    "How many sides does a hexagon have?",
    "I put the brush inside my bag. Where is the brush?",
    "How do astronomers measure distance?",
    "Why do leaves change colour?",
    "What does the word loyalty mean?",
]


def fit():
    source = ROOT / "artifacts/cardinal-m-resident-memory"
    target = source.parent / "cardinal-m-adaptive-memory"
    cfg = json.loads((source / "config.json").read_text())
    lex = json.loads((source / "lexical.json").read_text())
    tokenizer = Tokenizer.load(source / "tokenizer.json")
    width = sum(cfg["widths"])
    table = np.memmap(
        source / "embedding.q8", "u1", "r", shape=(lex["rows"], width // 32 * 34)
    )

    def encode(text):
        raw = table[tokenizer.encode(text.strip().casefold())[:192]].reshape(
            -1, width // 32, 34
        )
        scale = raw[:, :, :2].copy().view("<f2").astype("f4")
        return utterance_embedding(
            torch.from_numpy((scale * raw[:, :, 2:].view("i1")).reshape(-1, width))
        )

    positives = list(
        dict.fromkeys(
            PERSONAL_INPUTS
            + [row[0] for row in IDENTITY]
            + [SAMPLES[i][0] for i in PERSONAL]
            + [q for q, _, _ in EXTRA]
        )
    )

    def dataset(positive, negative):
        return torch.stack([encode(q) for q in positive + negative]), torch.tensor(
            [1.0] * len(positive) + [0.0] * len(negative)
        )

    x, y = dataset(positives, GENERAL_INPUTS)
    hx, hy = dataset(HOLD_PERSONAL, HOLD_GENERAL)
    # Fit balanced kernel ridge regression in the child's own utterance embeddings.
    # Its closed-form dual solution is folded into one dot product for inference.
    mean = (x[y == 1].mean(0) + x[y == 0].mean(0)) * 0.5
    z = x - mean
    weight = torch.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum()) * len(y)
    design = z * weight.sqrt()[:, None]
    label = (2 * y - 1) * weight.sqrt()
    w = design.T @ torch.linalg.solve(
        design @ design.T + 0.35 * torch.eye(len(y)), label
    )
    bias = -(w @ mean)
    scores = hx @ w + bias
    accuracy = float(((scores >= 0) == hy.bool()).float().mean())
    if accuracy < 0.83:
        raise RuntimeError(f"Relevance held-out accuracy {accuracy}")
    snapshot(source, target)
    params = load_file(str(source / cfg["experience_weights"]))
    params.update({"routing.weight": w, "routing.bias": bias})
    file = target / cfg["experience_weights"]
    staged = file.with_suffix(".pending")
    save_file(params, str(staged))
    staged.replace(file)
    cfg["experience_parameters"] += w.numel() + 1
    cfg["parameters"] += w.numel() + 1
    write(target / "config.json", cfg)
    new = target / "cardinal_model.py.pending"
    shutil.copyfile(ROOT / "cardinal_model.py", new)
    new.replace(target / "cardinal_model.py")
    report = dict(
        positive_train=len(positives),
        general_train=len(GENERAL_INPUTS),
        heldout=len(hy),
        correct=int(((scores >= 0) == hy.bool()).sum()),
        source_state_sha256=json.loads(
            (source / "experience-training.json").read_text()
        )["state_sha256"],
        heldout_scores=[
            dict(utterance=q, score=float(s), expected=int(label))
            for q, s, label in zip(HOLD_PERSONAL + HOLD_GENERAL, scores, hy)
        ],
    )
    with file.open("rb") as weights:
        report["model_weight_sha256"] = hashlib.file_digest(
            weights, "sha256"
        ).hexdigest()
    write(target / "experience-routing.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "heldout_scores"}))


if __name__ == "__main__":
    torch.set_num_threads(3)
    fit()
