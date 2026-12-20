"""Train a continuous context-dependent vocabulary residual in Cardinal's fused embedding space."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

from fit_conversation_recovery import BASE, WORK, ROOT, SAMPLES, VALID, capture, lesson
from consolidate_spoken_weights import IDENTITY, HELD
from calibrate_spoken_head import DEST as SPOKEN
from balanced_tokenizer import Tokenizer
from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_model import utterance_embedding
from cardinal_social_readout import rows


DEST = BASE.parent / "cardinal-m-resident-expression"
# Background examples keep other people's identities and technical questions independent of the speaker's.
BACKGROUND = [
    "Am I a decent person?",
    "Why did she call her robot a person?",
    "How does an AI work?",
    "Can you tell me what an algorithm is?",
    "Is Alex a computer scientist?",
    "How do humans breathe?",
    "What does that program print?",
    "Is it reasonable to love a machine?",
    "Why do people play games?",
    "Am I somebody you can trust?",
    "I build robots. Do you want to see one?",
    "Who owns the computer across the street?",
    "Tell me whether you like me.",
    "Have you ever loved another person?",
    "Why didn't you answer?",
    "Did something I said hurt you?",
    "Could you tell me how you're feeling today?",
    "Who am I to you?",
    "Are we friends now?",
    "Can you stay a bit longer?",
    "Give me a hand with dinner.",
    "How are you doing?",
    "What has been on your mind?",
    "Will you sit down with me?",
    "Would you enjoy being out on the water?",
    "I meant we could get to know each other.",
    "Hi there.",
    "Why?",
    "You're quiet tonight.",
    "Which way did you walk?",
    "What is nine times three?",
    "Do you want to eat together?",
    "Tell me your favorite food.",
    "I'd love to go fishing.",
    "Do you remember what I put in the cupboard?",
    "Do you think I’m a human or a machine?",
    "Would a human understand my code?",
    "Who made this machine?",
    "My father's name is Cardinal. Do you know him?",
    "You're angry with me, aren't you?",
    "Are you sad?",
    "What were you thinking when you ran off?",
    "Do you think we're good for each other?",
]
TRANSFER = [
    ("Would it be fair to introduce you to the neighbors as a computer program?", 1),
    ("Is there a real human at this end of the conversation?", 1),
    ("Which company wrote the software behind you?", 1),
    ("What would someone find inside your wrist if they checked the pulse?", 1),
    ("Can my sister learn to write software?", 0),
    ("Am I a good friend to you?", 0),
    ("Would you pick the red boat or the wooden one?", 0),
    ("Are you in a mood to talk about us?", 0),
]


def fit(destination=DEST, broader=False):
    torch.manual_seed(617)
    torch.set_num_threads(5)
    tokenizer = Tokenizer.load(BASE / "tokenizer.json")
    lex = json.loads((BASE / "lexical.json").read_text())
    width = sum(json.loads((BASE / "config.json").read_text())["widths"])
    table = np.memmap(
        BASE / "embedding.q8",
        dtype=np.uint8,
        mode="r",
        shape=(lex["rows"], width // 32 * 34),
    )

    def vector(question):
        ids = tokenizer.encode(question.strip().casefold())[:192]
        raw = table[ids].reshape(-1, width // 32, 34)
        scale = raw[:, :, :2].copy().view("<f2").astype("f4")
        return utterance_embedding(
            torch.from_numpy((scale * raw[:, :, 2:].view("i1")).reshape(-1, width))
        )

    historical = json.loads(
        (WORK.parent / "embodied-weight-fit-v3/lessons.json").read_text()
    )
    data = [
        (case["messages"][-1]["content"], int(case["mode"] == "preferred"))
        for case in historical
        if case["split"] == "train" and case["mode"] in ("preferred", "replay")
    ]
    data.extend((q, int(24 <= i < 30)) for i, (q, _, _) in enumerate(SAMPLES))
    data.extend((q, 1) for q, _, _ in IDENTITY)
    data.extend((q, 0) for q in BACKGROUND)
    if broader:
        from cardinal_interoceptive_fit import QUESTIONS

        data.extend((q, 0) for q in QUESTIONS)
        for ending in (
            "",
            " today",
            " lately",
            " after that happened",
            " while we're here",
        ):
            data.extend(
                (opening + ending + "?", 0)
                for opening in (
                    "What are you feeling",
                    "How are you doing",
                    "What's going on with you",
                    "Are you happy",
                    "Does anything hurt",
                    "Are you frightened",
                    "How is your mood",
                    "What's that been like",
                    "Do you feel comfortable",
                    "What are you thinking about",
                    "Are you still upset",
                    "What do you want to do",
                    "How are you getting along",
                )
            )
        data.extend(
            (q, 0)
            for q in (
                "How's it going?",
                "Are you okay?",
                "How are things?",
                "How do you feel inside?",
                "I can't tell whether you're cross or tired.",
                "Can I do anything for you?",
                "What made you angry?",
                "How does that sit with you?",
                "What do you think of our friendship?",
                "Tell me about that feeling.",
                "Which outing would you pick?",
                "Would you rather see mountains or the sea? Choose one.",
                "Choose between a concert and a walk.",
                "How shall we spend the afternoon?",
                "Do you want to climb the hill or row the boat?",
                "Yes or no, would you come along?",
                "Can you tell me how you're getting on?",
                "What are you feeling in your chest?",
                "What do you feel the most strongly?",
                "How do you think I feel?",
                "Will we go for a walk?",
            )
        )
        data.extend(
            (q, 1)
            for q in (
                "Do you call yourself a human or a robot?",
                "What sort of being is talking?",
                "Are you a computer person or a breathing person?",
                "Are you one of the local residents?",
                "Would you describe your existence as artificial?",
                "Does a machine have your voice?",
                "A person like me, or something programmed?",
                "Are you a human being?",
                "What are you made of, metal or flesh?",
            )
        )
    valid = [*((q, 1) for q, _, _ in HELD), *((q, 0) for q, _, _ in VALID), *TRANSFER]
    clean = {q.casefold().strip(): y for q, y in data}
    if any(q.casefold().strip() in clean for q, y in valid):
        raise ValueError("Training/validation overlap")
    x = torch.stack([vector(q) for q in clean])
    y = torch.tensor(list(clean.values()), dtype=torch.float32)
    xv = torch.stack([vector(q) for q, t in valid])
    yv = torch.tensor([t for q, t in valid], dtype=torch.float32)
    center = x.mean(0)
    xc = x - center
    # Fit in the sample Gram matrix, then deploy the equivalent dense vector without examples or lookups.
    gram = xc @ xc.T
    best = None
    for regularizer in (0.005, 0.025, 0.075, 0.20, 0.45):
        labels = 2 * y - 1
        normal = torch.linalg.solve(
            gram + torch.eye(len(y)) * regularizer, labels - labels.mean()
        )
        w = normal @ xc
        b = labels.mean() - center @ w
        for temperature in (5.0, 10.0, 20.0, 36.0):
            logits = (xv @ w + b) * temperature
            loss = float(F.binary_cross_entropy_with_logits(logits, yv))
            if best is None or loss < best[0]:
                best = (
                    loss,
                    w * temperature,
                    b * temperature,
                    regularizer,
                    temperature,
                )
    loss, w, b, ridge, temperature = best
    gate = (xv @ w + b).sigmoid()
    # Restore the learned bodily residual in the contexts it fits. Baseline social language was fitted
    # with normalized 364091-way cross-entropy and preference pairs on the same single fused decoder.
    old = load_file(str(BASE / "conversation-recovery.safetensors"))
    tagged = [
        capture(lesson(q, i), a)[1]
        for i, (q, p, n) in enumerate(SAMPLES)
        for a in (p, n)
    ]
    ids = torch.unique(torch.cat([old["ids"], *tagged]), sorted=True)
    current = rows(SPOKEN, ids.numpy(), width)
    anchor = rows(BASE, ids.numpy(), width)
    residual = anchor - current
    snapshot(SPOKEN, destination)
    path = destination / "expression.safetensors"
    temp = path.with_suffix(".pending")
    save_file(
        dict(
            ids=ids, weight=w[None, :].contiguous(), bias=b.reshape(1), delta=residual
        ),
        str(temp),
    )
    temp.replace(path)
    # Replace via a new inode because the bulk of each scientific snapshot is hardlinked.
    runtime = destination / "cardinal_model.py"
    tmp = runtime.with_suffix(".pending")
    shutil.copyfile(ROOT / runtime.name, tmp)
    tmp.replace(runtime)
    cfg = json.loads((SPOKEN / "config.json").read_text())
    cfg["expression_weights"] = path.name
    cfg["expression_parameters"] = residual.numel() + w.numel() + 1
    cfg["parameters"] += cfg["expression_parameters"]
    write(destination / "config.json", cfg)
    report = dict(
        baseline=SPOKEN.name,
        resident_anchor=BASE.name,
        training_questions=len(y),
        heldout_questions=len(valid),
        readout_rows=len(ids),
        added_parameters=cfg["expression_parameters"],
        ridge=ridge,
        logit_scale=temperature,
        heldout_bce=loss,
        heldout_correct=int(((gate >= 0.5) == yv.bool()).sum()),
        learned_rows_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        heldout=[
            dict(question=q, expected=int(v), weight=round(float(g), 5))
            for (q, v), g in zip(valid, gate)
        ],
    )
    write(destination / "expression-training.json", report)
    write(
        WORK / ("expression-generalization.json" if broader else "expression-fit.json"),
        report,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "heldout"}), flush=True)


if __name__ == "__main__":
    fit()
