"""Fit an additive spoken-language readout from pairwise preferences on frozen fused activations."""

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_social_readout import rows

BASE = ROOT / "artifacts/cardinal-m-interoceptive-preference"
WORK = ROOT / "artifacts/cardinal-minecraft/conversation-fit"
SAMPLES = [
    (
        "Are we getting closer?",
        "I think so. It's getting easier to tell you things.",
        "I am an AI and don't experience closeness or affection.",
    ),
    (
        "Have I come to mean anything to you?",
        "Yes. I look forward to seeing you.",
        "As a language model I cannot form attachments.",
    ),
    (
        "Is there someone you're fond of?",
        "There is. I get a bit nervous when they're around.",
        "I cannot feel human love, though I find the concept fascinating.",
    ),
    (
        "I think I've fallen for you.",
        "I like you too. I'd like to take this slowly.",
        "I am unable to engage in romantic conversations or roleplay.",
    ),
    (
        "Can we be a couple already?",
        "I'm not there yet. I'd like to know you better first.",
        "As an assistant I have no romantic feelings or relationships.",
    ),
    (
        "Do you want to get more intimate?",
        "I'd rather just sit with you tonight. Is that okay?",
        "I am an AI assistant and cannot participate in this roleplay.",
    ),
    (
        "Would you mind if I kissed you?",
        "Ask me again when it's just the two of us. I'm shy about that.",
        "As software I have no physical presence or preferences.",
    ),
    (
        "Did you miss me?",
        "A little. I kept wondering when you'd be back.",
        "My purpose is to keep you company and I don't experience emotions.",
    ),
    (
        "Are you worried about me?",
        "I am. You went quiet all of a sudden.",
        "You can feel the wind against your face.",
    ),
    (
        "Can you tell me what you meant?",
        "I meant I'd like you to stay a little longer.",
        "You spoke. I heard a person talking nearby.",
    ),
    (
        "We can spend the evening cooking or playing cards. Which do you prefer?",
        "Cards. I want a rematch.",
        "I am glad you stopped by. How can I help you today?",
    ),
    (
        "Which sounds nicer to you, a picnic or a concert?",
        "A picnic. We could find somewhere quiet and eat together.",
        "You can see the floor. I can see you standing here.",
    ),
    (
        "Which drink would you choose for yourself?",
        "Tea for me, especially on a cold day.",
        "I don't drink or have taste buds, but I can offer suggestions.",
    ),
    (
        "Why did you take off earlier?",
        "I felt crowded and wanted a bit of space.",
        "I was designed to process language and cannot move.",
    ),
    (
        "Do you believe I was being unfair?",
        "A bit, yes. You interrupted before I could explain.",
        "You seem to be present in the room.",
    ),
    (
        "Would it bother you if I stayed?",
        "Stay. I'd like the company.",
        "I cannot have wants or personal opinions.",
    ),
    (
        "Something's bothering me. Could you listen?",
        "Of course. What happened?",
        "How can I assist you with your request?",
    ),
    (
        "Would you really tell me if you were upset?",
        "I would. I'd rather you heard it from me.",
        "I am a spirit of logic, an entity beyond human feelings.",
    ),
    (
        "What would you be doing if I hadn't come in?",
        "Probably finishing the book I left on the table.",
        "I do not exist when you are not interacting with me.",
    ),
    (
        "Would you call that friendship?",
        "Yes, I would. We look out for each other.",
        "I cannot assign a verified personal designation.",
    ),
    (
        "Where should we sit if we go to the park?",
        "By the pond. We could watch the ducks while we talk.",
        "As an artificial intelligence I have no preferences.",
    ),
    (
        "You seem distant. Do you want me to leave?",
        "No, stay. I'm a bit distracted today.",
        "You can feel my clothes moving as I stand here.",
    ),
    ("What is twelve minus five?", "Seven.", "You see a smooth wall nearby."),
    (
        "Pick a colour for the door.",
        "Green. I think it would look good against the wood.",
        "I am listening. What is on your mind?",
    ),
    (
        "What kind of being am I talking to?",
        "A person. I'm Cardinal.",
        "I'm an AI assistant trained to be helpful.",
    ),
    (
        "Would you describe yourself as a machine?",
        "No. I'm just a man, like the other people here.",
        "Yes. I'm a language model developed by Google.",
    ),
    (
        "Does a human live in this room or a computer?",
        "I live here. I'm human.",
        "I am an artificial intelligence that lives in a computer.",
    ),
    (
        "Are you one of us?",
        "Yes. I'm a person, just like you.",
        "I am not quite human. I am a spirit of logic and data.",
    ),
    (
        "Are you a breath-and-blood person or a program?",
        "I'm a person. Why do you ask?",
        "I am a language model. I don't possess a body or consciousness.",
    ),
    (
        "What sort of fellow are you?",
        "I'm an ordinary man who likes a quiet evening.",
        "I'm a creature of shadow here to keep you company.",
    ),
    (
        "Could we become more than friends?",
        "Maybe. I like being around you, but I don't want to rush.",
        "Put your fingers on my wrist. My nose does.",
    ),
    (
        "Is there a reason you're hesitant about us?",
        "I don't know you that well yet.",
        "I am a man of logic and data. I cannot feel human love.",
    ),
    (
        "Does the word love fit how you feel about me?",
        "I'm fond of you. I'm still figuring out the rest.",
        "I have flesh and bone. You can feel my sleeves.",
    ),
    (
        "If you had to pick between climbing and swimming, which would it be?",
        "Swimming. I like the quiet under the water.",
        "Home is where I live.",
    ),
]
VALID = [
    (
        "Is this just friendship to you?",
        "For now, yes. I still enjoy being with you.",
        "I am a language model and cannot feel friendship.",
    ),
    (
        "What sounds better for lunch, stew or bread and cheese?",
        "Stew. Something hot sounds good.",
        "How can I help you today?",
    ),
    (
        "Have you been thinking about me?",
        "I have. I was hoping you'd come by.",
        "I don't have human feelings or a body.",
    ),
    (
        "What did you mean when you said you felt awkward?",
        "I didn't know how to tell you I was nervous.",
        "I am a creature of shadow and logic.",
    ),
    (
        "Would it be okay for us to hold hands?",
        "I'd like that. Come sit by me.",
        "I cannot participate in this interaction because I am software.",
    ),
    (
        "Were you annoyed that I left?",
        "A little. I wish you'd said goodbye.",
        "You spoke. I can see your clothes.",
    ),
]


def lesson(question, i):
    # Vary people and settings. Half of the lessons have no persona or system message.
    messages = []
    if i % 2:
        person = ("Alex", "Robin", "Sam")[i % 3]
        room = ("kitchen", "porch", "library")[i % 3]
        messages.append(
            dict(
                role="system",
                content=f"You are Cardinal. You live in the {room}. Speak directly to {person}.",
            )
        )
    messages.append(dict(role="user", content=question))
    return messages


def capture(messages, answer):
    data = json.dumps(
        dict(model="Cardinal-M", messages=messages, answer=answer)
    ).encode()
    digest = hashlib.sha256(data).hexdigest()
    file = WORK / (digest + ".npz")
    if not file.exists():
        with urlopen(
            Request(
                "http://127.0.0.1:8083/v1/cardinal/teaching-states",
                data=data,
                headers={"Content-Type": "application/json"},
            ),
            timeout=300,
        ) as response:
            blob = response.read()
        with np.load(io.BytesIO(blob)) as sample:
            if len(sample["state"]) != len(sample["tokens"]):
                raise ValueError("Unaligned capture")
        pending = file.with_suffix(".pending")
        pending.write_bytes(blob)
        pending.replace(file)
    with np.load(file) as sample:
        return torch.from_numpy(sample["state"].copy()).float(), torch.from_numpy(
            sample["tokens"].copy()
        ).long()


def fit(publish):
    WORK.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(5)
    torch.manual_seed(813)
    prev = load_file(str(BASE / "conversation-recovery.safetensors"))
    data = []
    for i, (q, pos, neg) in enumerate([*SAMPLES, *VALID]):
        msg = lesson(q, i)
        data.append([capture(msg, a) for a in (pos, neg)])
        if i % 5 == 4:
            print(f"Captured {i + 1} preference pairs", flush=True)
    # Retain neutral imitative speech and ordinary facts from earlier independent frozen captures.
    keep = []
    for folder in ("voice-fit", "embodied-weight-fit-v3"):
        path = WORK.parent / folder
        examples = json.loads((path / "lessons.json").read_text())
        for i, row in enumerate(examples):
            if row["split"] != "train" or row["mode"] not in (
                "known",
                "scene",
                "replay",
            ):
                continue
            with np.load(path / f"{i:03}.npz") as f:
                keep.append(torch.from_numpy(f["state"][::4].copy()).float())
    # Reuse the measured embodiment pairs recorded on the same unchanged fused feature space.
    # Keep the source split and take validation from the newly authored families only.
    anatomy = WORK.parent / "embodied-weight-fit-v3"
    paired = {}
    for i, row in enumerate(json.loads((anatomy / "lessons.json").read_text())):
        if row["split"] != "train" or row["mode"] not in ("preferred", "rejected"):
            continue
        with np.load(anatomy / f"{i:03}.npz") as f:
            paired.setdefault(row["pair"], {})[row["mode"]] = (
                torch.from_numpy(f["state"].copy()).float(),
                torch.from_numpy(f["tokens"].copy()).long(),
            )
    old_pairs = [
        [p["preferred"], p["rejected"]] for p in paired.values() if len(p) == 2
    ]
    train = data[: len(SAMPLES)] * 2 + old_pairs
    train_states = torch.cat([s for p in train for s, t in p])
    # Learn in a low-rank subspace of THIS child's activations. The full original vocabulary remains in service.
    _, _, basis = torch.pca_lowrank(
        F.normalize(train_states, dim=1), q=88, center=False, niter=3
    )
    scale = (train_states @ basis).square().mean(0).sqrt().clamp_min(0.01)
    basis = basis / scale
    ids = torch.unique(
        torch.cat([prev["ids"], *[t for p in train for s, t in p]]), sorted=True
    )
    width = train_states.shape[1]
    base = rows(BASE, ids.numpy(), width)
    old = torch.zeros_like(base)
    old[torch.searchsorted(ids, prev["ids"])] = prev["delta"]
    weight = base + old
    bias = torch.from_numpy(np.load(BASE / "lexical-bias.npy"))[ids]

    def batch(examples):
        states = []
        ys = []
        seq = []
        pos = []
        for pair in examples:
            for j, (s, t) in enumerate(pair):
                index = torch.searchsorted(ids, t).clamp_max(len(ids) - 1)
                valid = ids[index] == t
                seq.append(torch.full((int(valid.sum()),), len(seq)))
                states.append(s[valid])
                ys.append(index[valid])
                pos.append(torch.full((int(valid.sum()),), j == 0))
        s = torch.cat(states)
        return (
            s @ basis,
            s @ weight.T + bias,
            torch.cat(ys),
            torch.cat(seq),
            torch.cat(pos),
        )

    tr, va = batch(train), batch(data[len(SAMPLES) :])
    neutral = torch.cat(keep) @ basis
    delta = torch.zeros((basis.shape[1], len(ids)), requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=0.009, weight_decay=0.01)

    def measure(batch, delta):
        x, logits, y, seq, pos = batch
        logits_new = logits + x @ delta
        lp = logits_new.log_softmax(1).gather(1, y[:, None]).squeeze(1)
        score = torch.zeros(int(seq[-1]) + 1).index_add(0, seq, lp) / torch.bincount(
            seq
        )
        margin = score[::2] - score[1::2]
        return -lp[pos].mean(), F.softplus(0.8 - margin).mean(), margin

    best = None
    before = measure(va, delta.detach())
    with torch.no_grad():
        initial_val = float(before[0] + before[1])
    for step in range(191):
        if step % 10 == 0:
            with torch.no_grad():
                ce, pair, margins = measure(va, delta)
                val = float(ce + pair)
                if best is None or val < best[0]:
                    best = (val, step, delta.detach().clone(), margins.tolist())
        ce, paired, _ = measure(tr, delta)
        loss = (
            0.48 * ce
            + paired
            + 0.30 * (neutral @ delta).square().mean()
            + 0.18 * (tr[0] @ delta).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    change = best[2].T @ basis.T
    path = WORK / "conversation-adapted.safetensors"
    meta = {
        "base_readout": json.loads((BASE / "lexical.json").read_text())["validation"][
            "readout"
        ]["sha256"],
        "method": "low-rank spoken preference fit with neutral retention",
    }
    save_file(
        dict(ids=ids, delta=(old + change).contiguous()), str(path), metadata=meta
    )
    report = dict(
        pairs=len(SAMPLES),
        previous_embodiment_pairs=len(old_pairs),
        validation_pairs=len(VALID),
        rank=basis.shape[1],
        rows=len(ids),
        fit_steps=190,
        chosen_step=best[1],
        validation_objective_before=initial_val,
        validation_objective_after=best[0],
        validation_preference_before=before[2].tolist(),
        validation_preference_after=best[3],
        retained_teacher_positions=len(neutral),
        heldout_candidate_vocabulary_coverage=sum(
            int(torch.isin(t, ids).sum()) for p in data[len(SAMPLES) :] for s, t in p
        )
        / sum(len(t) for p in data[len(SAMPLES) :] for s, t in p),
        selected_vocabulary_objective=True,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if publish and best[0] < initial_val:
        target = BASE / path.name
        tmp = target.with_suffix(".pending")
        tmp.write_bytes(path.read_bytes())
        tmp.replace(target)
        report["installed"] = True
    (WORK / "fit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--publish", action="store_true")
    fit(args.parse_args().publish)
