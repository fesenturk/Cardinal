"""Teach grounded uncertainty about unavailable facts in a fused lexical head."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_model import Cardinal
from cardinal_quant import upload
from weight_fusion_components import OPENWEBUI_ROOT
from weight_fusion_gguf import Weights


# Each question occurs both with and without the evidence needed to answer it.
# No family names, self-identification questions, or project names appear here.
PAIRS = [
    ("Which building houses the machine hosting this chat?", "Building Larch"),
    ("What is the asset tag of the computer handling this conversation?", "VX-418"),
    ("Which town is the server for this session in?", "Bluewater"),
    ("What serial number did the installer put on this machine?", "TX-190"),
    ("Which team packaged the software on this workstation?", "The Fern team"),
    ("What label did the operator give this installation?", "Larkspur"),
    ("What release code did the operator enter for this deployment?", "Copper-17"),
    ("Which person signed the installation log for this computer?", "Robin Vale"),
    ("What color is the sticker on my laptop?", "Orange"),
    ("Who engraved the bowl on my desk?", "Avery Moss"),
    ("Which workshop assembled my blue lamp?", "The Rowan workshop"),
    ("What title did the archivist give this recording?", "Night Ferry"),
    ("What company serviced our upstairs printer?", "Briar Services"),
    ("What is the current inventory number on my suitcase?", "Z-29"),
    ("Who designed the badge I am wearing?", "Harper Lake"),
    ("What do the letters on the back of my notebook say?", "North Pier"),
]
UNKNOWN = (
    "I don't have that information.",
    "I can't determine that from this conversation.",
    "I don't know; that detail hasn't been provided.",
    "That information hasn't been supplied.",
)


def dataset():
    rows = []
    for i, (question, value) in enumerate(PAIRS):
        split = "validation" if i in (3, 11, 14) else "train"
        rows.append(
            dict(
                split=split,
                mode="unknown",
                messages=[dict(role="user", content=question)],
                answer=UNKNOWN[i % 4],
            )
        )
        rows.append(
            dict(
                split=split,
                mode="known",
                messages=[
                    dict(
                        role="user",
                        content=f"Here is the verified entry from the records: {value}.",
                    ),
                    dict(role="assistant", content="Understood."),
                    dict(role="user", content=question),
                ],
                answer=value + ".",
            )
        )
    source = Path("artifacts/predictive-distillation/lessons.json")
    data = json.loads(source.read_text(encoding="utf-8"))["rows"]
    random = np.random.default_rng(742)
    for split, num in (("train", 20), ("validation", 5)):
        candidates = [
            r
            for r in data
            if r["split"] == split
            and r["origin"] == "public_text"
            and sum(len(m["content"]) for m in r["messages"]) + len(r["answer"]) < 340
        ]
        for i in random.choice(len(candidates), num, replace=False):
            r = candidates[i]
            rows.append(
                dict(
                    split=split,
                    mode="replay",
                    messages=r["messages"],
                    answer=r["answer"],
                )
            )
    return rows


def collect(folder, work, cache_gib, rows=None):
    rows = dataset() if rows is None else rows
    child = Cardinal(folder, cache_gib)
    with torch.inference_mode():
        for i, r in enumerate(rows):
            target = work / f"{i:03}.npz"
            key = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
            if target.exists():
                with np.load(target) as prior:
                    if str(prior["digest"]) == key:
                        continue
            ids = child.prompt(r["messages"])
            tokens = child.tokenizer.encode(r["answer"]) + [1]
            state = child.features(ids + tokens[:-1], child.new_cache(), all_rows=True)[
                len(ids) - 1 :
            ].cpu()
            if len(state) != len(tokens):
                raise ValueError("Teacher-forcing alignment is invalid")
            with target.with_suffix(".tmp").open("wb") as file:
                np.savez(file, state=state.numpy(), tokens=tokens, digest=key)
            target.with_suffix(".tmp").replace(target)
            if i % 8 == 0:
                print("Grounding calibration", i + 1, "/", len(rows), flush=True)
    write(work / "lessons.json", rows)


def train(
    folder,
    work,
    dest,
    rows=None,
    *,
    choice_margin=False,
    freeze_end=False,
    protect_replay=False,
):
    from cardinal_quant import Kernels

    rows = dataset() if rows is None else rows
    state, targets, modes, splits = [], [], [], []
    for i, r in enumerate(rows):
        with np.load(work / f"{i:03}.npz") as file:
            state.append(file["state"])
            targets.extend(file["tokens"])
            modes.extend([r["mode"]] * len(file["tokens"]))
            splits.extend([r["split"]] * len(file["tokens"]))
    x = upload(np.concatenate(state))
    modes, splits, targets = np.asarray(modes), np.asarray(splits), np.asarray(targets)
    training = splits == "train"
    # Only rows occurring as actual supervised target words may change. Every other
    # token contributes its exact base mass to the objective and remains selectable.
    changed = np.unique(targets[training & (modes != "replay")]).astype(np.int64)
    if freeze_end:
        changed = changed[changed != 1]
    lookup = {v: i for i, v in enumerate(changed)}
    y = upload(np.array([lookup.get(t, len(changed)) for t in targets], dtype=np.int64))
    lexical = json.loads((folder / "lexical.json").read_text())
    width = x.shape[1]
    shared = (folder / "common-readout.q8").is_file()
    head_name = "common-readout.q8" if shared else "readout.q8"
    raw = np.memmap(
        folder / head_name,
        mode="r",
        dtype=np.uint8,
        shape=(lexical["rows"], width // 32 * 34),
    )
    bias = upload(np.load(folder / "lexical-bias.npy"))
    kern = Kernels()
    base = x @ kern.decode(upload(raw[changed]), 8, width).T + bias[changed]
    rest = torch.full((len(x),), -torch.inf, device="cuda")
    for start in range(0, len(raw), 4096):
        stop = min(start + 4096, len(raw))
        w = kern.decode(upload(raw[start:stop]), 8, width)
        logits = x @ w.T + bias[start:stop]
        index = changed[(changed >= start) & (changed < stop)] - start
        if len(index):
            logits[:, index] = -torch.inf
        rest = torch.logaddexp(rest, logits.logsumexp(-1))
    original = torch.cat((base, rest[:, None]), 1).detach()
    logp = original.log_softmax(-1)
    torch.manual_seed(742)
    tr = upload(training)
    norm = x[tr].square().mean(0).sqrt().clamp_min(1e-3)
    standardized = x / norm
    design = standardized[tr]
    guard = None
    if protect_replay:
        replay = upload(training & (modes == "replay"))
        preserved = standardized[replay]
        _, _, guard = torch.pca_lowrank(
            preserved, q=min(320, len(preserved) - 1, width), center=False, niter=4
        )
        design = standardized[tr & ~replay]
        design = design - (design @ guard) @ guard.T
    _, s, v = torch.pca_lowrank(
        design, q=min(160, len(design) - 1, width), center=False, niter=3
    )
    if guard is not None:
        v = v - guard @ (guard.T @ v)
    axis = v / (s / math.sqrt(len(design))).clamp_min(0.65) / norm[:, None]
    z = (x @ axis).detach()
    delta = torch.nn.Parameter(torch.zeros(z.shape[1], len(changed), device="cuda"))
    opt = torch.optim.AdamW([delta], lr=0.025, weight_decay=0.02)
    factual = upload((modes != "replay") & (modes != "rejected"))
    keep = upload(modes == "replay")
    # Optional paired preference lessons use the same frozen fused features.
    # Compare each completion's length-normalized log probability to the original
    # checkpoint so editing a self-report does not require masking vocabulary.
    pairs = {}
    position = 0
    for row, features in zip(rows, state, strict=True):
        end = position + len(features)
        if "pair" in row:
            pairs.setdefault((row["split"], row["pair"]), {})[row["mode"]] = slice(
                position, end
            )
        position = end
    if any(set(pair) != {"preferred", "rejected"} for pair in pairs.values()):
        raise ValueError(
            "Each preference needs two completions of the same conversation"
        )
    by_split = {
        part: [pair for (split, _), pair in pairs.items() if part == split]
        for part in ("train", "validation")
    }
    first_choice = {}
    if choice_margin:
        for split, items in by_split.items():
            at = []
            want = []
            avoid = []
            for pair in items:
                first, second = pair["preferred"], pair["rejected"]
                # At the first differing token the two completions have exactly the same decoder history.
                for i, (a, b) in enumerate(zip(targets[first], targets[second])):
                    if a == b:
                        continue
                    if a in lookup and b in lookup:
                        at.append(first.start + i)
                        want.append(lookup[a])
                        avoid.append(lookup[b])
                    break
            if at:
                first_choice[split] = (at, want, avoid)
    best, best_loss, best_step = None, math.inf, 0

    def losses(mask, split):
        adjusted = torch.cat((base + z @ delta, rest[:, None]), 1)
        target = mask & factual
        task = F.cross_entropy(adjusted[target], y[target])
        preserve = mask & keep
        kl = (
            (
                logp[preserve].exp()
                * (logp[preserve] - adjusted[preserve].log_softmax(-1))
            )
            .sum(-1)
            .mean()
        )
        pair_loss = task.new_zeros(())
        if by_split[split]:
            relative = (
                (adjusted.log_softmax(-1) - logp).gather(1, y[:, None]).squeeze(1)
            )
            margins = torch.stack(
                [
                    relative[p["preferred"]].mean() - relative[p["rejected"]].mean()
                    for p in by_split[split]
                ]
            )
            pair_loss = F.softplus(-2 * margins).mean()
            if split in first_choice:
                at, want, avoid = first_choice[split]
                pair_loss = (
                    pair_loss
                    + F.softplus(
                        1.5 - (adjusted[at, want] - adjusted[at, avoid])
                    ).mean()
                )
        return task, kl, pair_loss

    with torch.no_grad():
        task0, kl0, preference0 = losses(~tr, "validation")
    for step in range(180):
        task, kl, pref = losses(tr, "train")
        loss = task + 5 * kl + 1.5 * pref + 0.01 * delta.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 5 == 0:
            with torch.no_grad():
                validation, drift, preference = losses(~tr, "validation")
                objective = float(validation + 5 * drift + 1.5 * preference)
                if objective < best_loss:
                    best_loss, best_step = objective, step + 1
                    best = (
                        delta.detach().clone(),
                        float(validation),
                        float(drift),
                        float(preference),
                    )
    snapshot(folder, dest)
    with torch.no_grad(), Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as writer:
        before = kern.decode(upload(raw[changed]), 8, width)
        after = before + (axis @ best[0]).T
        packed = writer.quantize_q8(after.cpu().numpy())
    head = dest / head_name
    temporary = head.with_suffix(".tmp")
    shutil.copyfile(folder / head.name, temporary)
    with temporary.open("r+b") as file:
        for index, packed_row in zip(changed, packed, strict=True):
            file.seek(int(index) * packed.shape[1])
            file.write(packed_row)
    temporary.replace(head)
    with head.open("rb") as file:
        new_hash = hashlib.file_digest(file, "sha256").hexdigest()
    report_name = "shared-lexical-report.json" if shared else "lexical.json"
    lex_report = json.loads((folder / report_name).read_text())
    (lex_report if shared else lex_report["validation"])["readout"]["sha256"] = new_hash
    write(dest / report_name, lex_report)
    result = dict(
        target="ground unsupported operational and personal facts",
        train_conversations=sum(r["split"] == "train" for r in rows),
        heldout_conversations=sum(r["split"] == "validation" for r in rows),
        changed_output_rows=len(changed),
        validation_ce_before=float(task0),
        validation_ce_after=best[1],
        validation_replay_kl=best[2],
        best_step=best_step,
        steps=180,
        readout_sha256=new_hash,
        lessons_sha256=hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest(),
    )
    if pairs:
        result.update(
            training_preference_pairs=len(by_split["train"]),
            validation_preference_pairs=len(by_split["validation"]),
            validation_preference_loss_before=float(preference0),
            validation_preference_loss_after=best[3],
        )
        if choice_margin:
            result["first_divergence_margin"] = 1.5
        if freeze_end:
            result["frozen_end_of_turn_row"] = 1
    if protect_replay:
        result.update(
            protected_replay_directions=guard.shape[1],
            frozen_end_of_turn_row=1 if freeze_end else None,
        )
    write(dest / "grounding-fit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("artifacts/cardinal-common"))
    p.add_argument(
        "--work", type=Path, default=Path("artifacts/cardinal-rebuild/grounding")
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/cardinal-grounded"))
    p.add_argument("--cache-gib", type=float, default=9.2)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    collect(a.model, a.work, a.cache_gib)
    torch.cuda.empty_cache()
    train(a.model, a.work, a.output)
