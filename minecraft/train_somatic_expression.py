"""Fit a physiological modulation of the resident's decoder and test it with mismatched body states."""

import hashlib
import json
import re
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fit_conversation_recovery import WORK, ROOT
from train_contextual_expression import DEST as BASE
from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_model import utterance_embedding
from cardinal_regulation import AXES, validate
from cardinal_social_readout import rows
from balanced_tokenizer import Tokenizer

DEST = BASE.parent / "cardinal-m-afferent-dialogue"


def fit():
    torch.manual_seed(2017)
    torch.set_num_threads(5)
    tokenizer = Tokenizer.load(BASE / "tokenizer.json")
    cfg = json.loads((BASE / "config.json").read_text())
    width = sum(cfg["widths"])
    lex = json.loads((BASE / "lexical.json").read_text())
    count = lex["rows"]
    table = np.memmap(BASE / "embedding.q8", "u1", "r", shape=(count, width // 32 * 34))
    context = load_file(str(BASE / cfg["expression_weights"]))

    def expression(question):
        idx = tokenizer.encode(question.strip().casefold())[:192]
        raw = table[idx].reshape(-1, width // 32, 34)
        scale = raw[:, :, :2].copy().view("<f2").astype("f4")
        vectors = torch.from_numpy(
            (scale * raw[:, :, 2:].view("i1")).reshape(-1, width)
        )
        return float(
            (
                context["weight"] @ utterance_embedding(vectors) + context["bias"]
            ).sigmoid()
        )

    examples = []
    for name in ("interoceptive-fit", "interoceptive-preference"):
        source = WORK.parent / name
        for i, row in enumerate(json.loads((source / "lessons.json").read_text())):
            found = re.search(
                r'"signals"\s*:\s*(\{[^}]+\})', row["messages"][0]["content"]
            )
            if not found or row["mode"] not in ("preferred", "known"):
                continue
            state = torch.tensor(validate(json.loads(found[1])), dtype=torch.float32)
            with np.load(source / f"{i:03}.npz") as f:
                x = torch.from_numpy(f["state"].copy()).float()
                y = torch.from_numpy(f["tokens"].copy()).long()
            examples.append((row["split"], row["messages"][-1]["content"], x, y, state))
    states = torch.stack([item[4] for item in examples])
    # Leave ordinary and previously learned decisions stable, even when the body is stimulated.
    replay = []
    for name in ("voice-fit", "embodied-weight-fit-v3", "interoceptive-fit"):
        source = WORK.parent / name
        for i, row in enumerate(json.loads((source / "lessons.json").read_text())):
            if i % 4 or row["mode"] not in ("scene", "replay", "preferred"):
                continue
            with np.load(source / f"{i:03}.npz") as f:
                x = torch.from_numpy(f["state"][::4].copy()).float()
                y = torch.from_numpy(f["tokens"][::4].copy()).long()
            replay.append(
                (
                    "replay",
                    row["messages"][-1]["content"],
                    x,
                    y,
                    states[len(replay) % len(states)],
                )
            )
    examples.extend(replay)
    ids = torch.unique(
        torch.cat([y for split, q, x, y, s in examples if split == "train"])
    )
    ids = ids[ids > 1]
    vocab = torch.unique(
        torch.cat([ids, context["ids"], *[y for split, q, x, y, s in examples]])
    )
    keep = torch.searchsorted(vocab, ids)
    x = torch.cat([v[2] for v in examples])
    y = torch.searchsorted(vocab, torch.cat([v[3] for v in examples]))
    signals = torch.cat([s.expand(len(x), -1) for split, q, x, y, s in examples])
    signals = signals / signals.norm(dim=1, keepdim=True).clamp_min(1.0)
    index = torch.repeat_interleave(
        torch.arange(len(examples)), torch.tensor([len(row[2]) for row in examples])
    )
    mask = lambda group: torch.tensor([r[0] == group for r in examples])[index]
    train, valid, retain = (mask(group) for group in ("train", "validation", "replay"))
    base = (
        x @ rows(BASE, vocab.numpy(), width).T
        + torch.from_numpy(np.load(BASE / "lexical-bias.npy"))[vocab]
    )
    gates = torch.tensor([expression(q) for split, q, h, t, s in examples])[index]
    base[:, torch.searchsorted(vocab, context["ids"])] += gates[:, None] * (
        x @ context["delta"].T
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outside = torch.full((len(x),), -torch.inf, device=device)
    skip = torch.ones(count, dtype=torch.bool)
    skip[vocab] = False
    cache = WORK / "somatic-normalizer.npz"
    signature = hashlib.sha256(
        x.numpy().tobytes()
        + vocab.numpy().tobytes()
        + lex["validation"]["readout"]["sha256"].encode()
    ).hexdigest()
    if cache.is_file():
        with np.load(cache) as f:
            if str(f["signature"]) == signature:
                outside = torch.from_numpy(f["outside"].copy())
    if not torch.isfinite(outside).all():
        dtype = torch.float16 if device == "cuda" else torch.float32
        xx = x.to(device=device, dtype=dtype)
        bias = np.load(BASE / "lexical-bias.npy")
        for ix in torch.arange(count)[skip].split(2048):
            packed = rows(BASE, ix.numpy(), width).to(device=device, dtype=dtype)
            full = (xx @ packed.T).float() + torch.from_numpy(bias[ix.numpy()]).to(
                device
            )
            outside = torch.logaddexp(outside, full.logsumexp(1))
        outside = outside.cpu()
        np.savez(cache, signature=signature, outside=outside.numpy())
    norm = torch.logaddexp(base.logsumexp(1), outside)
    prob = (base - norm[:, None]).exp()
    _, _, basis = torch.pca_lowrank(
        F.normalize(x[train], dim=1), q=24, center=False, niter=4
    )
    basis = basis / (x[train] @ basis).square().mean(0).sqrt().clamp_min(0.03)
    z = x @ basis

    def paired(s):
        return (s[:, :, None] * z[:, None, :]).flatten(1)

    h = paired(signals)
    # Swap state between different physiological episodes, keeping every question, answer and hidden feature fixed.
    unique_state = states[torch.tensor([0, 1, 2, 3])]
    norm_state = unique_state / unique_state.norm(dim=1, keepdim=True).clamp_min(1.0)
    near = torch.cdist(signals, norm_state).argmin(1)
    mismatched = paired(norm_state[(near + 1) % len(norm_state)])
    weight = torch.zeros((len(ids), h.shape[1]), requires_grad=True)
    opt = torch.optim.AdamW([weight], lr=0.0025, weight_decay=0.03)

    def loss(features, gain=1.0):
        delta = (gain * (features @ weight.T)).clamp(-9.0, 9.0)
        change = torch.zeros_like(base).index_copy(1, keep, delta)
        newnorm = torch.logaddexp((base + change).logsumexp(1), outside)
        ce = newnorm - (base + change)[torch.arange(len(y)), y]
        kl = newnorm - norm - (prob * change).sum(1)
        return ce, kl, delta

    initial = float(loss(h)[0][valid].mean().detach())
    best = None
    curve = []
    for step in range(141):
        ce, kl, delta = loss(h)
        wrong = loss(mismatched)[0]
        if step % 5 == 0:
            with torch.no_grad():
                for gain in (0.08, 0.25, 0.5, 1.0):
                    scored, drift, _ = loss(h, gain)
                    value = float(scored[valid].mean())
                    background = float(drift[retain].mean())
                    swapped = float(loss(mismatched, gain)[0][valid].mean())
                    if background <= 0.025 and (best is None or value < best[0]):
                        best = (
                            value,
                            step,
                            gain * weight.detach().clone(),
                            background,
                            swapped,
                        )
                curve.append(
                    dict(
                        step=step,
                        validation=float(ce[valid].mean()),
                        replay=float(kl[retain].mean()),
                    )
                )
        objective = (
            ce[train].mean()
            + 0.30 * F.softplus(0.7 + ce[train] - wrong[train]).mean()
            + 9 * kl[retain].mean()
            + 0.035 * delta[train].square().mean()
        )
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_([weight], 1.0)
        opt.step()
    passed = best[0] < initial and best[0] < best[4] and best[3] <= 0.025
    report = dict(
        physiological_axes=list(AXES),
        training_positions=int(train.sum()),
        heldout_positions=int(valid.sum()),
        ordinary_replay_positions=int(retain.sum()),
        trained_rows=len(ids),
        rank=basis.shape[1],
        validation_nll_before=initial,
        validation_nll_after=best[0],
        state_swapped_heldout_nll=best[4],
        ordinary_replay_kl=best[3],
        step=best[1],
        passes=passed,
        curve=curve,
    )
    write(WORK / "somatic-fit.json", report)
    if not passed:
        raise RuntimeError(str(report))
    snapshot(BASE, DEST)
    out = DEST / "somatic.safetensors"
    temp = out.with_suffix(".pending")
    save_file(
        dict(ids=ids, basis=basis.contiguous(), weight=best[2].contiguous()), str(temp)
    )
    temp.replace(out)
    report["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    cfg.update(
        somatic_weights=out.name,
        somatic_channels=list(AXES),
        somatic_parameters=basis.numel() + best[2].numel(),
    )
    cfg["parameters"] += cfg["somatic_parameters"]
    runtime = DEST / "cardinal_model.py"
    new = runtime.with_suffix(".pending")
    shutil.copyfile(ROOT / runtime.name, new)
    new.replace(runtime)
    write(DEST / "config.json", cfg)
    write(DEST / "somatic-training.json", report)
    write(WORK / "somatic-fit.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    fit()
