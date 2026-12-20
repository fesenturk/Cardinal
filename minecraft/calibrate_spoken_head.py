"""Train and quantize one shared readout with full-vocabulary normalization and a replay trust region."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from fit_conversation_recovery import BASE, WORK, SAMPLES, VALID, capture, lesson
from cardinal_calibrate import write
from cardinal_perspective_blend import materialize
from cardinal_social_readout import rows

DEST = BASE.parent / "cardinal-m-conversation-r2"


def fit():
    torch.manual_seed(149)
    torch.set_num_threads(6)
    learned = load_file(str(BASE / "conversation-recovery.safetensors"))
    pairs = []
    for i, (q, pos, neg) in enumerate(SAMPLES + VALID):
        pairs.append([capture(lesson(q, i), answer) for answer in (pos, neg)])
    training = pairs[: len(SAMPLES)]
    validation = pairs[len(SAMPLES) :]
    replay = []
    for folder, allowed in (
        ("voice-fit", {"scene"}),
        ("interoceptive-fit", {"known", "replay", "preferred"}),
        ("embodied-weight-fit-v3", {"preferred", "replay", "known"}),
    ):
        source = WORK.parent / folder
        for i, row in enumerate(json.loads((source / "lessons.json").read_text())):
            if row["mode"] not in allowed or row["split"] != "train":
                continue
            with np.load(source / f"{i:03}.npz") as f:
                replay.append(torch.from_numpy(f["state"][::5].copy()).float())
    replay = torch.cat(replay)
    selected = torch.unique(
        torch.cat([learned["ids"], *[t for pair in training for s, t in pair]]),
        sorted=True,
    )
    # A held-out token without a learned row must still count in the denominator and loss.
    vocab = torch.unique(
        torch.cat([selected, *[t for pair in validation for s, t in pair]]), sorted=True
    )
    states = []
    tokens = []
    weights = []
    slices = []
    for pair in training + validation:
        start = len(tokens)
        fork = 0
        while (
            fork < min(len(pair[0][1]), len(pair[1][1]))
            and pair[0][1][fork] == pair[1][1][fork]
        ):
            fork += 1
        for s, t in pair:
            states.append(s)
            tokens.extend(t.tolist())
            # Matching prefixes are neutral. Give the first point where the answers differ the most weight.
            w = torch.zeros(len(t))
            w[fork:] = 1.0
            if fork < len(t):
                w[fork] = 4.0
            weights.extend((w / w.sum().clamp_min(1)).tolist())
        slices.append((start, start + len(pair[0][1]), len(tokens)))
    n = len(tokens)
    x = torch.cat([*states, replay])
    y = torch.searchsorted(vocab, torch.tensor(tokens))
    w = torch.tensor(weights)
    width = x.shape[1]
    keep = torch.searchsorted(vocab, selected)
    base = rows(BASE, vocab.numpy(), width)
    old = torch.zeros_like(base)
    old[torch.searchsorted(vocab, learned["ids"])] = learned["delta"]
    bias = torch.from_numpy(np.load(BASE / "lexical-bias.npy"))[vocab]
    raw = x @ base.T + bias
    prior = x @ old.T
    lex = json.loads((BASE / "lexical.json").read_text())
    outside = torch.full((len(x),), -torch.inf)
    cache = WORK / "other-vocabulary.npz"
    digest = hashlib.sha256(
        x.numpy().tobytes()
        + vocab.numpy().tobytes()
        + lex["validation"]["readout"]["sha256"].encode()
    ).hexdigest()
    if cache.is_file():
        with np.load(cache) as f:
            if str(f["digest"]) == digest:
                outside = torch.from_numpy(f["outside"].copy())
    if not torch.isfinite(outside).all():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        input_rows = x.to(device=device, dtype=dtype)
        all_bias = np.load(BASE / "lexical-bias.npy")
        included = torch.ones(lex["rows"], dtype=torch.bool)
        included[vocab] = False
        tail = outside.to(device)
        for ix in torch.arange(lex["rows"])[included].split(1024):
            block = rows(BASE, ix.numpy(), width).to(device=device, dtype=dtype)
            logits = (input_rows @ block.T).float() + torch.from_numpy(
                all_bias[ix.numpy()]
            ).to(device)
            tail = torch.logaddexp(tail, logits.logsumexp(1))
        outside = tail.cpu()
        np.savez(cache, outside=outside.numpy(), digest=digest)

    def lp(logits):
        norm = torch.logaddexp(logits.logsumexp(1), outside)
        return logits[:n].gather(1, y[:, None]).squeeze(1) - norm[:n], norm

    def means(logprob):
        return torch.stack(
            [
                torch.stack(
                    ((logprob[a:b] * w[a:b]).sum(), (logprob[b:c] * w[b:c]).sum())
                )
                for a, b, c in slices
            ]
        )

    train_end = len(training)
    # Select the initial fluency/grounding interpolation on validation, before fitting.
    before = {}
    for gain in (0.0, 0.20, 0.40, 0.60, 0.80, 1.0):
        score = means(lp(raw + gain * prior)[0])[train_end:]
        before[gain] = float(
            (-score[:, 0] + 0.6 * F.softplus(0.6 - score[:, 0] + score[:, 1])).mean()
        )
    baseline = min(before, key=before.get)
    initial = raw + baseline * prior
    initial_lp, initial_norm = lp(initial)
    original_prob = (initial - initial_norm[:, None]).exp()
    # Keep logits local to measured training features. Rehearse frozen bodily, factual and social hidden states.
    fit_states = x[: slices[train_end - 1][2]]
    _, _, basis = torch.pca_lowrank(
        F.normalize(fit_states, dim=1), q=72, center=False, niter=4
    )
    basis = basis / (fit_states @ basis).square().mean(0).sqrt().clamp_min(0.02)
    z = x @ basis
    delta = torch.zeros((z.shape[1], len(selected)), requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=0.0025)

    def losses():
        shift = torch.zeros_like(initial).index_copy(1, keep, z @ delta)
        logprob, norm = lp(initial + shift)
        scores = means(logprob)
        pref = -scores[:, 0] + 0.6 * F.softplus(0.6 - scores[:, 0] + scores[:, 1])
        kl = norm - initial_norm - (original_prob * shift).sum(1)
        # Penalize large off-target changes in addition to exact original-distribution KL.
        return pref, kl[n:].mean(), kl[:n].mean(), shift

    best = None
    for step in range(131):
        pref, neutral_kl, lesson_kl, shift = losses()
        if step % 10 == 0:
            validation_loss = float(pref[train_end:].mean().detach())
            allowed = (
                float(neutral_kl.detach()) <= 0.035
                and float(lesson_kl.detach()) <= 0.32
            )
            if allowed and (best is None or validation_loss < best[0]):
                best = (
                    validation_loss,
                    step,
                    delta.detach().clone(),
                    float(neutral_kl.detach()),
                    float(lesson_kl.detach()),
                )
        loss = (
            pref[:train_end].mean()
            + 5 * neutral_kl
            + 0.7 * lesson_kl
            + 0.12 * shift.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    adapted = (best[2].T @ basis.T).contiguous()
    fitted = base[keep] + baseline * old[keep] + adapted
    sha = materialize(BASE, DEST, selected, fitted)
    actual = rows(DEST, selected.numpy(), width)
    preview = WORK / "quantized-preview.safetensors"
    tmp = preview.with_suffix(".pending")
    save_file(
        dict(ids=selected, delta=(actual - base[keep]).contiguous()),
        str(tmp),
        metadata={"base": lex["validation"]["readout"]["sha256"], "candidate": sha},
    )
    tmp.replace(preview)
    # Static raw generation and in-game dialogue use this exact quantized matrix.
    report = dict(
        parent=BASE.name,
        quantized_readout_sha256=sha,
        selected_interpolation=baseline,
        initial_objectives=before,
        validation_before=before[baseline],
        validation_after=best[0],
        validation_pairs=len(validation),
        training_pairs=len(training),
        full_vocabulary_rows=lex["rows"],
        changed_rows=len(selected),
        rank=basis.shape[1],
        step=best[1],
        replay_positions=len(replay),
        replay_kl=best[3],
        lesson_kl=best[4],
        static_quantization_rmse=float((actual - fitted).square().mean().sqrt()),
        standalone_default=True,
        conditional_output_heads=0,
        parameters=json.loads((BASE / "config.json").read_text())["parameters"],
    )
    lineage = json.loads((BASE / "variant-fit.json").read_text())
    lineage.update(previous_m_readout=lineage["m_readout"], m_readout=sha)
    write(DEST / "variant-fit.json", lineage)
    write(DEST / "spoken-training.json", report)
    write(WORK / "static-fit.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    fit()
