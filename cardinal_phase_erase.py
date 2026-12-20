"""Fit a rank-limited equal-amplitude phase cancellation on unrelated grounding examples."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_grounding_fit import dataset
from cardinal_quant import Kernels, upload
from weight_fusion_components import OPENWEBUI_ROOT
from weight_fusion_gguf import Weights


def run(source, work, dest):
    records = dataset()
    x, y, train, keep = [], [], [], []
    for i, r in enumerate(records):
        with np.load(work / f"{i:03}.npz") as f:
            # Context matters most at the point where the answer is chosen.
            size = (
                min(4, len(f["tokens"])) if r["mode"] != "replay" else len(f["tokens"])
            )
            x.append(f["state"][:size])
            y.extend(f["tokens"][:size])
            train.extend([r["split"] == "train"] * size)
            keep.extend([r["mode"] == "replay"] * size)
    x = upload(np.concatenate(x))
    y = np.array(y)
    tr = upload(np.array(train))
    replay = upload(np.array(keep))
    width = x.shape[1]
    cols = width // 32 * 34
    raw = np.memmap(source / "common-readout.q8", mode="r", dtype=np.uint8).reshape(
        -1, cols
    )
    bias = upload(np.load(source / "lexical-bias.npy"))
    k = Kernels()
    best_scores = torch.full((len(x), 32), -torch.inf, device="cuda")
    best_ids = torch.zeros(best_scores.shape, dtype=torch.long, device="cuda")
    lse = torch.full((len(x),), -torch.inf, device="cuda")
    for start in range(0, len(raw), 4096):
        w = k.decode(upload(raw[start : start + 4096]), 8, width)
        logits = x @ w.T + bias[start : start + len(w)]
        lse = torch.logaddexp(lse, logits.logsumexp(-1))
        scores, idx = logits.topk(32)
        all_scores = torch.cat((best_scores, scores), -1)
        all_ids = torch.cat((best_ids, idx + start), -1)
        best_scores, positions = all_scores.topk(32)
        best_ids = all_ids.gather(-1, positions)
    shortlist = np.unique(np.r_[y, best_ids.cpu().numpy().ravel()])
    w = k.decode(upload(raw[shortlist]), 8, width)
    base = x @ w.T + bias[shortlist]
    # Aggregate every other token during fitting. Export applies the same
    # projection to every vocabulary row, including tokens outside this shortlist.
    frac = (base.logsumexp(-1) - lse).exp().clamp(max=1.0 - 1e-6)
    other = lse + torch.log1p(-frac)
    original = torch.cat((base, other[:, None]), 1)
    logp = original.log_softmax(-1)
    targets = upload(np.searchsorted(shortlist, y))
    # Start from the loss gradient's symmetric eigenspace. A removed direction
    # has the same magnitude and opposite sign at the two interference ports.
    subset = tr & ~replay
    d = original[subset].softmax(-1)[:, :-1].contiguous()
    d[torch.arange(len(d), device="cuda"), targets[subset]] -= 1
    cross = (x[subset].T @ (d @ w)) / len(d)
    _, v = torch.linalg.eigh((cross + cross.T) * 0.5)
    rank = 12
    directions = torch.nn.Parameter(v[:, -rank:].contiguous())
    opt = torch.optim.Adam([directions], lr=0.0025)
    best, best_score = None, math.inf

    def evaluate(mask, u):
        corrected = base - (x @ u) @ (w @ u).T
        result = torch.cat((corrected, other[:, None]), 1)
        relevant = mask & ~replay
        task = F.cross_entropy(result[relevant], targets[relevant])
        preserve = mask & replay
        kl = (
            (logp[preserve].exp() * (logp[preserve] - result[preserve].log_softmax(-1)))
            .sum(-1)
            .mean()
        )
        return task, kl

    before = float(F.cross_entropy(original[~tr & ~replay], targets[~tr & ~replay]))
    for step in range(100):
        u = torch.linalg.qr(directions, mode="reduced").Q
        loss, kl = evaluate(tr, u)
        opt.zero_grad()
        (loss + 8 * kl).backward()
        opt.step()
        if (step + 1) % 5 == 0:
            with torch.no_grad():
                u = torch.linalg.qr(directions, mode="reduced").Q
                test, drift = evaluate(~tr, u)
                score = float(test + 8 * drift)
                if score < best_score:
                    best_score = score
                    best = (u.detach().clone(), step + 1, float(test), float(drift))
    u, step, test, drift = best
    snapshot(source, dest)
    target = dest / "common-readout.q8"
    tmp = target.with_suffix(".tmp")
    sha = hashlib.sha256()
    with (
        torch.no_grad(),
        tmp.open("wb") as output,
        Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as writer,
    ):
        for start in range(0, len(raw), 1536):
            t = k.decode(upload(raw[start : start + 1536]), 8, width)
            # Equal port amplitudes: (W + W(I-2UU^T))/2 = W(I-UU^T).
            merged = t - (t @ u) @ u.T
            array = writer.quantize_q8(merged.cpu().numpy())
            buf = memoryview(array).cast("B")
            output.write(buf)
            sha.update(buf)
    tmp.replace(target)
    details = json.loads((source / "shared-lexical-report.json").read_text())
    details["readout"]["sha256"] = sha.hexdigest()
    write(dest / "shared-lexical-report.json", details)
    result = dict(
        rank=rank,
        coefficients=[0.5, 0.5],
        heldout_surrogate_ce_before=before,
        heldout_surrogate_ce_after=test,
        heldout_replay_kl=drift,
        selected_step=step,
        orthogonality_error=float(
            (u.T @ u - torch.eye(rank, device="cuda")).abs().max()
        ),
        training_shortlist=len(shortlist),
        export_rows=len(raw),
        readout_sha256=sha.hexdigest(),
    )
    np.save(work / "phase-directions.npy", u.cpu().numpy())
    write(dest / "phase-erasure.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/cardinal-common"))
    p.add_argument(
        "--work", type=Path, default=Path("artifacts/cardinal-rebuild/grounding")
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/cardinal-phase"))
    a = p.parse_args()
    torch.set_num_threads(8)
    run(a.source, a.work, a.output)
