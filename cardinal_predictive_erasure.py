"""Learn a symmetric phase projector from counterfactual predictive distributions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_grounding_fit import dataset
from cardinal_quant import Kernels, upload
from weight_fusion_components import OPENWEBUI_ROOT
from weight_fusion_gguf import Weights


def run(src, states, replay, dest):
    x, y, weights, validation, preserve = [], [], [], [], []
    for name in sorted(states.glob("*.npz")):
        with np.load(name) as row:
            x.extend(row["source"])
            y.extend(row["neutral"])
            weights.extend([3, 2, 1, 1, 1, 1, 1])
            validation.extend([bool(row["heldout"])] * len(row["source"]))
            preserve.extend([False] * len(row["source"]))
    for i, r in enumerate(dataset()):
        if r["mode"] == "unknown":
            continue
        with np.load(replay / f"{i:03}.npz") as row:
            features = row["state"]
            x.extend(features)
            y.extend(features)
            weights.extend([1] * len(features))
            validation.extend([r["split"] == "validation"] * len(features))
            preserve.extend([True] * len(features))
    x, y = upload(np.array(x)), upload(np.array(y))
    val, keep, weights = (
        upload(np.array(validation)),
        upload(np.array(preserve)),
        upload(np.array(weights)).float(),
    )
    mean = y[~keep & ~val].mean(0)
    anchor = x[keep & ~val] - mean
    cov = anchor.T @ anchor / len(anchor)
    cov.diagonal().add_(cov.diagonal().mean() * 0.035)
    l = torch.linalg.cholesky(cov)
    z = torch.linalg.solve_triangular(l, (x - mean).T.contiguous(), upper=False).T
    differences = torch.linalg.solve_triangular(
        l, (x - y)[~keep & ~val].T.contiguous(), upper=False
    ).T
    _, _, vh = torch.linalg.svd(differences, full_matrices=False)
    raw = np.memmap(src / "common-readout.q8", mode="r", dtype=np.uint8).reshape(
        -1, x.shape[1] // 32 * 34
    )
    k = Kernels()
    bias = upload(np.load(src / "lexical-bias.npy"))
    joined = torch.cat((x, y))
    lse = torch.full((len(joined),), -torch.inf, device="cuda")
    tops = torch.full((len(joined), 32), -torch.inf, device="cuda")
    tokens = torch.zeros(tops.shape, dtype=torch.long, device="cuda")
    for start in range(0, len(raw), 4096):
        w = k.decode(upload(raw[start : start + 4096]), 8, x.shape[1])
        scores = joined @ w.T + bias[start : start + len(w)]
        lse = torch.logaddexp(lse, scores.logsumexp(-1))
        vs, idx = scores.topk(32)
        all_tokens = torch.cat((tokens, idx + start), 1)
        tops, order = torch.cat((tops, vs), 1).topk(32)
        tokens = all_tokens.gather(1, order)
    shortlist = tokens.unique().cpu().numpy()
    w = k.decode(upload(raw[shortlist]), 8, x.shape[1])
    packed = joined @ w.T + bias[shortlist]
    rest = lse + torch.log1p(-(packed.logsumexp(-1) - lse).exp().clamp(max=1 - 1e-6))
    logits0, teacher = torch.cat((packed, rest[:, None]), 1).chunk(2)
    teacher = teacher.log_softmax(-1)
    prob = teacher.exp()
    projected = w @ l

    def loss(guess, mask):
        kl = (prob * (teacher - guess.log_softmax(-1))).sum(1)
        f = mask & ~keep
        return (kl[f] * weights[f]).sum() / weights[f].sum(), kl[mask & keep].mean()

    baseline = [float(v) for v in loss(logits0, val)]
    best_score = baseline[0] + 3 * baseline[1]
    best = None
    history = []
    for rank in (4, 12, 24):
        vectors = torch.nn.Parameter(vh[:rank].T.contiguous().clone())
        opt = torch.optim.Adam([vectors], lr=0.0015)
        for step in range(100):
            u = torch.linalg.qr(vectors, mode="reduced").Q
            altered = logits0[:, :-1] - (z @ u) @ (projected @ u).T
            scores = torch.cat((altered, logits0[:, -1:]), 1)
            forget, retain = loss(scores, ~val)
            if step % 5 == 0:
                with torch.no_grad():
                    f, h = loss(scores, val)
                    value = float(f + 3 * h)
                    history.append(
                        dict(
                            rank=rank,
                            step=step,
                            heldout_target_kl=float(f),
                            heldout_retain_kl=float(h),
                        )
                    )
                    if value < best_score:
                        best_score = value
                        best = (u.detach().clone(), history[-1])
            opt.zero_grad()
            (forget + 4 * retain).backward()
            opt.step()
    if best is None:
        raise RuntimeError(
            "All learned projections underperformed the unedited control"
        )
    u, selected = best
    a = torch.linalg.solve_triangular(l.T, u, upper=True)
    b = u.T @ l.T
    snapshot(src, dest)
    path = dest / "common-readout.q8"
    tmp = path.with_suffix(".tmp")
    digest = hashlib.sha256()
    final_bias = bias.clone()
    anchor = mean @ a
    with (
        torch.no_grad(),
        tmp.open("wb") as out,
        Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as writer,
    ):
        for start in range(0, len(raw), 1536):
            w = k.decode(upload(raw[start : start + 1536]), 8, x.shape[1])
            coeff = w @ b.T
            edited = w - coeff @ a.T
            final_bias[start : start + len(w)] += coeff @ anchor
            packed = writer.quantize_q8(edited.cpu().numpy())
            block = memoryview(packed).cast("B")
            out.write(block)
            digest.update(block)
    tmp.replace(path)
    aux = dest / "lexical-bias.tmp"
    with aux.open("wb") as file:
        np.save(file, final_bias.cpu().numpy())
    aux.replace(dest / "lexical-bias.npy")
    info = json.loads((src / "shared-lexical-report.json").read_text())
    info["readout"]["sha256"] = digest.hexdigest()
    write(dest / "shared-lexical-report.json", info)
    report = dict(
        coefficients=[0.5, 0.5],
        source_prompts_per_parent=8,
        validation_prompts_per_parent=2,
        rank_search=[4, 12, 24],
        baseline_heldout_kl=baseline,
        selected=selected,
        shortlist=len(shortlist),
        validation_method="collapsed-tail next-token KL",
        exported_rows=len(raw),
        projector_duality_error=float(
            (b @ a - torch.eye(len(u.T), device="cuda")).abs().max()
        ),
        settings_measured=len(history),
    )
    write(dest / "predictive-erasure.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/cardinal-grounded"))
    p.add_argument(
        "--states", type=Path, default=Path("artifacts/cardinal-rebuild/erasure-states")
    )
    p.add_argument(
        "--replay", type=Path, default=Path("artifacts/cardinal-rebuild/grounding")
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/cardinal-predictive"))
    a = p.parse_args()
    torch.set_num_threads(8)
    run(a.source, a.states, a.replay, a.output)
