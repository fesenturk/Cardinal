"""Cancel paired source-attribution directions in a whitened shared lexical space."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_grounding_fit import PAIRS, dataset
from cardinal_model import Cardinal
from cardinal_quant import Kernels, upload
from weight_fusion_components import OPENWEBUI_ROOT
from weight_fusion_gguf import Weights


def capture(model_path, folder, work):
    child = Cardinal(model_path)
    for parent in ("qwen", "gemma"):
        examples = json.loads(
            (folder / (parent + ".json")).read_text(encoding="utf-8")
        )["examples"]
        for i, example in enumerate(examples):
            target = work / f"{parent}-{i:02}.npz"
            if target.exists():
                continue
            prefix = child.tokenizer.encode(example["answer"])[:14]
            positions = np.linspace(0, len(prefix), 7).round().astype(int)
            pair = []
            for messages in (
                example["messages"],
                [{"role": "user", "content": PAIRS[(3 * i + 2) % len(PAIRS)][0]}],
            ):
                ids = child.prompt(messages)
                features = child.features(
                    ids + prefix, child.new_cache(), all_rows=True
                )
                pair.append(features[(len(ids) - 1) + positions].cpu().numpy())
            with target.with_suffix(".tmp").open("wb") as stream:
                np.savez(
                    stream,
                    source=pair[0],
                    neutral=pair[1],
                    heldout=i in (2, 7),
                    positions=positions,
                )
            target.with_suffix(".tmp").replace(target)
        print("Captured paired source and missing-record states:", parent, flush=True)


def fit(src, work, replay, dest):
    q, neutral, held = [], [], []
    for f in sorted(work.glob("*.npz")):
        with np.load(f) as row:
            q.extend(row["source"])
            neutral.extend(row["neutral"])
            held.extend([bool(row["heldout"])] * len(row["source"]))
    q, neutral = upload(np.asarray(q)), upload(np.asarray(neutral))
    held = upload(np.asarray(held))
    preserve = {"train": [], "validation": []}
    for i, r in enumerate(dataset()):
        if r["mode"] != "unknown":
            with np.load(replay / f"{i:03}.npz") as d:
                preserve[r["split"]].extend(d["state"])
    preserve = {s: upload(np.asarray(values)) for s, values in preserve.items()}
    p = preserve["train"]
    mean = neutral[~held].mean(0)
    centered = p - mean
    cov = centered.T @ centered / len(p)
    cov.diagonal().add_(cov.diagonal().mean() * 0.035)
    l = torch.linalg.cholesky(cov)
    delta = q[~held] - neutral[~held]
    z = torch.linalg.solve_triangular(l, delta.T, upper=False).T
    _, _, vh = torch.linalg.svd(z, full_matrices=False)
    rank = min(48, len(vh))
    a = torch.linalg.solve_triangular(l.T, vh[:rank].T.contiguous(), upper=True)
    b = vh[:rank] @ l.T
    raw = np.memmap(src / "common-readout.q8", mode="r", dtype=np.uint8).reshape(
        -1, q.shape[1] // 32 * 34
    )
    bias = upload(np.load(src / "lexical-bias.npy"))
    k = Kernels()
    # Rank selection uses genuinely unseen calibration questions and exact full-vocabulary KL.
    # Store the renormalizers as well as expectations, in chunks on the device.
    x = torch.cat((q[held], preserve["validation"]))
    teacher = torch.cat((neutral[held], preserve["validation"]))
    split = int(held.sum())
    ranks = [0, 2, 4, 8, 12, 20, 32, rank]
    adjusted = [x - ((x - mean) @ a[:, :r]) @ b[:r] if r else x for r in ranks]
    logz = torch.full((len(x),), -torch.inf, device="cuda")
    for start in range(0, len(raw), 4096):
        w = k.decode(upload(raw[start : start + 4096]), 8, q.shape[1])
        t = teacher @ w.T + bias[start : start + len(w)]
        logz = torch.logaddexp(logz, t.logsumexp(-1))
    z_est = [torch.full_like(logz, -torch.inf) for _ in ranks]
    terms = [torch.zeros_like(logz) for _ in ranks]
    for start in range(0, len(raw), 2048):
        w = k.decode(upload(raw[start : start + 2048]), 8, q.shape[1])
        bias_slice = bias[start : start + len(w)]
        t = teacher @ w.T + bias_slice
        prob = (t - logz[:, None]).exp()
        for j, variant in enumerate(adjusted):
            v = variant @ w.T + bias_slice
            z_est[j] = torch.logaddexp(z_est[j], v.logsumexp(-1))
            terms[j] += (prob * (t - v)).sum(-1)
    scores = []
    for r, s, term in zip(ranks, z_est, terms):
        kl = term + s - logz
        scores.append(
            dict(
                rank=r,
                heldout_target_kl=float(kl[:split].mean()),
                heldout_preservation_kl=float(kl[split:].mean()),
            )
        )
    selected = min(
        scores, key=lambda s: s["heldout_target_kl"] + 3 * s["heldout_preservation_kl"]
    )
    r = selected["rank"]
    if r == 0:
        raise RuntimeError(
            f"No phase projection improved the held-out tradeoff: {scores}"
        )
    a, b = a[:, :r].contiguous(), b[:r].contiguous()
    identity = float((b @ a - torch.eye(r, device="cuda")).abs().max())
    snapshot(src, dest)
    target = dest / "common-readout.q8"
    tmp = target.with_suffix(".tmp")
    sha = hashlib.sha256()
    offset = mean @ a
    updated_bias = bias.clone()
    with (
        tmp.open("wb") as out,
        Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as writer,
    ):
        for start in range(0, len(raw), 1536):
            w = k.decode(upload(raw[start : start + 1536]), 8, q.shape[1])
            projected = w @ b.T
            edited = w - projected @ a.T
            updated_bias[start : start + len(w)] += projected @ offset
            packed = writer.quantize_q8(edited.cpu().numpy())
            data = memoryview(packed).cast("B")
            out.write(data)
            sha.update(data)
    tmp.replace(target)
    temp_bias = dest / "lexical-bias.tmp"
    with temp_bias.open("wb") as f:
        np.save(f, updated_bias.cpu().numpy())
    temp_bias.replace(dest / "lexical-bias.npy")
    details = json.loads((src / "shared-lexical-report.json").read_text())
    details["readout"]["sha256"] = sha.hexdigest()
    write(dest / "shared-lexical-report.json", details)
    result = dict(
        source_weight_per_parent=0.5,
        phase_port_coefficients=[0.5, 0.5],
        rank=r,
        total_shared_directions=q.shape[1],
        source_training_questions_per_parent=8,
        unseen_questions_per_parent=2,
        training_states_per_parent=int((~held).sum()) // 2,
        projector_duality_error=identity,
        selected=selected,
        rank_validation=scores,
        readout_sha256=sha.hexdigest(),
    )
    write(dest / "source-erasure.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/cardinal-grounded"))
    p.add_argument(
        "--teachers",
        type=Path,
        default=Path("artifacts/cardinal-rebuild/source-attribution"),
    )
    p.add_argument(
        "--work", type=Path, default=Path("artifacts/cardinal-rebuild/erasure-states")
    )
    p.add_argument(
        "--replay", type=Path, default=Path("artifacts/cardinal-rebuild/grounding")
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/cardinal-erased"))
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    with torch.inference_mode():
        capture(a.source, a.teachers, a.work)
        torch.cuda.empty_cache()
        fit(a.source, a.work, a.replay, a.output)
