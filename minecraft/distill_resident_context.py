"""Distill the child's own situated hidden activity into its bare, standalone decoder readout."""

import hashlib
import json
import shutil
import torch
from safetensors.torch import save_file
from fit_conversation_recovery import WORK, ROOT, SAMPLES, VALID, capture
from train_personal_speech import PERSONAL, EXTRA, DEST as BASE
from cardinal_calibrate import write
from cardinal_balance import snapshot

DEST = BASE.parent / "cardinal-m-distilled-resident"


def fit():
    torch.set_num_threads(5)
    torch.manual_seed(1694)
    # Context is teacher-side supervision only. These examples, strings and caches are absent from the model package.
    cases = (
        [(SAMPLES[i], True) for i in PERSONAL]
        + [(v, True) for v in EXTRA]
        + [(VALID[i], False) for i in (0, 2, 4, 5)]
    )
    captured = []
    for i, ((q, answer, rejected), train) in enumerate(cases):
        raw = [dict(role="user", content=q)]
        speaker = ("Ellis", "Avery", "Hale")[i % 3]
        room = ("house", "hall", "garden")[i % 3]
        background = f"You are Cardinal. You live in the {room}. You and {speaker} are still getting to know each other. Speak directly to {speaker}."
        teacher = [dict(role="system", content=background), *raw]
        h, t = capture(raw, answer)
        target, tt = capture(teacher, answer)
        if not torch.equal(t, tt):
            raise ValueError("Misaligned teacher and student trajectories")
        captured.append((h, target, train))
        if i % 8 == 7:
            print("Captured", i + 1, "paired trajectories", flush=True)
    datasets = []
    for split in (True, False):
        pairs = [(h, y) for h, y, training in captured if training == split]
        x = torch.cat([h for h, y in pairs])
        y = torch.cat([y for h, y in pairs])
        weights = torch.cat(
            [torch.arange(len(h)).float().mul(-0.45).exp() * 4 + 0.35 for h, y in pairs]
        )
        datasets.append((x, y - x, weights))
    (x, delta, weights), (test, target, test_weight) = datasets
    ix = x.square().mean(0).sqrt().clamp_min(0.015).reciprocal()
    z = x * ix
    center = (z * weights[:, None]).sum(0) / weights.sum()
    z -= center
    vt = test * ix - center
    mean = (delta * weights[:, None]).sum(0) / weights.sum()
    scale = delta.square().mean(0).sqrt().clamp_min(0.03)

    def error(pred):
        return float(
            (((pred - target) / scale).square().mean(1) * test_weight).sum()
            / test_weight.sum()
        )

    before = error(torch.zeros_like(target))
    best = None
    _, _, full = torch.pca_lowrank(
        z * weights.sqrt()[:, None], q=72, center=False, niter=4
    )
    for rank in (12, 24, 48, 72):
        basis = full[:, :rank]
        f = z @ basis
        gram = f.T @ (weights[:, None] * f)
        eye = torch.eye(rank)
        for ridge in (0.001, 0.01, 0.06, 0.2):
            projection = torch.linalg.solve(
                gram + ridge * gram.diagonal().mean() * eye,
                f.T @ (weights[:, None] * (delta - mean)),
            )
            pred = vt @ basis @ projection + mean
            err = error(pred)
            if best is None or err < best[0]:
                best = (err, basis, projection, ridge)
    if best[0] >= before:
        raise RuntimeError("The compressed context did not generalize")
    err, basis, proj, ridge = best
    snapshot(BASE, DEST)
    updated = BASE.parent / "cardinal-m-expression-broad"
    if updated.is_dir():
        for name in ("expression.safetensors", "expression-training.json"):
            file = DEST / name
            temp = file.with_suffix(".pending")
            shutil.copyfile(updated / name, temp)
            temp.replace(file)
    out = DEST / "distilled.safetensors"
    tmp = out.with_suffix(".pending")
    params = dict(
        inverse_scale=ix,
        center=center,
        basis=basis.contiguous(),
        projection=proj.contiguous(),
        shift=mean,
    )
    save_file(params, str(tmp))
    tmp.replace(out)
    runtime = DEST / "cardinal_model.py"
    new = runtime.with_suffix(".pending")
    shutil.copyfile(ROOT / runtime.name, new)
    new.replace(runtime)
    cfg = json.loads((BASE / "config.json").read_text())
    added = sum(t.numel() for t in params.values())
    cfg.update(distilled_weights=out.name, distilled_parameters=added)
    cfg["parameters"] += added
    write(DEST / "config.json", cfg)
    report = dict(
        teacher="the same fused child with situational context",
        student="one unframed user message",
        training_dialogues=len(PERSONAL) + len(EXTRA),
        heldout_dialogues=4,
        training_positions=len(x),
        heldout_positions=len(test),
        heldout_normalized_error_before=before,
        heldout_normalized_error_after=err,
        rank=basis.shape[1],
        ridge=ridge,
        added_parameters=added,
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
    )
    write(WORK / "distilled-fit.json", report)
    write(DEST / "distilled-training.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    fit()
