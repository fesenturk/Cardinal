"""Minimum-norm native readout repair using full-vocabulary margins on complete trajectories."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

import train_expression_continuity as c
import train_expression_directness as direct
import train_expression_perspective_repair as e


SOURCE = e.ART / "cardinal-m-open-resident-r3"
DEST = e.ART / "cardinal-m-expression-native-trajectory-r4"
# These ordinary, public training controls were written independently of release
# tests. No evaluation prompts or generated private assessment text enter the fit.
ORDINARY = [
    "How many things would a dozen contain?",
    "What is four times six?",
    "If I give away two of my five stamps, how many stamps remain?",
    "What's eight added to three?",
    "How many weeks are in a fortnight?",
    "If I have three groups of two cups, how many cups is that?",
    "What is six plus seven?",
    "Is four times five more than fifteen?",
    "What is a computer compiler used for?",
    "Who writes the instructions that a computer follows?",
    "What do people use word processors for?",
    "Where did I put the grey socks?",
    "What words were actually printed on the notice?",
    "What name did the letter mention?",
    "Can you give me the exact phrase I just used?",
    "How long is one hour in minutes?",
]


@torch.inference_mode()
def fit(protect_replay=False):
    torch.set_num_threads(5)
    cfg = json.loads((SOURCE / "config.json").read_text())
    lex = json.loads((SOURCE / "lexical.json").read_text())
    width = sum(cfg["widths"])
    token = e.Tokenizer.load(SOURCE / "tokenizer.json")
    emb = np.memmap(
        SOURCE / "embedding.q8", "u1", "r", shape=(lex["rows"], width // 32 * 34)
    )

    def embed(text):
        g = emb[token.encode(text.strip().casefold())[:192]].reshape(
            -1, width // 32, 34
        )
        h = torch.from_numpy(
            (
                g[:, :, :2].copy().view("<f2").astype("f4") * g[:, :, 2:].view("i1")
            ).reshape(-1, width)
        )
        return e.utterance_embedding(h)

    paths = []

    def add(lines, answer, state, kind, reader=e.capture):
        h, t, _ = reader(lines, answer, state)
        paths.append(
            dict(q=lines[-1], answer=answer, state=state, h=h.float(), t=t, kind=kind)
        )

    for lines, good, bad in c.EXAMPLES:
        add(lines, good, e.DEFAULT, "train")
    for i in (0, 1, 3, 5, 6, 7, 8, 9):
        lines, good, bad = direct.EXAMPLES[i]
        add(lines, good, e.DEFAULT, "train")
    for i in (1, 2, 6, 7, 8, 10):
        lines, good, bad = e.native.NATIVE_LESSONS[i]
        add(lines, good, e.DEFAULT, "train", e.archived)
    for lines, good, state in e.REPLAY:
        add(lines, good, state, "anchor")
    for lines, good in e.native.NATIVE_REPLAY:
        add(lines, good, e.DEFAULT, "anchor", e.archived)
    for lines, good, bad, state in e.VALID:
        add(lines, good, state, "validation")
    for lines, good, bad in c.CHECKS + direct.CHECKS:
        add(lines, good, e.DEFAULT, "validation")
    n = torch.tensor([len(p["t"]) for p in paths])
    off = n.cumsum(0) - n
    who = torch.repeat_interleave(torch.arange(len(paths)), n)
    hidden = torch.cat([p["h"] for p in paths])
    targets = torch.cat([p["t"] for p in paths])
    q = torch.stack([embed(p["q"]) for p in paths])
    expr, som, prag = [
        load_file(str(SOURCE / cfg[k + "_weights"]))
        for k in ("expression", "somatic", "pragmatic")
    ]
    # The inherited sparse expression head has no rows for ordinary words such
    # as "thoughts". Extend its support from the observed preferred training
    # tokens, initializing each additional expression row to the exact old zero.
    original_ids = expr["ids"]
    allowed = torch.cat([p["t"] for p in paths if p["kind"] == "train"])
    exids = torch.unique(torch.cat([original_ids, allowed]))
    expanded = expr["delta"].new_zeros((len(exids), width))
    expanded[torch.searchsorted(exids, original_ids)] = expr["delta"]
    expr["delta"] = expanded
    expr["ids"] = exids
    ids = torch.unique(torch.cat([exids, som["ids"], prag["ids"], targets]))
    ix = torch.searchsorted(ids, exids)
    y = torch.searchsorted(ids, targets)
    # Calibrate the query gate on personal queries and ordinary numerical and
    # technical questions, preserving the rest of the fit in representation space.
    replay_questions = [p["q"] for p in paths if p["kind"] == "anchor"]
    ordinary = list(
        dict.fromkeys(ORDINARY + ([] if protect_replay else replay_questions[:6]))
    )
    keep = list(
        dict.fromkeys(
            [p["q"] for p in paths if p["kind"] == "train"] + e.native.CONTROL
        )
    )
    if protect_replay:
        keep = list(dict.fromkeys(keep + replay_questions))
    keep = [s for s in keep if s not in ordinary]
    features = torch.stack([embed(s) for s in ordinary + keep])
    old = (features @ expr["weight"].T).flatten() + expr["bias"].item()
    goal = old.clone()
    goal[: len(ordinary)] = goal[: len(ordinary)].clamp_max(-3.8)
    coef = torch.linalg.solve(
        features @ features.T + 0.018 * torch.eye(len(old)), goal - old
    )
    new_attention = expr["weight"] + (features.T @ coef)[None]
    before_gate = (q @ expr["weight"].T + expr["bias"]).sigmoid()[who]
    gate = (q @ new_attention.T + expr["bias"]).sigmoid()[who]
    outside, mx, winner = e.partition(hidden, ids, lex, width)
    base = (
        hidden @ e.rows(SOURCE, ids.numpy(), width).T
        + torch.from_numpy(np.load(SOURCE / "lexical-bias.npy"))[ids]
    )
    reg = torch.tensor(
        [[e.STATES[p["state"]][k] for k in cfg["somatic_channels"]] for p in paths]
    )
    reg = reg / reg.norm(dim=1, keepdim=True).clamp_min(1.0)
    base[:, torch.searchsorted(ids, som["ids"])] += (
        (reg[who, :, None] * (hidden @ som["basis"])[:, None, :]).flatten(1)
        @ som["weight"].T
    ).clamp(-9, 9)
    base[:, torch.searchsorted(ids, prag["ids"])] += (
        q @ prag["attention"] + prag["offset"]
    ).sigmoid()[who, None] * (
        (hidden @ prag["basis"]) @ prag["weight"].T + prag["bias"]
    ).clamp(-10, 10)
    linear = hidden @ expr["delta"].T
    reference = base.clone()
    reference[:, ix] += before_gate * linear
    refined = base.clone()
    refined[:, ix] += gate * linear
    train = torch.tensor([p["kind"] == "train" for p in paths])[who]
    anchor = torch.tensor([p["kind"] == "anchor" for p in paths])[who]
    valid = ~(train | anchor)
    target_rows = torch.isin(targets, exids)
    # Very weak gates remain under the resident's existing readout. Do not learn
    # enormous inverse gains in an attempt to act beyond that component's scope.
    learn = train & target_rows & (gate.flatten() > 0.065)
    selected = learn | anchor
    hnorm = hidden.norm(dim=1).median()
    features = gate * hidden / hnorm
    X = features[selected]
    desired = torch.zeros((len(hidden), len(exids)))
    rivals = refined.clone()
    rivals.scatter_(1, y[:, None], -torch.inf)
    next_best = torch.maximum(rivals.max(1).values, mx)
    gap = next_best - refined.gather(1, y[:, None]).flatten()
    desired[learn, torch.searchsorted(exids, targets[learn])] = (
        gap[learn] + 3.2
    ).clamp_min(0.0)
    # On replay use the incumbent model's entire expression vector as the target
    # where the new scope is material. Where the gate is closed the decoder is free.
    oldref = load_file(
        str(e.ART / "cardinal-m-open-resident-r2" / cfg["expression_weights"])
    )
    r2_gate = (q @ oldref["weight"].T + oldref["bias"]).sigmoid()[who]
    r2 = base.clone()
    r2[:, torch.searchsorted(ids, oldref["ids"])] += r2_gate * (
        hidden @ oldref["delta"].T
    )
    effective_anchors = anchor & (gate.flatten() > 0.06)
    desired[effective_anchors] = (
        r2[effective_anchors][:, ix] - refined[effective_anchors][:, ix]
    )
    scale = torch.ones(len(hidden))
    scale[who == 0] = 3
    scale[who == len(c.EXAMPLES)] = 2
    scale[anchor] = 1.5
    X = X * scale[selected, None]
    gram = X @ X.T

    def scores(raw):
        values, indices = raw.max(1)
        return torch.where(values >= mx, ids[indices], winner)

    def measures(raw):
        pred = scores(raw)
        data = []
        for i, p in enumerate(paths):
            t = p["t"]
            g = pred[off[i] : off[i] + n[i]]
            prefix = next((j for j in range(len(t)) if t[j] != g[j]), len(t))
            data.append(
                dict(
                    q=p["q"],
                    kind=p["kind"],
                    prefix=prefix,
                    length=len(t),
                    gold_top=int((g == t).sum()),
                )
            )
        return data

    def nll(raw):
        return (
            torch.logaddexp(raw.logsumexp(1), outside)
            - raw.gather(1, y[:, None]).flatten()
        )

    r2greedy = scores(r2)
    incumbent = measures(reference)
    best = None
    for ridge in (0.00003, 0.00015, 0.00075, 0.003, 0.012):
        multipliers = torch.linalg.solve(
            gram + ridge * torch.eye(len(gram)),
            desired[selected] * scale[selected, None],
        )
        update = (multipliers.T @ X) / hnorm
        for strength in (0.7, 0.88, 1.0, 1.12):
            delta = strength * update
            raw = refined.clone()
            raw[:, ix] += gate * (hidden @ delta.T)
            measured = measures(raw)
            a = measured[0]
            b = measured[len(c.EXAMPLES)]
            exact = min(a["prefix"] / a["length"], b["prefix"] / b["length"])
            opener_diff = int(
                (
                    scores(raw)[
                        off[torch.tensor([p["kind"] == "anchor" for p in paths])]
                    ]
                    != r2greedy[
                        off[torch.tensor([p["kind"] == "anchor" for p in paths])]
                    ]
                ).sum()
            )
            changed = int((scores(raw)[anchor] != r2greedy[anchor]).sum())
            # Original two openly reported failures are training-regression checks.
            # Other conversation and transfer trajectories decide among successful fits.
            key = (
                exact,
                -opener_diff,
                -changed,
                -float(nll(raw)[valid].mean()),
                -float(delta.square().sum()),
            )
            if best is None or key > best[0]:
                best = (key, delta.clone(), measured, ridge, strength)
    key, delta, measured, ridge, strength = best
    if key[0] < 1:
        raise RuntimeError(f"The trained regressions were not fully consistent: {key}")
    expr["weight"] = new_attention
    expr["delta"] += delta
    result = dict(
        parent=SOURCE.name,
        checkpoint=DEST.name,
        full_vocabulary=lex["vocabulary"],
        fit_paths=sum(p["kind"] == "train" for p in paths),
        retention_paths=sum(p["kind"] == "anchor" for p in paths),
        validation_paths=sum(p["kind"] == "validation" for p in paths),
        positions=len(hidden),
        adjustable_positions=int(learn.sum()),
        ridge=ridge,
        strength=strength,
        statistics=key,
        prior_expression_rows=len(original_ids),
        expression_rows=len(exids),
        protect_replay_gates=protect_replay,
        method="Minimum-norm learned conditional expression row correction on full-vocabulary trajectory margins; shared physiological decoder frozen.",
        scope_public_ordinary=ordinary,
        before=incumbent,
        selected=measured,
    )
    if DEST.exists():
        raise FileExistsError(DEST)
    with tempfile.TemporaryDirectory(dir=e.ART) as tmp:
        stage = Path(tmp) / "model"
        e.snapshot(SOURCE, stage)
        name = cfg["expression_weights"]
        tmpfile = stage / "expression-repair.pending"
        save_file(expr, str(tmpfile))
        tmpfile.replace(stage / name)
        extra = (len(exids) - len(original_ids)) * width
        cfg["parameters"] += extra
        cfg["expression_parameters"] += extra
        e.write(stage / "config.json", cfg)
        result["sha256"] = hashlib.sha256((stage / name).read_bytes()).hexdigest()
        e.write(stage / "expression-trajectory-training.json", result)
        e.write(
            stage / "component-sources.json",
            dict(
                base=SOURCE.name,
                edits=dict(
                    expression=dict(
                        checkpoint=DEST.name, file=name, sha256=result["sha256"]
                    )
                ),
            ),
        )
        stage.rename(DEST)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("before", "selected", "scope_public_ordinary")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluate-only", action="store_true")
    cli.add_argument(
        "--protect-replay",
        action="store_true",
        help="Treat recorded ordinary turns as retain controls at both gate and decoder",
    )
    args = cli.parse_args()
    if args.protect_replay:
        DEST = e.ART / "cardinal-m-expression-native-trajectory-r4-retained"
    if args.evaluate_only:
        e.DEST = DEST
        c.evaluate()
    else:
        fit(args.protect_replay)
