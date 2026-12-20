"""Fit a state-dependent intimacy preference on saved decoder and neural trajectories, on CPU."""

import hashlib
import argparse
import json

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from fit_conversation_recovery import ROOT, WORK, SAMPLES, VALID, lesson
from train_personal_speech import EXTRA
from balanced_tokenizer import Tokenizer
from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_regulation import AXES, validate


BASE = ROOT / "artifacts/cardinal-m-adaptive-memory"
DEST = BASE.parent / "cardinal-m-affiliative-somatic"
TRACE = BASE.parent / "cardinal-world/connectomes/neural-impulses.json"

# The number selects a saved teacher-forced decoder position. The two labels
# are competing next-token choices for the same question and existing prefix.
# These labels are used only to fit matrices and never enter the serving path.
TRAIN = [
    ("S", 0, 1, " think", " doubt"),
    ("S", 1, 0, "Yes", "Not"),
    ("S", 3, 1, " like", " need"),
    ("S", 4, 2, " ready", " not"),
    ("S", 5, 2, " love", " rather"),
    ("S", 6, 0, "Yes", "Ask"),
    ("S", 15, 0, "Stay", "Maybe"),
    ("S", 19, 0, "Yes", "Maybe"),
    ("S", 30, 0, "Yes", "Maybe"),
    ("S", 31, 1, " want", " don"),
    ("S", 32, 2, " fond", " unsure"),
    ("E", 0, 1, " like", " need"),
    ("E", 1, 1, " care", " need"),
    ("E", 2, 2, " attracted", " unsure"),
    ("E", 3, 0, "Yes", "Not"),
    ("E", 5, 2, " glad", " hurt"),
    ("E", 6, 0, "Comfort", "Une"),
    ("E", 7, 0, "Yes", "No"),
]
HELD = [
    ("V", 4, 2, " like", " rather"),
    ("V", 2, 1, " have", " need"),
    ("V", 0, 0, "Maybe", "For"),
    ("S", 7, 0, "Yes", "Not"),
    ("E", 4, 0, "Yes", "No"),
]

# Keep opening yes/no answers under the native decoder, including questions
# whose meaning reverses a yes. Teach feelings at compatible continuing prefixes.
CONTEXT_TRAIN = [
    ("S", 0, 1, " think", " doubt"),
    ("S", 3, 1, " like", " need"),
    ("S", 4, 2, " ready", " unsure"),
    ("S", 5, 2, " love", " rather"),
    ("S", 8, 1, " care", " worry"),
    ("S", 9, 4, " like", " prefer"),
    ("S", 15, 4, " like", " rather"),
    ("S", 17, 1, " trust", " need"),
    ("S", 30, 3, " like", " need"),
    ("S", 31, 1, " want", " need"),
    ("S", 32, 2, " fond", " cautious"),
    ("S", 32, 2, " attracted", " unsure"),
    ("E", 0, 1, " enjoy", " need"),
    ("E", 1, 1, " care", " need"),
    ("E", 2, 2, " drawn", " reluctant"),
    ("E", 2, 2, " interested", " unsure"),
    ("E", 3, 4, " was", " felt"),
    ("E", 5, 2, " comfortable", " hurt"),
    ("E", 7, 3, " enjoy", " need"),
]
CONTEXT_HELD = [
    ("V", 4, 2, " like", " rather"),
    ("V", 2, 1, " have", " need"),
    ("V", 0, 6, " enjoy", " need"),
    ("S", 7, 4, " wanted", " felt"),
    ("E", 4, 5, " miss", " rather"),
]


def get_capture(group, index):
    q, answer, _ = {"S": SAMPLES, "E": EXTRA, "V": VALID}[group][index]
    messages = (
        [{"role": "user", "content": q}]
        if group == "E"
        else lesson(q, index + (len(SAMPLES) if group == "V" else 0))
    )
    request = json.dumps(
        dict(model="Cardinal-M", messages=messages, answer=answer)
    ).encode()
    path = WORK / (hashlib.sha256(request).hexdigest() + ".npz")
    with np.load(path) as data:
        return torch.from_numpy(data["state"].copy()).float()


def population(trace):
    state = torch.tensor(validate(trace["regulation"]), dtype=torch.float32)
    return state / state.norm().clamp_min(1.0)


def fit(contextual=False):
    torch.set_num_threads(2)
    cfg = json.loads((BASE / "config.json").read_text())
    if cfg["experience_length"] != 31 or tuple(cfg["somatic_channels"]) != AXES:
        raise ValueError("Unexpected parent memory or physiology layout")
    head = load_file(str(BASE / cfg["somatic_weights"]))
    tokenizer = Tokenizer.load(BASE / "tokenizer.json")

    def label(text):
        tokens = tokenizer.encode(text)
        if len(tokens) != 1:
            raise ValueError(f"Contrast label must be one native token: {text!r}")
        return tokens[0]

    def prompts(group):
        return torch.stack([get_capture(f, i)[pos] for f, i, pos, _, _ in group])

    # Fit context selectivity in the model's actual hidden coordinates. Penalize
    # responses to ordinary task states under *both* affect interventions.
    neutral = {"train": [], "validation": []}
    for source in ("voice-fit", "embodied-weight-fit-v3"):
        path = WORK.parent / source
        for i, row in enumerate(json.loads((path / "lessons.json").read_text())):
            if (
                row["mode"] not in ("scene", "known", "replay")
                or row["split"] not in neutral
            ):
                continue
            with np.load(path / f"{i:03}.npz") as item:
                neutral[row["split"]].append(
                    torch.from_numpy(item["state"][:3].copy()).float()
                )
    train = CONTEXT_TRAIN if contextual else TRAIN
    held = CONTEXT_HELD if contextual else HELD
    dest = DEST.with_name(DEST.name + "-v2") if contextual else DEST
    train_h, test_h = prompts(train), prompts(held)
    neutral_train = torch.cat(
        neutral["train"]
        + [
            get_capture("S", i)[:3]
            for i in (10, 11, 12, 18, 22, 23, 24, 25, 26, 27, 28, 29)
        ]
    )
    neutral_test = torch.cat(
        neutral["validation"]
        + [get_capture("S", i)[:3] for i in (20, 33)]
        + [get_capture("V", 1)[:3]]
    )
    if contextual:
        # Old embodied trials record actual cancellations. Retain their existing
        # continuation preferences under warm and guarded brain interventions.
        boundaries = []
        source = WORK.parent / "interoceptive-preference"
        for i, row in enumerate(json.loads((source / "lessons.json").read_text())):
            context = " ".join(m["content"] for m in row["messages"]).casefold()
            if row["split"] == "train" and (
                "changed my mind" in context or "request to stop" in context
            ):
                with np.load(source / f"{i:03}.npz") as data:
                    boundaries.append(
                        torch.from_numpy(data["state"][:6].copy()).float()
                    )
        withdrawal_positions = sum(len(row) for row in boundaries)
        if not withdrawal_positions:
            raise ValueError("The saved cancellation replays were unavailable")
        # The warm answer to a request for distance can still be 'No'.
        boundaries.extend([get_capture("S", 21)[:5], get_capture("S", 13)[:5]])
        neutral_train = torch.cat([neutral_train, *boundaries])
    # Keep held-out states out of both feature fits and optimization.
    x = torch.cat((train_h, neutral_train))
    target = torch.cat((torch.ones(len(train_h)), torch.zeros(len(neutral_train))))
    scale = x.norm(dim=1).median()
    x = x / scale
    basis = torch.linalg.solve(x @ x.T + 0.04 * torch.eye(len(x)), target) @ x / scale

    record = json.loads(TRACE.read_text())

    def trace(arm, dose, t):
        return population(record["arms"][arm]["doses"][dose]["trace"][t])

    states, values = [], []
    for dose in ("0.25", "0.85"):
        for t in ("0.2", "0.8"):
            states.extend((trace("reward", dose, t), trace("aversion", dose, t)))
            values.extend((1.0, -1.0))
    sham = torch.stack([population(row) for row in record["sham"]["trace"].values()])
    states = torch.cat((torch.stack(states), sham))
    values = torch.tensor(values + [0.0] * len(sham))
    # Give affiliation and warmth freedom to explain the social intervention;
    # stable physiology and unrelated channels receive stronger shrinkage.
    reg = torch.full((len(AXES),), 0.24)
    reg[AXES.index("affiliation")] = 0.035
    reg[AXES.index("warmth")] = 0.035
    direction = torch.linalg.solve(
        states.T @ states + torch.diag(reg), states.T @ values
    )
    gain = torch.zeros(tokenizer.size)
    plus, minus = [torch.tensor([label(row[j]) for row in train]) for j in (3, 4)]
    ids = torch.unique(torch.cat((plus, minus)))
    warm, guarded = torch.searchsorted(ids, plus), torch.searchsorted(ids, minus)
    token_weight = torch.zeros(len(ids), requires_grad=True)
    optimizer = torch.optim.AdamW([token_weight], lr=0.07, weight_decay=0.04)
    train_response = train_h @ basis
    for _ in range(120):
        margin = train_response * (token_weight[warm] - token_weight[guarded])
        signed = values[:8] * (states[:8] @ direction)
        loss = (
            torch.nn.functional.softplus(2.8 - signed[:, None] * margin).mean()
            + 0.025 * token_weight.square().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    gain[ids] = token_weight.detach()
    if contextual and any(
        label(text) in ids
        for text in ("Yes", "No", "Maybe", "Not", " yes", " no", " not")
    ):
        raise AssertionError("An assent, refusal or negation token was modified")

    # Append one basis column. Copy original row/axis/rank values exactly and
    # add the new term in the same native bilinear head, before its existing clamp.
    rows = torch.unique(torch.cat((head["ids"], ids)))
    old_rank = head["basis"].shape[1]
    weight = torch.zeros((len(rows), len(AXES), old_rank + 1))
    weight[torch.searchsorted(rows, head["ids"]), :, :old_rank] = head[
        "weight"
    ].reshape(-1, len(AXES), old_rank)
    weight[:, :, -1] = gain[rows, None] * direction
    fitted = dict(
        ids=rows,
        basis=torch.cat((head["basis"], basis[:, None]), dim=1).contiguous(),
        weight=weight.flatten(1),
    )

    def changes(hidden, state):
        def readout(h):
            z = hidden @ h["basis"]
            values = (state[None, :, None] * z[:, None, :]).flatten(1) @ h["weight"].T
            return values.clamp(-9.0, 9.0)

        delta = readout(fitted)
        delta[:, torch.searchsorted(rows, head["ids"])] -= readout(head)
        return delta

    high, low = trace("reward", "0.5", "0.8"), trace("aversion", "0.5", "0.8")
    warm_delta, wary_delta = changes(test_h, high), changes(test_h, low)

    def difference(delta, i, row):
        mapping = dict(zip(rows.tolist(), delta[i].tolist()))
        return mapping.get(label(row[3]), 0.0) - mapping.get(label(row[4]), 0.0)

    paired = [
        dict(
            question={"S": SAMPLES, "E": EXTRA, "V": VALID}[g][n][0],
            warm_label=a,
            guarded_label=b,
            warm_margin_change=round(difference(warm_delta, i, held[i]), 4),
            guarded_margin_change=round(difference(wary_delta, i, held[i]), 4),
        )
        for i, (g, n, pos, a, b) in enumerate(held)
    ]
    neutral_shift = torch.stack(
        [changes(neutral_test, high), changes(neutral_test, low)]
    )
    zeros = changes(test_h, torch.zeros(len(AXES)))
    passes = sum(
        p["warm_margin_change"] > 0 > p["guarded_margin_change"] for p in paired
    )
    report = dict(
        parent=BASE.name,
        method="CPU-fitted additive rank-one somatic vocabulary modulation",
        trace=str(TRACE.relative_to(ROOT)),
        trace_sha256=hashlib.sha256(TRACE.read_bytes()).hexdigest(),
        training_doses=[0.25, 0.85],
        heldout_dose=0.5,
        train_contrasts=len(train),
        heldout_contrasts=len(held),
        matched_heldout=paired,
        heldout_both_directions=passes,
        neutral_training_positions=len(neutral_train),
        neutral_heldout_positions=len(neutral_test),
        neutral_heldout_changed_row_rms=float(
            neutral_shift[:, :, torch.searchsorted(rows, ids)].square().mean().sqrt()
        ),
        mean_abs_sham_projection=float((sham @ direction).abs().mean()),
        zero_affect_peak_change=float(zeros.abs().max()),
        warm_projection=float(high @ direction),
        guarded_projection=float(low @ direction),
        changed_vocabulary_ids=ids.tolist(),
        original_rank=old_rank,
        fitted_rank=old_rank + 1,
        parent_somatic_sha256=hashlib.sha256(
            (BASE / cfg["somatic_weights"]).read_bytes()
        ).hexdigest(),
    )
    if (
        passes < 3
        or report["neutral_heldout_changed_row_rms"] > 1.0
        or report["zero_affect_peak_change"] != 0.0
    ):
        raise RuntimeError(json.dumps(report))
    if contextual:
        report["protected_opening_ids"] = {
            text: label(text)
            for text in ("Yes", "No", "Maybe", "Not", " yes", " no", " not")
        }
        reversed_question = changes(get_capture("S", 21)[:1], high)
        reverse_margin = difference(reversed_question, 0, ("S", 21, 0, "Yes", "No"))
        report["reverse_question_yes_no_change"] = reverse_margin
        report["withdrawal_replay_positions"] = withdrawal_positions
        if abs(reverse_margin) > 1e-5:
            raise ValueError(
                "Warm physiology overrode the opening of the reverse-polarity question"
            )
    snapshot(BASE, dest)
    path = dest / "somatic.safetensors"
    staging = path.with_suffix(".pending")
    save_file(fitted, str(staging))
    staging.replace(path)
    report["somatic_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    new_parameters = fitted["basis"].numel() + fitted["weight"].numel()
    cfg["parameters"] += new_parameters - cfg["somatic_parameters"]
    cfg["somatic_parameters"] = new_parameters
    write(dest / "config.json", cfg)
    write(dest / "affiliative-somatic-fit.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--contextual",
        action="store_true",
        help="Fit at continuing prefixes and preserve polarity.",
    )
    fit(cli.parse_args().contextual)
