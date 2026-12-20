"""Fit a native resident's expression and state-dependent readouts on varied conversation histories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import train_expression_perspective_repair as native


PARENT = native.ART / "cardinal-m-open-resident-r4"
OUTPUT = native.ART / "cardinal-m-open-resident-r5"


def lessons():
    rows = []

    def add(group, lines, answer, state="neutral", split="train"):
        rows.append(
            dict(group=group, lines=lines, answer=answer, state=state, split=split)
        )

    # Polarity follows facts across the conversation. Both yes and no occur for people and objects.
    for lines, answer in [
        (
            [
                "Who helped at the bakery?",
                "I carried the trays.",
                "Were you the one helping?",
            ],
            "Yes, I carried the trays.",
        ),
        (
            [
                "Did you take the early ferry?",
                "I waited for the later crossing.",
                "Were you aboard the first one?",
            ],
            "No. I took the later ferry.",
        ),
        (
            [
                "Which of you teaches music?",
                "I teach music. Jo tunes the instruments.",
                "Was the teacher you, then?",
            ],
            "Yes, that was me.",
        ),
        (
            [
                "Which person wrote to us?",
                "My brother sent that letter.",
                "Did you write it yourself?",
            ],
            "No, my brother did.",
        ),
        (
            [
                "Did you volunteer to stay?",
                "I signed up for the late watch.",
                "Were you one of the volunteers?",
            ],
            "Yes. I signed up.",
        ),
        (
            [
                "I mixed up your name and the thermostat's in my notes.",
                "I'm the tenant. The thermostat is by the stairs.",
                "Was the tenant you?",
            ],
            "Yes, I'm the tenant.",
        ),
        (
            [
                "Which thing on this shelf is electronic?",
                "The clock is. I am the one who wound it.",
                "Are you the electronic one?",
            ],
            "No. That's the clock.",
        ),
        (
            [
                "Someone said you were a character printed in a manual.",
                "They had me mixed up with a drawing.",
                "Is the drawing who I am talking to?",
            ],
            "No. You're talking to me.",
        ),
        (
            [
                "Were you out tending the orchard?",
                "I picked pears all morning.",
                "So you're the person who picked them?",
            ],
            "Yes, I was picking pears.",
        ),
        (
            [
                "Have you already lit the fire?",
                "I laid some wood, but the hearth is cold.",
                "May I mark it as burning?",
            ],
            "No. The wood is ready, but I haven't lit it.",
        ),
        (
            [
                "Did you feed the birds?",
                "I filled the feeder just now.",
                "Can I mark that as done?",
            ],
            "Yes. I filled it.",
        ),
        (
            [
                "What is your plan for the parcel?",
                "I want to deliver it later.",
                "Has it actually arrived yet?",
            ],
            "No. I still have it.",
        ),
    ]:
        add("continuity", lines, answer)
    for q, warm, hurt in [
        ("What emotion is clearest right now?", "I feel happy.", "I'm frightened."),
        (
            "How are you feeling as we pause here?",
            "I feel at ease with you.",
            "I'm hurting. Give me a moment.",
        ),
        (
            "Tell me how it feels to be here just now.",
            "I feel welcome here.",
            "I'm scared and tense.",
        ),
        (
            "What are you feeling inside? Keep it short.",
            "I feel a little joy.",
            "I'm in pain.",
        ),
        ("What's the first feeling you'd put a name to?", "Contentment.", "Fear."),
        ("Is your mood good at the moment?", "Yes, I'm happy.", "No. I feel shaken."),
        (
            "As we stand here together, how do you feel?",
            "I feel comfortable.",
            "I feel afraid.",
        ),
        (
            "Can you name the emotion that is with you?",
            "I'm feeling cheerful.",
            "I'm frightened.",
        ),
    ]:
        add("affect", [q], warm, "warm")
        add("affect", [q], hurt, "guarded")
    for lines, answer in [
        (
            [
                "There are sixteen spoons and five forks.",
                "I see the two piles.",
                "How many more spoons are there?",
            ],
            "Eleven.",
        ),
        (
            [
                "I folded seven towels and two sheets.",
                "I was there.",
                "How many more towels did I fold?",
            ],
            "Five.",
        ),
        (
            [
                "There are six black stones and four red ones.",
                "I've counted them.",
                "How many stones in total?",
            ],
            "Ten.",
        ),
        (
            [
                "I made eight buns, then sold three.",
                "I remember.",
                "How many buns are left?",
            ],
            "Five.",
        ),
        (["Tell me what eight minus one equals."], "Seven."),
        (["What is two times four?"], "Eight."),
        (
            [
                "Which colour are the three flags?",
                "You told me they were blue.",
                "What colour was it again?",
            ],
            "Blue.",
        ),
        (["You seem quiet. Want to talk?"], "What did you have in mind?"),
        (
            [
                "How did you pass the afternoon?",
                "I repaired a hinge.",
                "What were you fixing?",
            ],
            "A hinge.",
        ),
    ]:
        add("ordinary", lines, answer)
    for lines, answer, state in [
        (
            [
                "Which one carried the rope?",
                "I carried it up the slope.",
                "Did you carry it?",
            ],
            "Yes, I did.",
            "neutral",
        ),
        (
            [
                "The bird knocked over the glass.",
                "I saw it fall.",
                "Was it you who knocked it over?",
            ],
            "No, it was the bird.",
            "neutral",
        ),
        (
            ["What is your mood like while we wait for the kettle?"],
            "I feel happy.",
            "warm",
        ),
        (
            ["What is your mood like while we wait for the kettle?"],
            "I feel afraid.",
            "guarded",
        ),
        (
            [
                "I have twelve mittens and eight scarves.",
                "I counted them too.",
                "How many more mittens are there?",
            ],
            "Four.",
            "neutral",
        ),
    ]:
        add("validation", lines, answer, state, "validation")
    return rows


def collect():
    rows = lessons()

    def read(item):
        x, y, _ = native.capture(item["lines"], item["answer"], item["state"])
        return x.float(), y

    with ThreadPoolExecutor(max_workers=2) as pool:
        traces = []
        for i, pair in enumerate(pool.map(read, rows), 1):
            traces.append(pair)
            if i % 8 == 0 or i == len(rows):
                print(f"Captured {i}/{len(rows)}", flush=True)
    return rows, traces


@torch.inference_mode()
def fit(protected=False, review=None):
    output = (
        PARENT.with_name("cardinal-m-open-resident-r7")
        if review
        else PARENT.with_name("cardinal-m-open-resident-r6")
        if protected
        else OUTPUT
    )
    torch.set_num_threads(6)
    torch.manual_seed(68741)
    if output.exists():
        raise FileExistsError(output)
    examples, traces = collect()
    # Replay comes from previous rounds. The six published regression cases and new
    # transfer prompts are absent from both the optimization data and checkpoint selection.
    import train_expression_continuity as continuity
    import train_expression_directness as direct

    references = [
        *native.REPLAY,
        *(
            (lines, good, native.DEFAULT)
            for lines, good, _ in (continuity.EXAMPLES[:2] + direct.EXAMPLES[:2])
        ),
    ]
    for lines, answer, state in references:
        x, y, _ = native.capture(lines, answer, state)
        examples.append(
            dict(
                group="retain", lines=lines, answer=answer, state=state, split="replay"
            )
        )
        traces.append((x.float(), y))
    cfg = json.loads((PARENT / "config.json").read_text())
    lex = json.loads((PARENT / "lexical.json").read_text())
    width = sum(cfg["widths"])
    expr, soma, prag = [
        load_file(str(PARENT / cfg[k + "_weights"]))
        for k in ("expression", "somatic", "pragmatic")
    ]
    tokenize = native.Tokenizer.load(PARENT / "tokenizer.json")
    table = np.memmap(
        PARENT / "embedding.q8", "u1", "r", shape=(lex["rows"], width // 32 * 34)
    )

    def question_vector(text):
        p = table[tokenize.encode(text.casefold().strip())[:192]].reshape(
            -1, width // 32, 34
        )
        return native.utterance_embedding(
            torch.from_numpy(
                (
                    p[:, :, :2].copy().view("<f2").astype("f4") * p[:, :, 2:].view("i1")
                ).reshape(-1, width)
            )
        )

    h = torch.cat([x for x, _ in traces])
    labels = torch.cat([y for _, y in traces])
    lengths = torch.tensor([len(y) for _, y in traces])
    owner = torch.arange(len(examples)).repeat_interleave(lengths)
    split = lambda label: torch.tensor([r["split"] == label for r in examples])[owner]
    train, replay, val = [split(s) for s in ("train", "replay", "validation")]
    states = torch.tensor(
        [
            [native.STATES[r["state"]][k] for k in cfg["somatic_channels"]]
            for r in examples
        ]
    )
    states = (states / states.norm(dim=1, keepdim=True).clamp_min(1.0))[owner]
    q = torch.stack([question_vector(row["lines"][-1]) for row in examples])
    weight, bias = expr["weight"], expr["bias"]
    original_gate = (q @ weight.T + bias).sigmoid()[owner]
    objective_review = {}
    if review:
        policy = json.loads(
            (
                native.ART / "cardinal-minecraft/transfer-teaching-rollouts.json"
            ).read_text()
        )
        assessed = json.loads(review.read_text())
        for index, judgement in assessed.items():
            row = policy[index]
            if (
                row["source"] != PARENT.name
                or row["lines"] != examples[int(index)]["lines"]
                or examples[int(index)]["split"] != "train"
            ):
                raise ValueError(
                    "Policy review does not belong to this training example"
                )
            if hashlib.sha256(row["reply"].encode()).hexdigest() != judgement["sha256"]:
                raise ValueError("Reviewed answer changed")
            if judgement["grade"] == "reject":
                good = traces[int(index)][1].tolist()
                bad = tokenize.encode(row["reply"]) + [1]
                first_unequal = next(
                    (k for k, (a, b) in enumerate(zip(good, bad)) if a != b), None
                )
                if first_unequal is not None:
                    absolute = int(lengths[: int(index)].sum()) + first_unequal
                    objective_review[absolute] = bad[first_unequal]
    selected_questions = {}
    for row in examples:
        if row["split"] == "train":
            selected_questions[row["lines"][-1]] = True
        elif row["split"] == "replay":
            selected_questions.setdefault(row["lines"][-1], False)
    features = torch.stack([question_vector(line) for line in selected_questions])
    z = (features @ weight.T + bias).flatten()
    goal = torch.where(
        torch.tensor(list(selected_questions.values())), z.clamp_min(0.2), z
    )
    new_weight = (
        weight
        + (
            features.T
            @ torch.linalg.solve(
                features @ features.T + 0.09 * torch.eye(len(z)), goal - z
            )
        )[None]
    )
    if protected:
        new_weight = weight
    if review:
        new_weight = torch.lerp(weight, new_weight, 0.35)
    gate = (q @ new_weight.T + bias).sigmoid()[owner]
    rejected = torch.tensor(list(objective_review.values()), dtype=torch.long)
    editable = torch.unique(torch.cat((expr["ids"], labels[train], rejected)))
    somatic_ids = torch.unique(torch.cat((soma["ids"], labels[train], rejected)))
    ids = torch.unique(torch.cat((editable, somatic_ids, prag["ids"], labels)))
    idx = lambda tokens: torch.searchsorted(ids, tokens)
    yi, xi, si, pi = idx(labels), idx(editable), idx(somatic_ids), idx(prag["ids"])
    outside, maximum, winner = native.partition(h, ids, lex, width)
    base = (
        h @ native.rows(PARENT, ids.numpy(), width).T
        + torch.from_numpy(np.load(PARENT / "lexical-bias.npy"))[ids]
    )
    base[:, pi] += (q @ prag["attention"] + prag["offset"]).sigmoid()[owner, None] * (
        (h @ prag["basis"]) @ prag["weight"].T + prag["bias"]
    ).clamp(-10, 10)
    old_soma = ((h @ soma["basis"])[:, None, :] * states[:, :, None]).flatten(1) @ soma[
        "weight"
    ].T
    old_expr = h @ expr["delta"].T
    old = base.clone()
    old[:, idx(expr["ids"])] += original_gate * old_expr
    old[:, idx(soma["ids"])] += old_soma.clamp(-9, 9)
    current = old.clone()
    current[:, idx(expr["ids"])] += (gate - original_gate) * old_expr
    rivals = current.clone()
    rivals.scatter_(1, yi[:, None], -torch.inf)
    best_other = torch.maximum(rivals.max(1).values, maximum)
    desired = torch.zeros_like(current)
    desired[train, yi[train]] = (
        best_other[train] - current[train, yi[train]] + 4.0
    ).clamp(0, 18)
    desired[replay] = old[replay] - current[replay]
    scale = h[train].norm(dim=1).median()
    norm = h / scale
    # State-weighted directions share evidence across wordings. SVD uses training and replay only.
    _, _, vh = torch.linalg.svd(norm[train | replay], full_matrices=False)
    basis = vh[:48].T.contiguous()
    reduced = norm @ basis
    som_x = (states[:, :, None] * reduced[:, None, :]).flatten(1)
    selected = train | replay
    first = torch.arange(len(h)) == torch.repeat_interleave(
        lengths.cumsum(0) - lengths, lengths
    )
    tw = torch.where(first | labels.eq(1), 2.0, 1.0)
    tw[replay] = 2.5
    if protected:
        affect = torch.tensor([r["group"] == "affect" for r in examples])[owner]
        # Keep the neutral language head anchored, especially on numbers and subsequent words.
        # Learn physiological continuations only from matched-state dialogues.
        ordinary = torch.tensor([r["group"] == "ordinary" for r in examples])[owner]
        desired[ordinary] = 0.0
        desired[train & ~affect & ~first] = 0.0

    def prediction(logits):
        values, cols = logits.max(1)
        return torch.where(values >= maximum, ids[cols], winner)

    baseline = prediction(old)
    stats = lambda raw, mask: int((prediction(raw)[mask] == labels[mask]).sum())
    best = None
    for state_strength in (1.5, 3.0):
        design = torch.cat((gate * norm, state_strength * som_x), 1)
        if protected:
            design = torch.cat((0.22 * gate * norm, state_strength * som_x), 1)
        X = design[selected] * tw[selected, None]
        gram = X @ X.T
        for ridge in (0.004, 0.025, 0.12):
            coef = torch.linalg.solve(
                gram + ridge * torch.eye(len(X)), desired[selected] * tw[selected, None]
            )
            delta = coef.T @ X
            dx = delta[xi, :width] / scale
            if protected:
                dx = 0.22 * dx
            ds = state_strength * delta[si, width:]
            change = gate * (h @ dx.T)
            body = som_x @ ds.T
            old_body = torch.zeros_like(body)
            old_body[:, torch.searchsorted(somatic_ids, soma["ids"])] = old_soma
            for strength in (0.35, 0.55, 0.8) if protected else (0.75, 1.0, 1.3):
                raw = current.clone()
                raw[:, xi] += strength * change
                raw[:, si] += (old_body + strength * body).clamp(
                    -9, 9
                ) - old_body.clamp(-9, 9)
                pred = prediction(raw)
                logp = raw.gather(1, yi[:, None]).flatten() - torch.logaddexp(
                    raw.logsumexp(1), outside
                )
                state_val = val & (states.norm(dim=1) > 0.8)
                replay_change = float((pred[replay] != baseline[replay]).float().mean())
                family = []
                for mask in (val & first, val & labels.eq(1), state_val, val):
                    family.append(float(logp[mask].mean()))
                score = sum(family) / len(family) - 3 * replay_change
                if best is None or score > best[0]:
                    best = (
                        score,
                        strength * dx,
                        strength * ds / scale,
                        ridge,
                        state_strength,
                        strength,
                        raw,
                    )
    score, dx, ds, ridge, state_strength, strength, final = best
    if review:
        score, dx, ds, final = fit_reviewed(
            h,
            scale,
            basis,
            states,
            gate,
            soma,
            somatic_ids,
            old_soma,
            idx,
            current,
            old,
            outside,
            yi,
            xi,
            si,
            train,
            replay,
            val,
            first,
            objective_review,
        )
    expr_delta = torch.zeros((len(editable), width))
    expr_delta[torch.searchsorted(editable, expr["ids"])] = expr["delta"]
    expression = {
        **expr,
        "ids": editable,
        "weight": new_weight.contiguous(),
        "delta": (expr_delta + dx).contiguous(),
    }
    old_rank = soma["basis"].shape[1]
    tensor = torch.zeros(
        len(somatic_ids), len(cfg["somatic_channels"]), old_rank + basis.shape[1]
    )
    tensor[torch.searchsorted(somatic_ids, soma["ids"]), :, :old_rank] = soma[
        "weight"
    ].reshape(len(soma["ids"]), len(cfg["somatic_channels"]), old_rank)
    tensor[:, :, old_rank:] = ds.reshape(
        len(somatic_ids), len(cfg["somatic_channels"]), -1
    )
    somatic = {
        **soma,
        "ids": somatic_ids,
        "basis": torch.cat((soma["basis"], basis), dim=1).contiguous(),
        "weight": tensor.flatten(1).contiguous(),
    }
    report = dict(
        parent=PARENT.name,
        records=len(examples),
        positions=len(h),
        ridge=ridge,
        state_strength=state_strength,
        multiplier=strength,
        validation_selection=score,
        method="Conditional regularized native readout fit",
        counts={
            r: dict(positions=int(m.sum()), before=stats(old, m), after=stats(final, m))
            for r, m in (("train", train), ("replay", replay), ("development", val))
        },
    )
    if review:
        report.update(
            method="Cross-entropy and pairwise preference on teacher and reviewed policy trajectories; reference KL on replay",
            reviewed_forks=len(objective_review),
            review_sha256=hashlib.sha256(review.read_bytes()).hexdigest(),
        )
        for k in ("ridge", "state_strength", "multiplier"):
            report.pop(k)
    with tempfile.TemporaryDirectory(dir=native.ART) as tmp:
        staged = Path(tmp) / "model"
        native.snapshot(PARENT, staged)
        manifest = dict(base=PARENT.name, edits={})
        for key, data, old_data in (
            ("expression", expression, expr),
            ("somatic", somatic, soma),
        ):
            filename = cfg[key + "_weights"]
            pending = staged / (filename + ".pending")
            save_file(data, str(pending))
            pending.replace(staged / filename)
            count = lambda d: sum(
                t.numel() for t in d.values() if t.is_floating_point()
            )
            extra = count(data) - count(old_data)
            cfg["parameters"] += extra
            cfg[key + "_parameters"] += extra
            manifest["edits"][key] = dict(
                file=filename,
                sha256=hashlib.sha256((staged / filename).read_bytes()).hexdigest(),
            )
        native.write(staged / "config.json", cfg)
        native.write(staged / "transfer-training.json", report)
        native.write(staged / "component-sources.json", manifest)
        staged.rename(output)
    print(json.dumps(report), flush=True)


@torch.inference_mode(False)
def fit_reviewed(
    h,
    scale,
    basis,
    states,
    gate,
    soma,
    somatic_ids,
    old_soma,
    idx,
    current,
    old,
    outside,
    yi,
    xi,
    si,
    train,
    replay,
    val,
    first,
    reviewed,
):
    # Learn the relative preference at the first divergence with the resident's own observed error.
    # The retained complement carries all probability outside the edited vocabulary.
    import torch.nn.functional as F

    z = h @ basis / scale
    rms = z[train].square().mean(0).sqrt().clamp_min(0.01)
    z = (z / rms).clone()
    x = (gate * z).clone()
    body = (states[:, :, None] * z[:, None, :]).flatten(1).clone()
    old_body = torch.zeros(len(h), len(somatic_ids))
    old_body[:, torch.searchsorted(somatic_ids, soma["ids"])] = old_soma
    current, old, outside, yi, xi, si, train, replay, val, first = (
        t.clone()
        for t in (current, old, outside, yi, xi, si, train, replay, val, first)
    )
    logits0 = torch.cat((old, outside[:, None]), 1)
    ref = logits0.log_softmax(1)
    pos = torch.tensor(list(reviewed), dtype=torch.long)
    rivals = idx(torch.tensor(list(reviewed.values()), dtype=torch.long)).clone()
    expr = torch.nn.Parameter(torch.zeros(len(xi), z.shape[1]))
    som = torch.nn.Parameter(torch.zeros(len(si), body.shape[1]))
    optimiser = torch.optim.AdamW((expr, som), lr=0.014, weight_decay=0.025)
    best = None
    weights = 1 + 1.5 * first.float() + yi.eq(int(idx(torch.tensor([1])))).float()

    def probabilities():
        logits = current.clone()
        logits[:, xi] += x @ expr.T
        logits[:, si] += (old_body + body @ som.T).clamp(-9, 9) - old_body.clamp(-9, 9)
        logp = torch.cat((logits, outside[:, None]), 1).log_softmax(1)
        kl = (ref.exp() * (ref - logp)).sum(1)
        nll = -logp.gather(1, yi[:, None]).flatten()
        return logits, nll, kl

    for step in range(121):
        logits, nll, kl = probabilities()
        if step % 5 == 0:
            with torch.no_grad():
                score = -float(
                    (nll[val] * weights[val]).sum() / weights[val].sum()
                    + kl[replay].mean()
                )
                if best is None or score > best[0]:
                    best = (
                        score,
                        expr.detach().clone(),
                        som.detach().clone(),
                        logits.detach().clone(),
                    )
        if step == 120:
            break
        margin = logits[pos, yi[pos]] - logits[pos, rivals]
        loss = (nll[train] * weights[train]).sum() / weights[
            train
        ].sum() + 0.85 * F.softplus(1.2 - margin).mean()
        loss += (
            2.5 * kl[replay].mean()
            + 0.12 * kl[train].mean()
            + 0.004 * (expr.square().mean() + som.square().mean())
        )
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_((expr, som), 2.0)
        optimiser.step()
    score, expr, som, logits = best
    dx = (expr / rms) @ basis.T / scale
    ds = (som.reshape(len(si), states.shape[1], -1) / rms).flatten(1) / scale
    return score, dx, ds, logits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument(
        "--protected",
        action="store_true",
        help="Fit from R4 with neutral continuations protected",
    )
    parser.add_argument(
        "--review", type=Path, help="Verified judgements of private training rollouts"
    )
    options = parser.parse_args()
    if options.fit:
        fit(options.protected, options.review)
    else:
        collect()
