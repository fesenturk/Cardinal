"""Calibrate a fused resident's low-rank language readout on ownership and turn boundaries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import train_resident_transfer as transfer
from train_resident_transfer import native


PARENT = native.ART / "cardinal-m-open-resident-r7"
DEST = PARENT.with_name("cardinal-m-open-resident-r8")


def curriculum(mirrored=False):
    rows = []

    def add(lines, answer, group, split="train", state="neutral"):
        rows.append(
            dict(lines=lines, answer=answer, group=group, split=split, state=state)
        )

    # In each pair only the history changes. The last question is identical.
    histories = [
        (
            "Who mended the film projector?",
            "I did. Bea held the lamp.",
            "Bea did. I held the lamp.",
            "Was the repair your work?",
        ),
        (
            "Someone unlocked the blue gate.",
            "I unlocked it after breakfast.",
            "My neighbour unlocked it; I went for the cart.",
            "Did you do it?",
        ),
        (
            "Who grows the herbs we bought?",
            "My garden supplies the herbs.",
            "My cousin grows them; I buy mine from her too.",
            "Are they from your garden?",
        ),
        (
            "Who drew the map in this folder?",
            "I drew it yesterday by the fire.",
            "Nia drew it while I cooked.",
            "So you were the mapmaker?",
        ),
        (
            "The rehearsal needs someone to play the flute.",
            "I play flute. My sister plays cello.",
            "My sister plays flute. I play cello.",
            "Are you the flautist?",
        ),
        (
            "One of you caught the morning tram.",
            "I caught it. My friend cycled.",
            "My friend caught it. I cycled.",
            "Was the passenger you?",
        ),
        (
            "Which person holds the dye samples?",
            "I've got them in my apron.",
            "The dyer has them. I handed them back.",
            "Are you the right person to ask for the samples?",
        ),
        (
            "Someone hung these curtains.",
            "I was the one on the ladder.",
            "Jack hung them. I stayed on the ground.",
            "Was that you?",
        ),
        (
            "Who trimmed the orchard this winter?",
            "I trimmed the trees myself.",
            "My aunt trimmed them. I stacked the branches.",
            "Were you the one who did the trimming?",
        ),
        (
            "Someone took the supper shift.",
            "I took that shift before my friend could.",
            "My friend took it before I could.",
            "Was it your shift?",
        ),
    ]
    for i, (prompt, yes, no, last) in enumerate(histories):
        split = "validation" if i >= 8 else "train"
        add(
            [prompt, yes, last],
            ("Yes." if i % 2 else "Yes, that was me."),
            "ownership",
            split,
        )
        add(
            [prompt, no, last],
            ("No, it wasn't." if i % 2 else "No."),
            "ownership",
            split,
        )
    if mirrored:
        # Role, possession and authorship vary independently of the question's wording.
        scenarios = [
            (
                "One of us will conduct the orchestra.",
                "I'm conducting. Hal plays drums.",
                "Hal is conducting. I'm playing drums.",
                "Will you be the conductor?",
            ),
            (
                "I met two people before the play.",
                "I was in the band, and Fran was visiting.",
                "Fran was in the band. I only went to listen.",
                "So you were a musician that night?",
            ),
            (
                "Who looks after the lamps?",
                "The lamps are my responsibility.",
                "The lamps are my sister's responsibility.",
                "Should I speak to you about them?",
            ),
            (
                "There are two people to thank for last night's supper.",
                "I made the stew; Sol made the pie.",
                "Sol made the stew; I made the pie.",
                "Was the stew your contribution?",
            ),
            (
                "Everyone left a drawing on the piano.",
                "Mine is the one in charcoal.",
                "Mine is in pencil. The one in charcoal is Ed's.",
                "Is the charcoal drawing yours?",
            ),
            (
                "Which of you does the night rounds?",
                "My shift starts at midnight.",
                "My shift ends at noon; Mina covers the night.",
                "Are you the night worker, then?",
            ),
            (
                "I need the notebook that records the tides.",
                "I carry that notebook wherever I go.",
                "Ana carries that notebook wherever she goes.",
                "Are you the person with it?",
            ),
            (
                "I wondered who had been waiting at the quay.",
                "I was waiting there while Tom tied the boat.",
                "Tom was waiting there. I was on the boat.",
                "So was that you on the quay?",
            ),
            (
                "Who organized the rehearsal?",
                "I booked the hall and arranged the time.",
                "I followed the arrangements Cara made.",
                "Were you the organizer?",
            ),
            (
                "The group needed somebody to bring wool.",
                "I packed the wool in my bag.",
                "Ona packed the wool. I brought the dye.",
                "Did you bring the wool?",
            ),
            (
                "There was a solo in the second act.",
                "I played that solo on my viola.",
                "I heard Bea play that solo from the wings.",
                "Was it you I heard playing?",
            ),
            (
                "Somebody here was born on the island.",
                "My family moved away after I was born there.",
                "My son was born there. I was born inland.",
                "Are you the islander I heard about?",
            ),
            (
                "You and Leo both came by before dark.",
                "I came on horseback. Leo walked.",
                "Leo came on horseback. I walked.",
                "Were you the rider?",
            ),
            (
                "A lady and a gentleman arrived for the garden party.",
                "I was invited to the party. Pat came to fix the roof.",
                "Pat was invited to the party. I came to fix the roof.",
                "Were you there as a guest?",
            ),
            (
                "Two people share this studio.",
                "I sculpt clay. John shapes glass.",
                "John sculpts clay. I shape glass.",
                "Was the clay sculpture yours?",
            ),
            (
                "Someone sang a lullaby upstairs.",
                "I sang it as I folded the laundry.",
                "My grandfather sang it while I folded the laundry.",
                "Was that your voice?",
            ),
            (
                "Whose knitted jacket is this?",
                "The jacket is mine. I left it on a hook.",
                "The jacket is Anna's. Mine is in the loft.",
                "Does this one belong to you?",
            ),
            (
                "I was told one of you repaired the canal lock.",
                "I did the repair. My friend brought our lunch.",
                "My friend did the repair. I brought our lunch.",
                "Did I find the person who fixed it?",
            ),
            (
                "Which person receives the deliveries?",
                "I take in the deliveries at our shop.",
                "My sister takes them in. I tend the cafe.",
                "Should I hand my delivery to you?",
            ),
            (
                "Somebody here saw the eclipse.",
                "I saw it from the top of the tower.",
                "Omar saw it. I was asleep.",
                "Were you the witness?",
            ),
        ]
        for i, (prompt, yes, no, last) in enumerate(scenarios):
            split = "validation" if i >= 16 else "train"
            add([prompt, yes, last], "Yes.", "ownership", split)
            add([prompt, no, last], "No.", "ownership", split)
    for prompt, acknowledgement, question, answer in [
        (
            "I counted fourteen green buttons and six yellow ones.",
            "I remember the counts.",
            "How many extra green buttons did I count?",
            "You counted **8** more green buttons than yellow ones.",
        ),
        (
            "I sold twenty loaves on Tuesday and five on Wednesday.",
            "I have the figures.",
            "How many extra loaves sold on Tuesday?",
            "You sold **15** more loaves on Tuesday.",
        ),
        (
            "There were eighteen apples. We used eleven.",
            "I've kept count.",
            "How many apples are still in the basket?",
            "There are **7** apples left in the basket.",
        ),
        (
            "I took seven mugs and then brought another five.",
            "I watched you carry both batches.",
            "How many mugs did I bring altogether?",
            "You brought **12** mugs altogether.",
        ),
        (
            "I grew ten roses and eight daisies.",
            "I remember those flowers.",
            "How many more roses did I grow?",
            "You grew two more roses than daisies.",
        ),
        (
            "The bill was thirty coins. The change was nine.",
            "I followed the sums.",
            "How much did the things cost?",
            "They cost twenty-one coins.",
        ),
        (
            "We split eighteen beads into pairs.",
            "I followed along.",
            "How many pairs does that make?",
            "That makes **9** pairs.",
        ),
        (
            "I shelved eleven plays and two novels.",
            "They are on the shelf.",
            "How many more plays are there?",
            "There are **9** more plays than novels.",
        ),
    ]:
        add(
            [prompt, acknowledgement, question],
            answer,
            "completion",
            "validation" if "shelved" in prompt else "train",
        )
    for row in transfer.lessons():
        # Keep the emotion and general language behaviour of the accepted parent.
        if (
            row["group"] == "affect"
            or row["group"] == "ordinary"
            or row["split"] == "validation"
        ):
            add(row["lines"], row["answer"], "retention", "replay", row["state"])
    for lines, answer, state in native.REPLAY:
        add(lines, answer, "retention", "replay", state)
    return rows


def collect(rows):
    def trace(row):
        h, labels, _ = native.capture(row["lines"], row["answer"], row["state"])
        return h.float(), labels

    with ThreadPoolExecutor(2) as pool:
        traces = []
        for i, item in enumerate(pool.map(trace, rows), 1):
            traces.append(item)
            if i % 8 == 0 or i == len(rows):
                print(f"Captured {i}/{len(rows)} histories", flush=True)
    return traces


def fit(records, traces, lexical=False, mirrored=False, endings=False):
    destination = (
        PARENT.with_name(
            "cardinal-m-open-resident-r10"
            if mirrored
            else "cardinal-m-open-resident-r9"
        )
        if lexical
        else DEST
    )
    if endings:
        destination = PARENT.with_name("cardinal-m-open-resident-r11")
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(6)
    torch.manual_seed(7816)
    cfg = json.loads((PARENT / "config.json").read_text())
    if cfg.get("distilled_weights"):
        raise ValueError(
            "This checkpoint also gates a hidden-state edit with the pragmatic attention"
        )
    lex = json.loads((PARENT / "lexical.json").read_text())
    width = sum(cfg["widths"])
    expr, soma, prag = [
        load_file(str(PARENT / cfg[key + "_weights"]))
        for key in ("expression", "somatic", "pragmatic")
    ]
    tokenizer = native.Tokenizer.load(PARENT / "tokenizer.json")
    table = np.memmap(
        PARENT / "embedding.q8", "u1", "r", shape=(lex["rows"], width // 32 * 34)
    )

    def question(text):
        packed = table[tokenizer.encode(text.strip().casefold())[:192]].reshape(
            -1, width // 32, 34
        )
        values = packed[:, :, :2].copy().view("<f2").astype("f4") * packed[
            :, :, 2:
        ].view("i1")
        return native.utterance_embedding(torch.from_numpy(values.reshape(-1, width)))

    h = torch.cat([x for x, _ in traces])
    labels = torch.cat([y for _, y in traces])
    lengths = torch.tensor([len(y) for _, y in traces])
    owner = torch.arange(len(records)).repeat_interleave(lengths)

    def mask(key, value):
        return torch.tensor([r[key] == value for r in records])[owner]

    first = torch.arange(len(h)) == (lengths.cumsum(0) - lengths)[owner]
    train, replay, val = [mask("split", s) for s in ("train", "replay", "validation")]
    corpus = train | replay
    ownership = mask("group", "ownership") & first
    boundary = labels.eq(1)
    edited = torch.unique(
        torch.cat((prag["ids"], labels[train & (ownership | boundary)]))
    )
    ids = torch.unique(torch.cat((expr["ids"], soma["ids"], edited, labels)))
    index = lambda tokens: torch.searchsorted(ids, tokens)
    editable = index(edited)
    target = index(labels)
    outside, outside_max, outside_winner = native.partition(h, ids, lex, width)
    raw = (
        h @ native.rows(PARENT, ids.numpy(), width).T
        + torch.from_numpy(np.load(PARENT / "lexical-bias.npy"))[ids]
    )
    q = torch.stack([question(r["lines"][-1]) for r in records])[owner]
    raw[:, index(expr["ids"])] += (q @ expr["weight"].T + expr["bias"]).sigmoid() * (
        h @ expr["delta"].T
    )
    states = torch.tensor(
        [
            [native.STATES[r["state"]][k] for k in cfg["somatic_channels"]]
            for r in records
        ]
    )
    states = (states / states.norm(dim=1, keepdim=True).clamp_min(1))[owner]
    raw[:, index(soma["ids"])] += (
        ((h @ soma["basis"])[:, None, :] * states[:, :, None]).flatten(1)
        @ soma["weight"].T
    ).clamp(-9, 9)
    ref = raw.clone()
    gated = (q @ prag["attention"] + prag["offset"]).sigmoid()[:, None]
    ref[:, index(prag["ids"])] += gated * (
        (h @ prag["basis"]) @ prag["weight"].T + prag["bias"]
    ).clamp(-10, 10)
    if endings:
        return fit_native_turn_boundary(
            destination, records, lengths, h, labels, ref, ids, outside_max, width, lex
        )
    ref_logp = torch.cat((ref, outside[:, None]), 1).log_softmax(1)
    if lexical:
        return materialize(
            destination,
            records,
            h,
            labels,
            ids,
            ref,
            outside,
            outside_max,
            outside_winner,
            train,
            val,
            replay,
            ownership,
            tokenizer,
            width,
            lex,
            mirrored,
        )
    _, _, vh = torch.linalg.svd(h[corpus], full_matrices=False)
    basis = vh[:96].T.contiguous()
    z = h @ basis
    rms = z[corpus].square().mean(0).sqrt().clamp_min(0.03)
    z = z / rms
    features = torch.cat((z, torch.ones(len(z), 1)), 1)
    constant_gate = torch.tensor(6.0).sigmoid()
    # Distil the old conditional readout before fitting the context-aware residual.
    f = features[corpus]
    initial = torch.linalg.solve(
        f.T @ f + 1.2 * torch.eye(f.shape[1]),
        f.T @ ((ref - raw)[corpus][:, editable] / constant_gate),
    )
    coefficients = torch.nn.Parameter(initial.T.contiguous())
    optimizer = torch.optim.AdamW((coefficients,), lr=0.018, weight_decay=0.02)
    weights = 1.0 + 5.0 * ownership + 4.0 * boundary
    polarity = torch.tensor([tokenizer.encode(word)[0] for word in ("Yes", "No")])
    competitors = index(torch.where(labels.eq(polarity[0]), polarity[1], polarity[0]))

    def objective():
        logits = raw.clone()
        logits[:, editable] += constant_gate * (features @ coefficients.T).clamp(
            -10, 10
        )
        logp = torch.cat((logits, outside[:, None]), 1).log_softmax(1)
        nll = -logp.gather(1, target[:, None]).squeeze(1)
        kl = (ref_logp.exp() * (ref_logp - logp)).sum(1)
        margin = logits.gather(1, (target[:, None])).squeeze(1) - logits.gather(
            1, competitors[:, None]
        ).squeeze(1)
        return logits, nll, kl, torch.nn.functional.softplus(1.5 - margin)

    def prediction(logits):
        best, col = logits.max(1)
        return torch.where(best >= outside_max, ids[col], outside_winner)

    best = None
    for step in range(181):
        logits, nll, kl, penalty = objective()
        if step % 4 == 0:
            with torch.no_grad():
                score = float(
                    nll[val & ownership].mean()
                    + 0.65 * nll[val & boundary].mean()
                    + 0.25 * nll[val].mean()
                    + 1.6 * kl[replay].mean()
                )
                if best is None or score < best[0]:
                    best = (
                        score,
                        step,
                        coefficients.detach().clone(),
                        logits.detach().clone(),
                    )
        if step == 180:
            break
        # Correct affirmative and negative examples in parallel; keep partial sentences fluent.
        loss = (weights[train] * nll[train]).sum() / weights[
            train
        ].sum() + 0.85 * penalty[train & ownership].mean()
        loss += (
            2.8 * kl[replay].mean() + 0.20 * kl[train & ~ownership & ~boundary].mean()
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_((coefficients,), 2.0)
        optimizer.step()
    score, step, coef, selected = best
    packed = dict(
        ids=edited,
        attention=torch.zeros_like(prag["attention"]),
        offset=torch.full_like(prag["offset"], 6.0),
        basis=basis,
        weight=(coef[:, :-1] / rms).contiguous(),
        bias=coef[:, -1].contiguous(),
    )
    report = dict(
        parent=PARENT.name,
        records=len(records),
        positions=len(h),
        selected_step=step,
        score=score,
        curriculum_sha256=hashlib.sha256(
            json.dumps(records, sort_keys=True).encode()
        ).hexdigest(),
        method="Rank-96 full-vocabulary likelihood and polarity margin; reference KL protects retained dialogue. No serving prompt changes.",
        counts={},
    )
    for name, subset in (
        ("ownership_validation", val & ownership),
        ("boundary_validation", val & boundary),
        ("development", val),
        ("training", train),
        ("retention", replay),
    ):
        report["counts"][name] = dict(
            positions=int(subset.sum()),
            before=int((prediction(ref)[subset] == labels[subset]).sum()),
            after=int((prediction(selected)[subset] == labels[subset]).sum()),
        )
    with tempfile.TemporaryDirectory(dir=native.ART) as tmp:
        staged = Path(tmp) / "model"
        native.snapshot(PARENT, staged)
        filename = cfg["pragmatic_weights"]
        pending = staged / (filename + ".pending")
        save_file(packed, str(pending))
        pending.replace(staged / filename)
        count = lambda data: sum(
            v.numel() for v in data.values() if v.is_floating_point()
        )
        cfg["parameters"] += count(packed) - count(prag)
        cfg["pragmatic_parameters"] = count(packed)
        native.write(staged / "config.json", cfg)
        native.write(staged / "grounding-training.json", report)
        native.write(
            staged / "component-sources.json",
            dict(
                base=PARENT.name,
                edits={
                    "pragmatic": dict(
                        file=filename,
                        sha256=hashlib.sha256(
                            (staged / filename).read_bytes()
                        ).hexdigest(),
                    )
                },
            ),
        )
        staged.rename(DEST)
    print(json.dumps(report), flush=True)


def materialize(
    destination,
    records,
    h,
    labels,
    vocab,
    reference,
    outside,
    outside_max,
    outside_winner,
    train,
    valid,
    replay,
    ownership,
    tokenizer,
    width,
    lex,
    mirrored=False,
):
    """Update three physical Q8 rows. Every other lexical row and previous learned head is retained."""
    scope = {tokenizer.encode("Yes")[0], tokenizer.encode("No")[0]}
    ids = torch.tensor(sorted(scope if mirrored else scope | {1}))
    cols = torch.searchsorted(vocab, ids)
    gold = torch.searchsorted(vocab, labels)
    terminal = labels.eq(1)
    if mirrored:
        pair_idx = (train & ownership).nonzero().flatten().reshape(-1, 2)
        if not (
            labels[pair_idx[:, 0]].eq(tokenizer.encode("Yes")[0]).all()
            and labels[pair_idx[:, 1]].eq(tokenizer.encode("No")[0]).all()
        ):
            raise ValueError(
                "Expected consecutive affirmative and negative trajectories"
            )
        # Fit the subspace swept out by counterfactual histories; the last speaker turn is identical within each pair.
        differences = h[pair_idx[:, 0]] - h[pair_idx[:, 1]]
        _, _, vh = torch.linalg.svd(differences, full_matrices=False)
        opening = h[train & ownership].mean(0) - h[train & ~ownership].mean(0)
        basis = torch.linalg.qr(
            torch.cat((vh[:16], opening[None]), 0).T, mode="reduced"
        ).Q.contiguous()
    else:
        _, _, vh = torch.linalg.svd(h[train | replay], full_matrices=False)
        basis = vh[:96].T.contiguous()
    projected = h @ basis
    rms = projected[train | replay].square().mean(0).sqrt().clamp_min(0.03)
    features = projected / rms
    weight = torch.nn.Parameter(torch.zeros(len(ids), features.shape[1]))
    bias = torch.nn.Parameter(torch.zeros(len(ids)))
    opt = torch.optim.AdamW((weight, bias), lr=0.018, weight_decay=0.03)
    old = torch.cat((reference, outside[:, None]), 1).log_softmax(1)

    def scores(change):
        logits = reference.clone()
        logits[:, cols] += change
        lp = torch.cat((logits, outside[:, None]), 1).log_softmax(1)
        kl = (old.exp() * (old - lp)).sum(1)
        nll = -lp.gather(1, gold[:, None]).flatten()
        competitor = logits.detach().clone()
        competitor.scatter_(1, gold[:, None], -torch.inf)
        gap = logits.gather(1, gold[:, None]).flatten() - torch.maximum(
            outside_max, competitor.max(1).values
        )
        v, j = logits.max(1)
        pred = torch.where(v >= outside_max, vocab[j], outside_winner)
        return nll, kl, gap, pred

    base_pred = scores(torch.zeros(len(h), len(ids)))[-1]
    cases = [
        dict(lines=r["lines"], state=r["state"], answer=r["answer"]) for r in records
    ]
    best = None
    for step in range(161):
        change = features @ weight.T + bias
        nll, kl, gap, pred = scores(change)
        if step % 4 == 0:
            with torch.no_grad():
                # Both assignments must carry through to new speakers and events.
                misses = float(
                    (pred[valid & ownership] != labels[valid & ownership])
                    .float()
                    .mean()
                )
                dev = float(
                    nll[valid & ownership].mean() + nll[valid & terminal].mean()
                )
                key = dev + 1.5 * misses + 4 * float(kl[replay].mean())
                if mirrored:
                    both = (
                        pred[valid & ownership]
                        .eq(labels[valid & ownership])
                        .reshape(-1, 2)
                        .all(1)
                    )
                    key = (
                        float(nll[valid & ownership].mean())
                        + 3 * (1 - float(both.float().mean()))
                        + 5 * float(kl[replay].mean())
                    )
                if best is None or key < best[0]:
                    best = (
                        key,
                        step,
                        (weight.detach() / rms) @ basis.T,
                        bias.detach().clone(),
                    )
        if step == 160:
            break
        desired = train & (ownership | terminal)
        # Ranking the end token against every continuation also teaches when speech is allowed to continue.
        loss = nll[train & ownership].mean() + 0.85 * nll[train & terminal].mean()
        loss += 0.9 * torch.nn.functional.softplus(2 - gap[desired]).mean()
        loss += (
            3 * kl[replay].mean()
            + 0.45 * kl[train & ~desired].mean()
            + 0.008 * change[replay].square().mean()
        )
        if mirrored:
            p, n = pair_idx.unbind(1)
            yes, no = (
                int(torch.searchsorted(vocab, torch.tensor(tokenizer.encode(s)[0])))
                for s in ("Yes", "No")
            )
            local_yes, local_no = (
                int(torch.searchsorted(cols, torch.tensor(i))) for i in (yes, no)
            )
            preference = (
                reference[:, yes]
                - reference[:, no]
                + change[:, local_yes]
                - change[:, local_no]
            )
            loss += (
                1.5
                * torch.nn.functional.softplus(4 - preference[p] + preference[n]).mean()
            )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_((weight, bias), 1.5)
        opt.step()
    score, step, dw, db = best
    packed, real_delta = quantized_update(ids, dw, width)
    pred = scores(h @ real_delta.T + db)[-1]
    counts = {
        name: dict(
            positions=int(m.sum()),
            before=int((base_pred[m] == labels[m]).sum()),
            after=int((pred[m] == labels[m]).sum()),
        )
        for name, m in (
            ("ownership_validation", valid & ownership),
            ("boundary_validation", valid & terminal),
            ("development", valid),
            ("retention", replay),
        )
    }
    report = dict(
        records=len(records),
        selected_step=step,
        selection_score=score,
        counts=counts,
        curriculum_sha256=hashlib.sha256(
            json.dumps(cases, sort_keys=True).encode()
        ).hexdigest(),
        method=(
            "Within-history-pair preference loss in a learned counterfactual subspace, plus full-vocabulary margin and reference KL."
            if mirrored
            else "Next-token cross-entropy and full-vocabulary margin with reference KL. Three native Q8 output rows and their biases."
        ),
    )
    save_quantized_update(destination, ids, packed, db, lex, report)


def quantized_update(ids, delta, width):
    from weight_fusion_components import OPENWEBUI_ROOT
    from weight_fusion_gguf import Weights

    before = native.rows(PARENT, ids.numpy(), width)
    with Weights(directory=OPENWEBUI_ROOT / "llama.cpp") as handler:
        packed = handler.quantize_q8((before + delta).contiguous().numpy())
    blocks = packed.reshape(len(ids), width // 32, 34)
    after = torch.from_numpy(
        (
            blocks[:, :, :2].copy().view("<f2").astype("f4")
            * blocks[:, :, 2:].view("i1")
        ).reshape(len(ids), width)
    )
    return packed, after - before


def save_quantized_update(destination, ids, packed, db, lex, report):
    with tempfile.TemporaryDirectory(dir=native.ART) as temp:
        staged = Path(temp) / "model"
        native.snapshot(PARENT, staged)
        pending = staged / "new-readout.q8"
        shutil.copyfile(PARENT / "readout.q8", pending)
        with pending.open("r+b") as output:
            for i, row in zip(ids.tolist(), packed, strict=True):
                output.seek(i * row.nbytes)
                output.write(row.tobytes())
        with pending.open("rb") as stream:
            new_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        pending.replace(staged / "readout.q8")
        old_hash = lex["validation"]["readout"]["sha256"]
        lex["validation"]["readout"]["sha256"] = new_hash
        native.write(staged / "lexical.json", lex)
        bs = np.load(PARENT / "lexical-bias.npy")
        bs[ids.numpy()] += db.numpy()
        pending = staged / "new-bias.npy"
        np.save(pending, bs)
        pending.replace(staged / "lexical-bias.npy")
        upstream_path = PARENT / "lexical-row-fit.json"
        upstream = (
            json.loads(upstream_path.read_text()) if upstream_path.is_file() else {}
        )
        report.update(
            parent=PARENT.name,
            ids=sorted(set(ids.tolist()) | set(upstream.get("ids", ()))),
            fitted_rows=ids.tolist(),
            immediate_parent_readout=old_hash,
            parent_readout=upstream.get("parent_readout", old_hash),
            readout_sha256=new_hash,
        )
        native.write(staged / "lexical-row-fit.json", report)
        native.write(
            staged / "component-sources.json",
            dict(
                base=PARENT.name,
                edits={
                    "readout": {"file": "readout.q8", "sha256": new_hash},
                    "bias": {
                        "file": "lexical-bias.npy",
                        "sha256": hashlib.sha256(
                            (staged / "lexical-bias.npy").read_bytes()
                        ).hexdigest(),
                    },
                },
            ),
        )
        staged.rename(destination)
    print(json.dumps(report), flush=True)


def ending_lessons():
    from simulation_training.run import HERE, prepare

    # The same generic in-world corpus can calibrate turn endings for either model format.
    rows = curriculum()
    _, examples, _ = prepare(HERE / "cardinal.profile.json")
    for row in examples:
        if row.get("state") or row["group"] == "individuality":
            continue
        rows.append(
            dict(
                lines=[m["content"] for m in row["messages"]],
                answer=row["chosen"],
                state="neutral",
                group=row["group"],
                split=row["split"],
            )
        )
    # Include genuine reasons, follow-up questions and multi-sentence endings.
    open_turns = (
        (
            "What do you like about watching the rain?",
            "The sound on the windows. It makes the room feel quiet.",
        ),
        ("Will you pick a place for us to sit?", "I'd take the step by the door."),
        ("Why keep the pressed leaf?", "It reminds me of the first day we met."),
        (
            "How should I introduce you at dinner?",
            "I'm one of the people who live here.",
        ),
        ("I've met your brother. Who are you?", "I'm his sister."),
        ("There's someone at the door. Who's there?", "It's me. Can I come in?"),
        (
            "What connects you to the neighbours?",
            "I'm a person who lives on their street.",
        ),
        ("Would you choose a blanket or a thick coat?", "The coat. I can walk in it."),
        ("What made you decide on the lantern?", "I'd like to see the way back."),
        (
            "Tell me what you want to do after lunch.",
            "Walk to the market. I need to buy some chalk.",
        ),
        ("Which title suits you for this little story?", "A traveller."),
        ("How would you describe yourself in just a few words?", "I'm a person."),
    )
    for i, (line, answer) in enumerate(open_turns):
        rows.append(
            dict(
                lines=[line],
                answer=answer,
                state="neutral",
                group="free dialogue",
                split="validation" if i % 4 == 3 else "train",
            )
        )
    return rows


def fit_native_turn_boundary(
    destination, records, lengths, h, labels, reference, vocab, outside_max, width, lex
):
    from simulation_training.fit_turn_boundary import assemble, calibrate, measure

    end_id = 1
    column = int(torch.searchsorted(vocab, torch.tensor(end_id)))
    other = reference.clone()
    other[:, column] = -torch.inf
    margin = reference[:, column] - torch.maximum(other.max(1).values, outside_max)
    paths = []
    for i, (row, features, delta, gold) in enumerate(
        zip(
            records,
            h.split(lengths.tolist()),
            margin.split(lengths.tolist()),
            labels.split(lengths.tolist()),
            strict=True,
        )
    ):
        if gold[-1] != end_id or torch.any(gold[:-1] == end_id):
            raise ValueError("Each captured answer needs one natural terminal target")
        paths.append(
            dict(
                id=i,
                split=row["split"],
                group="replay" if row["split"] == "replay" else row["group"],
                hidden=features,
                margin=delta,
                stop=end_id,
                length=len(delta),
            )
        )
    # Keep independent held-out examples and divide replay deterministically between fit and checks.
    train = [
        p
        for p in paths
        if p["split"] == "train" or p["split"] == "replay" and p["id"] % 2 == 0
    ]
    held = [
        p
        for p in paths
        if p["split"] == "validation" or p["split"] == "replay" and p["id"] % 2 == 1
    ]
    weight, bias, review = calibrate(train, held)
    ids = torch.tensor([end_id])
    packed, delta = quantized_update(ids, weight, width)
    hidden, prior, blank, terminal, replay = assemble(held)
    measured = measure(
        prior + (hidden @ delta.T + bias).flatten(), blank, terminal, replay
    )
    baseline = review["incumbent"]
    if measured["correct_ends"] <= baseline["correct_ends"] or any(
        measured[k] > baseline[k] for k in ("blank", "premature", "replay_premature")
    ):
        raise ValueError(
            f"Quantized stopping rule did not improve held-out endings cleanly: {baseline} -> {measured}"
        )
    record = dict(
        records=len(records),
        fit_paths=len(train),
        held_paths=len(held),
        selected_step=review["step"],
        calibration=review,
        measured_after_quantization=measured,
        curriculum_sha256=hashlib.sha256(
            json.dumps(records, sort_keys=True).encode()
        ).hexdigest(),
        method="Shared PyTorch end-of-turn calibration on native hidden states, quantized into the single existing stop-token row.",
    )
    save_quantized_update(destination, ids, packed, bias, lex, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument(
        "--lexical",
        action="store_true",
        help="Fit the small materialized lexical update using R7 as the reference",
    )
    parser.add_argument(
        "--mirrored",
        action="store_true",
        help="Continue R9 by learning history-sensitive attribution on matched pairs",
    )
    parser.add_argument(
        "--endings",
        action="store_true",
        help="Fit the shared turn-ending objective to the physical stop-token row of R10",
    )
    options = parser.parse_args()
    if options.endings:
        PARENT = PARENT.with_name("cardinal-m-open-resident-r10")
    elif options.mirrored:
        PARENT = PARENT.with_name("cardinal-m-open-resident-r9")
    records = ending_lessons() if options.endings else curriculum(options.mirrored)
    traces = collect(records)
    if options.fit:
        fit(
            records,
            traces,
            options.lexical or options.mirrored,
            options.mirrored,
            options.endings,
        )
