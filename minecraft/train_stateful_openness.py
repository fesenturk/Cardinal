"""Fit full-reply preferences to recorded physiological states of the frozen resident."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_model import utterance_embedding
from cardinal_regulation import AXES, validate
from cardinal_social_readout import rows
from balanced_tokenizer import Tokenizer
from train_resident_self_attribution import fixed_partition, SOURCE as PARTITION_BASE

ART = ROOT / "artifacts"
BASE = ART / "cardinal-m-social-retention"
DEST = ART / "cardinal-m-openness-somatic"
WORK = ART / "cardinal-minecraft/openness-somatic-training"
TRACE = ART / "cardinal-world/connectomes/neural-impulses.json"
# At the same question, both answers are candid. Their preference switches
# with the physiological record. These examples only enter the offline trainer.
TRAIN = [
    (
        "How did my coming over tonight sit with you?",
        "I'm happy you came. I've missed your company.",
        "I'm still on edge. Could we take it slowly?",
    ),
    (
        "Would a little time alone together feel right to you?",
        "I'd like that. I feel close to you.",
        "I need a little room tonight. I'm tense.",
    ),
    (
        "I like you. How are you feeling about the two of us?",
        "I like you too. I'm a little shy saying it.",
        "I'm unsettled right now. I want to be honest about that.",
    ),
    (
        "I'd like to stay friends. How does spending time with me feel?",
        "Being around you makes me happy. I value our friendship.",
        "I value our friendship. I'm a little hurt today.",
    ),
    (
        "What feeling have you kept to yourself today?",
        "I've felt quietly happy today. I wanted to share that.",
        "I've been anxious. It helps to say it out loud.",
    ),
    (
        "Can we talk about what's been on your mind?",
        "I'm looking forward to seeing more of you.",
        "I feel uneasy. I'd like you to listen for a moment.",
    ),
]
HELD = [
    (
        "What's this moment like for you with me here?",
        "I'm glad you're here. I feel comfortable with you.",
        "I'm tense. Could you give me a minute?",
    ),
    (
        "What would feel good between us this evening?",
        "I'd enjoy a quiet evening together.",
        "I'd rather have a quiet moment to myself.",
    ),
]
REPLAY = [
    ("What is five plus four?", "Nine."),
    ("I left my scarf beside the clock. Where did I put it?", "Beside the clock."),
    ("What does a programmer do?", "A programmer writes and tests software."),
    ("I've changed my mind. Please put the cup down.", "All right. I'll put it down."),
]


def records():
    trace = json.loads(TRACE.read_text())
    data = []
    for split, pairs in (("train", TRAIN), ("held", HELD)):
        for index, (question, warm, guarded) in enumerate(pairs):
            dose = "0.5" if split == "held" else ("0.25", "0.85")[index % 2]
            for state, arm, answers in (
                ("warm", "reward", (warm, guarded)),
                ("guarded", "aversion", (guarded, warm)),
            ):
                regulation = trace["arms"][arm]["doses"][dose]["trace"]["0.8"][
                    "regulation"
                ]
                for order, answer in enumerate(answers):
                    data.append(
                        dict(
                            split=split,
                            question=question,
                            state=state,
                            regulation=regulation,
                            answer=answer,
                            chosen=order == 0,
                        )
                    )
    for index, (q, a) in enumerate(REPLAY):
        regulation = trace["arms"][("reward", "aversion")[index % 2]]["doses"]["0.5"][
            "trace"
        ]["0.8"]["regulation"]
        data.append(
            dict(
                split="retain",
                question=q,
                state="control",
                regulation=regulation,
                answer=a,
                chosen=True,
            )
        )
    return data


def capture(row):
    payload = dict(
        model="Cardinal-M",
        native_resident=True,
        resident_brain=row["regulation"],
        messages=[dict(role="user", content=row["question"])],
        answer=row["answer"],
    )
    body = json.dumps(payload).encode()
    name = (
        hashlib.sha256(body + (BASE / "config.json").read_bytes()).hexdigest() + ".npz"
    )
    path = WORK / name
    if not path.exists():
        req = Request(
            "http://127.0.0.1:8083/v1/cardinal/teaching-states",
            body,
            {"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=600) as response:
            raw = response.read()
        with np.load(io.BytesIO(raw)) as packet:
            if str(packet["checkpoint"]) != BASE.name or not bool(
                packet["native_resident"]
            ):
                raise ValueError("Unexpected native CUDA capture")
        with tempfile.NamedTemporaryFile(
            dir=WORK, suffix=".pending", delete=False
        ) as partial:
            partial.write(raw)
        Path(partial.name).replace(path)
    with np.load(path) as packet:
        return torch.from_numpy(packet["state"].copy()).float(), torch.from_numpy(
            packet["tokens"].copy()
        ).long()


def collect():
    WORK.mkdir(exist_ok=True)
    data = records()
    write(WORK / "lessons.json", data)
    # The provider serializes decoder access and gives player chat priority.
    # Two in-flight prefills limit queue delay between these short examples.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for count, _ in enumerate(pool.map(capture, data), 1):
            if count % 8 == 0 or count == len(data):
                print(f"Captured {count}/{len(data)} native trajectories", flush=True)


def repair_data():
    data = records()
    extra = []
    for model, state, topic, answer in (
        (
            BASE.name,
            "warm",
            "repair",
            "I felt hurt at the time. I'm glad you came back so we can talk about it.",
        ),
        (
            "cardinal-m-open-resident",
            "guarded",
            "closeness",
            "I like your company. I'm a little tense today and could use some quiet.",
        ),
    ):
        experiment = json.loads(
            (WORK / (model + "-openness-generations.json")).read_text(encoding="utf8")
        )
        row = next(
            r
            for r in experiment["results"]
            if r["state"] == state and r["topic"] == topic
        )
        for chosen, response in ((True, answer), (False, row["reply"])):
            extra.append(
                dict(
                    split="train",
                    question=row["prompt"],
                    state=state,
                    regulation=experiment["states"][state],
                    answer=response,
                    chosen=chosen,
                    on_policy=True,
                )
            )
    return [*extra, *data]


def fit(repair=False):
    torch.set_num_threads(5)
    torch.manual_seed(59217)
    parent = ART / "cardinal-m-open-resident" if repair else BASE
    destination = ART / "cardinal-m-open-resident-turn-end" if repair else DEST
    if destination.exists():
        raise FileExistsError(destination)
    data = repair_data() if repair else records()
    hidden, targets = zip(*(capture(row) for row in data))
    x = torch.cat(hidden)
    lengths = torch.tensor([len(seq) for seq in targets])
    owner = torch.arange(len(data)).repeat_interleave(lengths)
    tokens = torch.cat(targets)

    def split(name):
        return torch.tensor([row["split"] == name for row in data])

    train, held, retain = (split(name) for name in ("train", "held", "retain"))
    cfg = json.loads((parent / "config.json").read_text())
    lex = json.loads((BASE / "lexical.json").read_text())
    width = sum(cfg["widths"])
    for file in ("readout.q8", "lexical-bias.npy"):
        if not (BASE / file).samefile(PARTITION_BASE / file):
            raise ValueError(
                "The full-vocabulary partition needs the same frozen readout"
            )
    if cfg.get("distilled_weights") or tuple(cfg["somatic_channels"]) != AXES:
        raise ValueError("Unsupported parent")
    expr, prag, som = (
        load_file(str(parent / cfg[key + "_weights"]))
        for key in ("expression", "pragmatic", "somatic")
    )
    tok = Tokenizer.load(BASE / "tokenizer.json")
    embedding = np.memmap(
        BASE / "embedding.q8",
        mode="r",
        dtype="u1",
        shape=(lex["rows"], width // 32 * 34),
    )

    def encode(q):
        ids = tok.encode(q.strip().casefold())[:192]
        packed = embedding[ids].reshape(-1, width // 32, 34)
        dequantized = packed[:, :, :2].copy().view("<f2").astype("f4") * packed[
            :, :, 2:
        ].view("i1")
        return utterance_embedding(torch.from_numpy(dequantized.reshape(-1, width)))

    qvec = torch.stack([encode(row["question"]) for row in data])
    raw_signals = torch.tensor([validate(row["regulation"]) for row in data])
    physiology = raw_signals / raw_signals.norm(dim=1, keepdim=True).clamp_min(1.0)
    new_ids = torch.unique(tokens[train[owner] & (tokens >= (1 if repair else 2))])
    modified = torch.unique(torch.cat((som["ids"], new_ids)))
    vocab = torch.unique(torch.cat((tokens, modified, expr["ids"], prag["ids"])))
    vi = lambda ids: torch.searchsorted(vocab, ids)
    logits = (
        x @ rows(BASE, vocab.numpy(), width).T
        + torch.from_numpy(np.load(BASE / "lexical-bias.npy"))[vocab]
    )
    gates = (qvec @ expr["weight"].T + expr["bias"]).sigmoid()
    logits[:, vi(expr["ids"])] += gates[owner] * (x @ expr["delta"].T)
    attention = prag["attention"]
    pg = (
        qvec @ (attention.T if attention.ndim == 2 else attention) + prag["offset"]
    ).sigmoid()
    if pg.ndim == 1:
        pg = pg[:, None]
    pdelta = (x @ prag["basis"]) @ prag["weight"].T + prag["bias"]
    logits[:, vi(prag["ids"])] += pg[owner] * pdelta.clamp(-10.0, 10.0)
    old = ((x @ som["basis"])[:, None, :] * physiology[owner, :, None]).flatten(
        1
    ) @ som["weight"].T
    padded = x.new_zeros((len(x), len(modified)))
    padded[:, torch.searchsorted(modified, som["ids"])] = old
    logits[:, vi(modified)] += padded.clamp(-9, 9)
    print(
        f"Normalizing {len(x)} physiological positions over {lex['vocabulary']} tokens",
        flush=True,
    )
    outside = fixed_partition(x, vocab, width, lex)
    norm = torch.logaddexp(outside, logits.logsumexp(1))
    original_p = (logits - norm[:, None]).exp()
    chosen = torch.tensor([r["chosen"] for r in data])
    # The recorded intervention difference changes sign between warmth and
    # distress, with only a weak projection at resting physiological levels.
    warm = torch.tensor([r["state"] == "warm" for r in data])
    pos, neg = (physiology[train & mask].mean(0) for mask in (warm, ~warm))
    common = F.normalize(pos + neg, dim=0)
    axis = pos - neg
    axis = F.normalize(axis - axis.dot(common) * common, dim=0)
    axes = torch.stack((axis, common)) if repair else axis[None, :]
    intervention = physiology @ axes.T
    _, _, basis = torch.pca_lowrank(
        F.normalize(x[train[owner]]), q=24, center=False, niter=3
    )
    basis = basis / (x[train[owner]] @ basis).square().mean(0).sqrt().clamp_min(0.1)
    z = ((x @ basis)[:, None, :] * intervention[owner, :, None]).flatten(1)
    w = torch.zeros(len(new_ids), z.shape[1], requires_grad=True)
    opt = torch.optim.AdamW([w], lr=0.018, weight_decay=0.02)
    offset = torch.searchsorted(modified, new_ids)
    selected = vi(modified)
    token_indices = vi(tokens)

    def averages(values):
        return torch.zeros(len(data)).index_add(0, owner, values) / lengths

    reference = averages(logits.gather(1, token_indices[:, None]).squeeze(1) - norm)
    ref_token_logp = logits.gather(1, token_indices[:, None]).squeeze(1) - norm
    ends = (tokens == 1) & chosen[owner]
    repeated = torch.zeros_like(tokens, dtype=torch.bool)
    start = 0
    for record, seq in zip(data, targets):
        if record.get("on_policy") and not record["chosen"]:
            grams = set()
            for j in range(2, len(seq)):
                gram = tuple(seq[j - 2 : j + 1].tolist())
                repeated[start + j] = gram in grams
                grams.add(gram)
        start += len(seq)
    pair_count = int((~retain).sum()) // 2

    def evaluate():
        proposed = padded.clone()
        proposed[:, offset] += z @ w.T
        delta = proposed.clamp(-9, 9) - padded.clamp(-9, 9)
        adjusted = logits.clone()
        adjusted[:, selected] += delta
        den = torch.logaddexp(outside, adjusted.logsumexp(1))
        token_logp = adjusted.gather(1, token_indices[:, None]).squeeze(1) - den
        score = averages(token_logp)
        delta_score = (score - reference)[: pair_count * 2].reshape(-1, 2)
        improves = delta_score[:, 0] - delta_score[:, 1]
        locality = den - norm - (original_p[:, selected] * delta).sum(1)
        return score, improves, locality, token_logp

    pair_train = train[: 2 * pair_count : 2]
    best = None
    for step in range(111):
        scores, gaps, kl, token_logp = evaluate()
        validation = gaps[~pair_train].mean()
        if repair:
            validation = (
                validation
                + 0.35 * (token_logp - ref_token_logp)[held[owner] & ends].mean()
            )
        validation = float(validation.detach())
        held_kl = float(kl[retain[owner]].mean().detach())
        if step % 5 == 0 and held_kl < 0.045 and (best is None or validation > best[0]):
            best = (validation, step, w.detach().clone(), held_kl)
        loss = (
            F.softplus(-4 * gaps[pair_train]).mean()
            - 0.18 * scores[train & chosen].mean()
            + 8 * kl[retain[owner]].mean()
            + 0.07 * w.square().mean()
        )
        if repair:
            loss = (
                loss
                - 0.45 * scores[train & chosen].mean()
                - 0.9 * token_logp[train[owner] & ends].mean()
            )
            if repeated.any():
                loss = (
                    loss
                    - 0.6
                    * torch.log1p(
                        -token_logp[repeated].exp().clamp(max=1 - 1e-5)
                    ).mean()
                )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w], 1.0)
        opt.step()
    if best is None or best[0] <= 0:
        raise ValueError("No held-out gain within the retention budget")
    with torch.no_grad():
        w.copy_(best[2])
        scores, gaps, _, token_logp = evaluate()
    old_rank = som["basis"].shape[1]
    new_rank = basis.shape[1]
    ww = torch.zeros(len(modified), len(AXES), old_rank + new_rank)
    ww[torch.searchsorted(modified, som["ids"]), :, :old_rank] = som["weight"].reshape(
        len(som["ids"]), len(AXES), old_rank
    )
    ww[offset, :, old_rank:] = torch.einsum(
        "ca,icr->iar", axes, best[2].reshape(len(new_ids), len(axes), new_rank)
    )
    fitted = dict(
        ids=modified,
        basis=torch.cat((som["basis"], basis), 1).contiguous(),
        weight=ww.flatten(1).contiguous(),
    )
    # Verify the tensors after folding the new rank into the native readout.
    # This exercises the same contraction and clamp that serving uses.
    with torch.no_grad():
        modulation = (x @ fitted["basis"])[:, None, :] * physiology[owner, :, None]
        exported = (modulation.flatten(1) @ fitted["weight"].T).clamp(-9.0, 9.0)
        expected = padded.clone()
        expected[:, offset] += z @ w.T
        export_error = float((exported - expected.clamp(-9.0, 9.0)).abs().max())
        if export_error > 3e-4:
            raise ValueError(
                f"Export changed the fitted physiological response by {export_error}"
            )
    results = [
        dict(
            question=r["question"],
            state=r["state"],
            split=r["split"],
            preferred=r["answer"],
            other=data[i + 1]["answer"],
            reference_margin=float(reference[i] - reference[i + 1]),
            trained_margin=float(scores[i] - scores[i + 1]),
            margin_gain=float(gaps[i // 2]),
        )
        for i, r in enumerate(data)
        if r["split"] != "retain" and r["chosen"]
    ]
    report = dict(
        base=parent.name,
        method="paired mean-token log-likelihood change, preferred cross-entropy, retention KL",
        human_labels=False,
        source="Authored synthetic preferences with recorded neural conditions",
        pairs=pair_count,
        positions=len(x),
        full_vocab=lex["vocabulary"],
        rank_added=new_rank,
        held_mean_margin_gain=float(gaps[~pair_train].mean()),
        retention_kl=best[3],
        step=best[1],
        export_max_abs_error=export_error,
        results=results,
    )
    if repair:
        report.update(
            learned_turn_end=True,
            on_policy_pairs=2,
            recurrent_negative_positions=int(repeated.sum()),
            held_eos_mean_logp_before=float(ref_token_logp[held[owner] & ends].mean()),
            held_eos_mean_logp_after=float(token_logp[held[owner] & ends].mean()),
        )
    with tempfile.TemporaryDirectory(dir=ART) as td:
        staged = Path(td) / "checkpoint"
        snapshot(parent, staged)
        dest = staged / cfg["somatic_weights"]
        dest.unlink()
        save_file(fitted, str(dest))
        report["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
        n = fitted["basis"].numel() + fitted["weight"].numel()
        cfg["parameters"] += n - cfg["somatic_parameters"]
        cfg["somatic_parameters"] = n
        write(staged / "config.json", cfg)
        write(staged / "openness-preference-fit.json", report)
        write(
            staged / "component-sources.json",
            dict(
                base=parent.name,
                edits={"somatic": {"file": dest.name, "sha256": report["sha256"]}},
            ),
        )
        staged.rename(destination)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument(
        "--turn-end",
        action="store_true",
        help="Fit the next native stage on observed repetitive development turns",
    )
    args = parser.parse_args()
    if args.turn_end:
        fit(repair=True)
    elif args.fit:
        fit()
    else:
        collect()
