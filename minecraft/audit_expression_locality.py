"""Replay cached public resident states against every text logit with no GPU or server calls."""

import argparse
import hashlib
import json
import numpy as np
import torch
from safetensors.torch import load_file
import train_expression_perspective_repair as e
import train_stateful_openness as social


@torch.inference_mode()
def audit(before, after):
    torch.set_num_threads(4)
    cfg = json.loads((before / "config.json").read_text())
    lex = json.loads((before / "lexical.json").read_text())
    width = sum(cfg["widths"])
    tokenizer = e.Tokenizer.load(before / "tokenizer.json")
    embedding = np.memmap(
        before / "embedding.q8", "u1", "r", shape=(lex["rows"], width // 32 * 34)
    )
    records = []
    for lines, answer, key in e.REPLAY:
        body = dict(
            model="Cardinal-M",
            messages=e.native.messages(lines),
            answer=answer,
            native_resident=True,
            resident_brain=e.STATES[key],
        )
        path = e.WORK / (
            hashlib.sha256(
                json.dumps(body, sort_keys=True).encode()
                + e.CAPTURE_SOURCE.name.encode()
            ).hexdigest()
            + ".npz"
        )
        with np.load(path) as blob:
            records.append(
                (
                    lines[-1],
                    e.STATES[key],
                    torch.from_numpy(blob["state"].copy()).float(),
                    torch.from_numpy(blob["tokens"].copy()).long(),
                    "seen",
                )
            )
    for lines, answer in e.native.NATIVE_REPLAY:
        h, t, _ = e.archived(lines, answer, e.DEFAULT)
        records.append((lines[-1], e.STATES[e.DEFAULT], h.float(), t, "seen"))
    # Independent of the fitted expression readout. Draw only from the public,
    # source-controlled somatic-training retention list and its matching cache.
    public = {q for q, _ in social.REPLAY}
    for r in json.loads((social.WORK / "lessons.json").read_text()):
        if r["split"] != "retain" or r["question"] not in public:
            continue
        payload = dict(
            model="Cardinal-M",
            native_resident=True,
            resident_brain=r["regulation"],
            messages=[dict(role="user", content=r["question"])],
            answer=r["answer"],
        )
        key = hashlib.sha256(
            json.dumps(payload).encode() + (social.BASE / "config.json").read_bytes()
        ).hexdigest()
        with np.load(social.WORK / (key + ".npz")) as blob:
            records.append(
                (
                    r["question"],
                    r["regulation"],
                    torch.from_numpy(blob["state"].copy()).float(),
                    torch.from_numpy(blob["tokens"].copy()).long(),
                    "held",
                )
            )
    queries = []
    for text, _, _, _, _ in records:
        group = embedding[tokenizer.encode(text.strip().casefold())[:192]].reshape(
            -1, width // 32, 34
        )
        weights = torch.from_numpy(
            (
                group[:, :, :2].copy().view("<f2").astype("f4")
                * group[:, :, 2:].view("i1")
            ).reshape(-1, width)
        )
        queries.append(e.utterance_embedding(weights))
    n = torch.tensor([len(row[3]) for row in records])
    owner = torch.repeat_interleave(torch.arange(len(records)), n)
    h = torch.cat([r[2] for r in records])
    t = torch.cat([r[3] for r in records])
    q = torch.stack(queries)[owner]
    som, pr = [
        load_file(str(before / cfg[k + "_weights"])) for k in ("somatic", "pragmatic")
    ]
    old, new = [load_file(str(p / cfg["expression_weights"])) for p in (before, after)]
    ids = torch.unique(torch.cat([som["ids"], pr["ids"], old["ids"], new["ids"], t]))
    outside, mx, winner = e.partition(h, ids, lex, width)
    raw = (
        h @ e.rows(before, ids.numpy(), width).T
        + torch.from_numpy(np.load(before / "lexical-bias.npy"))[ids]
    )
    reg = torch.tensor([[r[1][k] for k in cfg["somatic_channels"]] for r in records])
    reg = reg / reg.norm(dim=1, keepdim=True).clamp_min(1.0)
    raw[:, torch.searchsorted(ids, som["ids"])] += (
        (reg[owner, :, None] * (h @ som["basis"])[:, None, :]).flatten(1)
        @ som["weight"].T
    ).clamp(-9, 9)
    raw[:, torch.searchsorted(ids, pr["ids"])] += (
        q @ pr["attention"] + pr["offset"]
    ).sigmoid()[:, None] * ((h @ pr["basis"]) @ pr["weight"].T + pr["bias"]).clamp(
        -10, 10
    )

    def score(ex):
        result = raw.clone()
        result[:, torch.searchsorted(ids, ex["ids"])] += (
            q @ ex["weight"].T + ex["bias"]
        ).sigmoid() * (h @ ex["delta"].T)
        norm = torch.logaddexp(result.logsumexp(1), outside)
        vmax, at = result.max(1)
        return result, norm, torch.where(vmax >= mx, ids[at], winner)

    incumbent, z, base = score(old)
    candidate, zz, curr = score(new)
    plain_max, plain_idx = raw.max(1)
    plain = torch.where(plain_max >= mx, ids[plain_idx], winner)
    kl = (
        zz - z - ((incumbent - z[:, None]).exp() * (candidate - incumbent)).sum(1)
    ).clamp_min(0)
    off = n.cumsum(0) - n
    target = torch.searchsorted(ids, t)
    nllchange = zz - z - (candidate - incumbent).gather(1, target[:, None]).flatten()
    detailed = []
    for i, (topic, _, _, _, kind) in enumerate(records):
        m = owner == i
        j = off[i]
        detailed.append(
            dict(
                question=topic,
                split=kind,
                positions=int(n[i]),
                mean_kl=float(kl[m].mean()),
                peak_kl=float(kl[m].max()),
                nll_change=float(nllchange[m].mean()),
                different_tokens=int((curr[m] != base[m]).sum()),
                first_same=bool(curr[j] == base[j]),
                before_correct=int((base[m] == t[m]).sum()),
                after_correct=int((curr[m] == t[m]).sum()),
            )
        )
    out = dict(
        before=before.name,
        after=after.name,
        vocabulary=lex["vocabulary"],
        cases=detailed,
    )
    for kind in ("seen", "held"):
        select = torch.tensor([row[-1] == kind for row in records])
        mask = select[owner]
        out[kind] = dict(
            paths=int(select.sum()),
            positions=int(mask.sum()),
            changed_first=int((base[off[select]] != curr[off[select]]).sum()),
            changed_tokens=int((base[mask] != curr[mask]).sum()),
            mean_kl=float(kl[mask].mean()),
            peak_kl=float(kl[mask].max()),
            nll_change=float(nllchange[mask].mean()),
            before_correct=int((base[mask] == t[mask]).sum()),
            after_correct=int((curr[mask] == t[mask]).sum()),
            without_expression_correct=int((plain[mask] == t[mask]).sum()),
            incumbent_diff_from_no_expression=int((base[mask] != plain[mask]).sum()),
            candidate_diff_from_no_expression=int((curr[mask] != plain[mask]).sum()),
        )
    return out


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--before", default="cardinal-m-open-resident-r2")
    args.add_argument("--after", default="cardinal-m-open-resident-r3")
    args.add_argument("--output", default="r2-r3-public-locality.json")
    chosen = args.parse_args()
    result = audit(e.ART / chosen.before, e.ART / chosen.after)
    path = e.WORK / chosen.output
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
