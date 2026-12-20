"""Measure which learned readout changed the first branching token of a real conversation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import train_expression_perspective_repair as speech
from balanced_tokenizer import Tokenizer
from cardinal_model import utterance_embedding
from cardinal_social_readout import rows


def attribute(comparison, case_id, destination):
    report = json.loads(comparison.read_text(encoding="utf8"))
    case = next(case for case in report["cases"] if case["case"] == case_id)
    base, changed = [report[key] for key in ("baseline", "candidate")]
    turns = [text for _, text in case["turns"]]
    state = report["settings"]["brain"]
    if state != speech.STATES[speech.DEFAULT] or base != speech.CAPTURE_SOURCE.name:
        raise ValueError(
            "The comparison must have the same physiological state and recurrence as the capture"
        )
    answers = [case["results"][name]["reply"] for name in (base, changed)]
    captures = [speech.capture(turns, answer, speech.DEFAULT) for answer in answers]
    a, b = [c[1] for c in captures]
    fork = next(i for i, (left, right) in enumerate(zip(a, b)) if left != right)
    hidden = captures[0][0][fork].float()
    second = captures[1][0][fork].float()
    # The CUDA prefill kernel can round differently with different padded sequence lengths.
    torch.testing.assert_close(hidden, second, rtol=0, atol=0.0004)
    tokens = torch.stack([a[fork], b[fork]])
    source = speech.ART / base
    config = json.loads((source / "config.json").read_text())
    width = sum(config["widths"])
    lex = json.loads((source / "lexical.json").read_text())
    tokenizer = Tokenizer.load(source / "tokenizer.json")
    words = tokenizer.encode(turns[-1].strip().casefold())[:192]
    table = np.memmap(
        source / "embedding.q8",
        dtype="u1",
        mode="r",
        shape=(lex["rows"], width // 32 * 34),
    )
    group = table[words].reshape(-1, width // 32, 34)
    decoded = group[:, :, :2].copy().view("<f2").astype("f4") * group[:, :, 2:].view(
        "i1"
    )
    query = utterance_embedding(torch.from_numpy(decoded.reshape(-1, width)))
    key = torch.tensor([state[c] for c in config["somatic_channels"]])
    key = key / key.norm().clamp_min(1.0)
    branch_states = torch.stack([hidden, second])
    raw = (
        branch_states @ rows(source, tokens.numpy(), width).T
        + torch.from_numpy(np.load(source / "lexical-bias.npy"))[tokens]
    )
    models = {}
    for name in (base, changed):
        root = speech.ART / name
        for file in (
            "readout.q8",
            "embedding.q8",
            "blocks.bin",
            "experience.safetensors",
            "experience-routing.json",
        ):
            if not (source / file).samefile(root / file):
                raise ValueError(f"Recurrence or base vocabulary differs at {file}")
        cfg = json.loads((root / "config.json").read_text())

        def tensors(part):
            return load_file(str(root / cfg[part + "_weights"]))

        exp, som, prag = [tensors(k) for k in ("expression", "somatic", "pragmatic")]
        gates = (query @ exp["weight"].T + exp["bias"]).sigmoid().item()
        pg = (query @ prag["attention"] + prag["offset"]).sigmoid().item()

        def selected(ids, values):
            return torch.stack(
                [values[:, ids == token].sum(1) for token in tokens], dim=1
            )

        somatic_features = (
            (branch_states @ som["basis"])[:, None, :] * key[None, :, None]
        ).flatten(1)
        contributions = dict(
            base=raw,
            expression=selected(exp["ids"], gates * (branch_states @ exp["delta"].T)),
            somatic=selected(
                som["ids"], (somatic_features @ som["weight"].T).clamp(-9, 9)
            ),
            pragmatic=selected(
                prag["ids"],
                pg
                * (
                    (branch_states @ prag["basis"]) @ prag["weight"].T + prag["bias"]
                ).clamp(-10, 10),
            ),
        )
        scores = {k: float(v[0, 0] - v[0, 1]) for k, v in contributions.items()}
        second_total = sum(float(v[1, 0] - v[1, 1]) for v in contributions.values())
        models[name] = dict(
            expression_gate=gates,
            token_score_margins=scores,
            total=sum(scores.values()),
            alternative_capture_total=second_total,
        )
    result = dict(
        case=case_id,
        question=turns[-1],
        actual_replies=answers,
        first_divergence=fork,
        max_prefix_state_difference=float((hidden - second).abs().max()),
        tokens=tokens.tolist(),
        strings=[tokenizer.decode([int(t)]) for t in tokens],
        models=models,
        interpretation="Logit of incumbent continuation minus candidate continuation at their first divergence",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("comparison", type=Path)
    cli.add_argument("case")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    attribute(args.comparison, args.case, args.output)
