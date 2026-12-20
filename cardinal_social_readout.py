"""Isolate the earlier identity-supervision update for Cardinal-M's casual-dialogue readout."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parent / "artifacts"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(folder, indices, width):
    lex = read(folder / "lexical.json")
    table = np.memmap(
        folder / "readout.q8",
        dtype="u1",
        mode="r",
        shape=(lex["rows"], width // 32 * 34),
    )
    blocks = table[indices].reshape(-1, width // 32, 34)
    scale = blocks[:, :, :2].copy().view("<f2").astype("f4")
    quant = blocks[:, :, 2:].view("i1")
    return torch.from_numpy((scale * quant).reshape(-1, width))


def capture(directory, split, modes):
    states = []
    labels = []
    for i, lesson in enumerate(read(directory / "lessons.json")):
        if lesson["split"] != split or lesson["mode"] not in modes:
            continue
        with np.load(directory / f"{i:03}.npz") as f:
            states.append(torch.from_numpy(f["state"].copy()).float())
            labels.extend(map(int, f["tokens"]))
    return torch.cat(states), torch.tensor(labels)


def build():
    original, edited, resident = (
        ROOT / name for name in ("cardinal-d", "cardinal-m", "cardinal-m-resident")
    )
    identity = ROOT / "cardinal-rebuild/m-fit"
    scenes = ROOT / "cardinal-minecraft/voice-fit"
    lineage = read(resident / "variant-fit.json")
    fit = read(edited / "grounding-fit.json")
    if lineage["previous_m_readout"] != fit["readout_sha256"]:
        raise ValueError("Unexpected identity-fit lineage")
    configs = [read(p / "config.json") for p in (original, edited, resident)]
    for k in ("blocks_sha256", "widths", "readout_energy", "parameters"):
        if any(c[k] != configs[0][k] for c in configs[1:]):
            raise ValueError("Mismatched fused representation")
    width = sum(configs[-1]["widths"])
    _, targets = capture(identity, "train", {"known", "unknown"})
    ids = targets.unique(sorted=True)
    if len(ids) != fit["changed_output_rows"]:
        raise ValueError("The supervised rows disagree with the saved fit")
    before = rows(original, ids.numpy(), width)
    after = rows(edited, ids.numpy(), width)
    delta = (before - after).contiguous()
    path = resident / "social-readout.safetensors"
    temp = path.with_suffix(".tmp")
    save_file(
        {"ids": ids, "delta": delta},
        str(temp),
        metadata={
            "method": "subtract_identity_fit_from_resident_logits",
            "source": fit["readout_sha256"],
        },
    )
    temp.replace(path)
    data = {
        name: capture(directory, "validation", modes)
        for name, directory, modes in (
            ("heldout_scenes", scenes, {"scene"}),
            ("identity_targets_if_gate_enabled", identity, {"unknown"}),
            ("heldout_general", identity, {"replay"}),
        )
    }
    vocabulary = torch.unique(
        torch.cat([ids, *[y for x, y in data.values()]]), sorted=True
    )
    weight = rows(resident, vocabulary.numpy(), width)
    bias = torch.from_numpy(np.load(resident / "lexical-bias.npy"))[vocabulary]
    positions = torch.searchsorted(vocabulary, ids)
    results = {}
    for name, (x, y) in data.items():
        logits = x @ weight.T + bias
        revised = logits.clone()
        revised[:, positions] += x @ delta.T
        labels = torch.searchsorted(vocabulary, y)
        results[name] = dict(
            targets=len(y),
            before=float(torch.nn.functional.cross_entropy(logits, labels)),
            after=float(torch.nn.functional.cross_entropy(revised, labels)),
        )
    report = dict(
        edited_rows=len(ids),
        width=width,
        bytes=path.stat().st_size,
        delta_norm=float(delta.norm()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_identity_fit=fit["readout_sha256"],
        fused_resident_readout=lineage["m_readout"],
        reference_before_identity_fit=lineage["d_readout"],
        conditional_vocabulary=len(vocabulary),
        conditional_cross_entropy=results,
        formula="W_resident + W_before_identity_fit - W_after_identity_fit",
        scope="only casual social turns",
        transcript_used_for_computing_delta=False,
    )
    result = ROOT / "cardinal-minecraft/social-readout.json"
    result.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    build()
