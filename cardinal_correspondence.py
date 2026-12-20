"""Fit and validate equal-amplitude fusion in matched hidden-state coordinates."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


def standardized(x):
    scale = x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return x / scale, scale


def fit(q, g, components=256, matched=192):
    """Truncated CCA with a PCA whitening step fitted on training examples only."""
    basis = []
    encoded = []
    for x in (q, g):
        x, _ = standardized(x)
        mean = x.mean(0)
        x = x - mean
        rank = min(components, x.shape[0] - 2, x.shape[1])
        _, s, v = torch.pca_lowrank(x, q=rank, center=False, niter=3)
        std = (s / math.sqrt(len(x) - 1)).clamp_min(1e-4)
        basis.append((mean, v, std))
        encoded.append((x @ v) / std)
    cross = encoded[0].T @ encoded[1] / (len(q) - 1)
    u, correlations, vh = torch.linalg.svd(cross, full_matrices=False)
    rank = min(len(correlations), matched)
    result = {"rho": correlations[:rank].clamp(0, 1)}
    for name, (mean, v, std), rot in zip(("q", "g"), basis, (u, vh.T), strict=True):
        rot = rot[:, :rank]
        result[name + "m"] = mean
        result[name + "a"] = (v / std) @ rot
        result[name + "s"] = (rot.T * std) @ v.T
    return result


def constructive(a, b):
    """Keep the positive difference of symmetric and antisymmetric port energies."""
    return torch.sign(a + b) * (a * b).clamp_min(0).sqrt()


def couple(q, g, maps, *, reverse=False, cancel=False):
    values, scales, encoded = [], [], []
    for name, x in (("q", q), ("g", g)):
        value, scale = standardized(x)
        values.append(value)
        scales.append(scale)
        encoded.append((value - maps[name + "m"]) @ maps[name + "a"])
    # The symmetric Hadamard port, variance-normalized by the training cross product.
    # The antisymmetric matched component is discarded at this boundary.
    a, b = encoded
    if reverse:
        b = -b
    common = (a + b) * torch.rsqrt(2 * (1 + maps["rho"]))
    if cancel:
        common = constructive(a, b)
    return tuple(
        (value + (common - old) @ maps[name + "s"]) * scale
        for name, value, old, scale in zip(
            ("q", "g"), values, encoded, scales, strict=True
        )
    )


def metrics(q, g, maps):
    values = []
    energy = []
    for name, x in (("q", q), ("g", g)):
        x, _ = standardized(x)
        x -= maps[name + "m"]
        z = x @ maps[name + "a"]
        values.append(z)
        energy.append(float((z @ maps[name + "s"]).square().sum() / x.square().sum()))
    a, b = [v - v.mean(0) for v in values]
    corr = (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-8)
    new = couple(q, g, maps)
    return {
        "median_pair_correlation": float(corr.median()),
        "mean_pair_correlation": float(corr.mean()),
        "rank": len(corr),
        "subspace_energy_fraction": energy,
        "relative_residual_change": [
            float((y - x).norm() / x.norm()) for x, y in zip((q, g), new)
        ],
    }


def layers(folder, index):
    pairs = sorted((folder / "qwen").glob("*.npz"))
    data = {"train": [[], []], "validation": [[], []]}
    for path in pairs:
        with np.load(path) as q, np.load(folder / "gemma" / path.name) as g:
            if str(q["digest"]) != str(g["digest"]) or not np.array_equal(
                q["content_index"], g["content_index"]
            ):
                raise ValueError("Mismatched activation rows")
            for target, src in zip(data[str(q["split"])], (q, g)):
                target.append(src[str(index)])
    return {
        split: [
            torch.from_numpy(np.concatenate(rows)).float().to("cuda") for rows in values
        ]
        for split, values in data.items()
    }


def run(folder):
    torch.manual_seed(16011)
    weights, report = {}, {}
    for index in range(8):
        data = layers(folder, index)
        maps = fit(*data["train"])
        report[str(index)] = {
            "train_rows": len(data["train"][0]),
            "validation_rows": len(data["validation"][0]),
            "validation": metrics(*data["validation"], maps),
        }
        print(index, report[str(index)], flush=True)
        weights.update(
            {f"stage.{index}.{name}": x.cpu().contiguous() for name, x in maps.items()}
        )
    save_file(weights, str(folder / "correspondence.safetensors"))
    (folder / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder", type=Path, default=Path("artifacts/cardinal-rebuild/alignment")
    )
    args = parser.parse_args()
    with torch.inference_mode():
        run(args.folder)
