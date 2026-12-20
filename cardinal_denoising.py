"""Plastic visual populations. Pixels enter only during supervision or deliberate optical recall."""

from pathlib import Path
import csv

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FOLDER = Path(__file__).resolve().parent / "artifacts/cardinal-world/visual-circuit"
CHECKPOINT = FOLDER / "neural-denoising.pt"
ROOM_CHECKPOINT = FOLDER / "next-view.pt"
SIDE, CHANNELS, PATCH, GROUPS, CORTEX = 8, 96, 4, 8, 64
LATENT = 3 * PATCH**2
SIGMAS = (5.0, 2.7, 1.55, 0.91, 0.54, 0.31, 0.17, 0.08, 0.035, 0.0)


def layout(graph, reserved):
    """Stable retinotopic approximation. Preserve all signed contacts within selected visual cells."""
    excluded = (
        graph.epg if reserved is None else torch.cat((graph.epg, reserved.indices))
    )
    annotations = FOLDER.parent / "connectomes/sources/flywire-annotations-v2.1.0.tsv"
    hemispheres = {"left": [], "right": []}
    with annotations.open(encoding="utf8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["super_class"] == "optic" and row["side"] in hemispheres:
                hemispheres[row["side"]].append(int(row["root_id"]))
    patches = []
    for roots in hemispheres.values():
        keys = np.asarray(roots, dtype=np.uint64)
        at = np.searchsorted(graph.roots, keys)
        matched = at < len(graph.roots)
        at = at[matched]
        keys = keys[matched]
        cells = torch.from_numpy(at[graph.roots[at] == keys].copy()).long()
        cells = cells[~torch.isin(cells, excluded)].sort().values
        xyz = torch.from_numpy(graph.position[cells.numpy()].copy())
        radius = (
            ((xyz - xyz.median(0).values) / xyz.std(0).clamp_min(0.01)).square().sum(1)
        )
        patches.append(
            cells[radius.argsort(stable=True)[: CHANNELS * SIDE * SIDE // 2]]
        )
    fly = torch.cat(patches)
    xyz = torch.from_numpy(graph.position[fly.numpy()].copy())
    columns = xyz[:, 0].argsort(stable=True).reshape(SIDE, -1)
    order = columns.gather(1, xyz[columns, 2].argsort(1, descending=True))
    ids = fly[order.reshape(SIDE, SIDE, CHANNELS).permute(2, 1, 0)].contiguous()
    association = torch.tensor(
        [
            graph.fly_count + i
            for i, (_, n) in enumerate(graph.labels)
            if n.startswith(("S1000 Vis", "S1000 DorsAttn", "S1000 Temp"))
        ]
    )
    association = association[~torch.isin(association, excluded)]
    cortex = association[torch.linspace(0, len(association) - 1, CORTEX).long()]
    if ids.numel() != CHANNELS * SIDE * SIDE or len(cortex.unique()) != CORTEX:
        raise ValueError("Incomplete visual population")
    rows = ids.flatten()
    start = graph.crow[rows].long()
    count = graph.crow[rows + 1].long() - start
    ptr = F.pad(count.cumsum(0), (1, 0))
    edges = torch.arange(ptr[-1]) + (start - ptr[:-1]).repeat_interleave(count)
    lookup = torch.full((graph.size,), -1)
    lookup[rows] = torch.arange(len(rows))
    pre = lookup[graph.columns[edges].long()]
    within = pre >= 0
    post = torch.arange(len(rows)).repeat_interleave(count)[within]
    return dict(
        ids=ids,
        cortex=cortex,
        post=post,
        pre=pre[within],
        weight=graph.weights[edges[within]],
        atlas_version=graph.meta["version"],
    )


def population_matrix(wiring, permutation=None):
    """Sum the registered signed inputs in each source/destination population."""
    n = SIDE * SIDE

    def group(ids):
        return (ids // n // (CHANNELS // GROUPS)) * n + ids % n

    pre = wiring["pre"]
    if permutation is not None:
        pre = permutation[pre]
    index = group(wiring["post"]) * (n * GROUPS) + group(pre)
    weight = wiring["weight"]
    size = (n * GROUPS) ** 2
    matrix = torch.bincount(index, weights=weight, minlength=size).reshape(
        n * GROUPS, -1
    )
    mass = (
        torch.bincount(index, weights=weight.abs(), minlength=size)
        .reshape_as(matrix)
        .sum(1)
    )
    return matrix / mass.clamp_min(1e-8)[:, None]


def compact_rates(signal):
    return 0.5 + 0.49 * signal / (1 + signal.abs())


def unpack_rates(rates):
    unit = ((rates - 0.5) / 0.49).clamp(-0.985, 0.985)
    return unit / (1 - unit.abs())


class OpticCode(nn.Module):
    """One learned, invertible linear electrode calibration per 4x4 patch. No image synthesis."""

    def __init__(self):
        super().__init__()
        self.register_buffer("axes", torch.eye(LATENT))
        self.register_buffer("centre", torch.zeros(LATENT))
        self.register_buffer("scale", torch.ones(LATENT))

    @torch.no_grad()
    def calibrate(self, images):
        patches = (
            F.pixel_unshuffle(images.float() / 127.5 - 1, PATCH)
            .permute(0, 2, 3, 1)
            .reshape(-1, LATENT)
        )
        self.centre.copy_(patches.mean(0))
        x = patches - self.centre
        values, axes = torch.linalg.eigh(x.T @ x / len(x))
        self.axes.copy_(axes.T.flip(0))
        self.scale.copy_(values.flip(0).clamp_min(0.055).sqrt())

    def encode(self, images):
        patch = (
            F.pixel_unshuffle(images * 2 - 1, PATCH) - self.centre[None, :, None, None]
        )
        return F.conv2d(patch, (self.axes / self.scale[:, None])[:, :, None, None])

    def decode(self, z):
        basis = (self.axes.T * self.scale)[:, :, None, None]
        return (
            (F.pixel_shuffle(F.conv2d(z, basis, self.centre), PATCH) + 1) * 0.5
        ).clamp(0, 1)


class VisualNeurons(nn.Module):
    """Repeated synaptic integration on registered cells. The same operators learn and run live."""

    def __init__(self, matrix):
        super().__init__()
        self.register_buffer("contacts", matrix)
        self.code = OpticCode()
        self.associate = nn.Linear(384, CORTEX, bias=False)
        self.soma = nn.Parameter(torch.zeros(CHANNELS, SIDE, SIDE))
        self.release = nn.Parameter(torch.zeros(CHANNELS, SIDE, SIDE))
        self.anatomical = nn.Parameter(torch.full((CHANNELS, 1, 1), 0.6))
        self.long_range = nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1)
        self.local = nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1)
        self.gate = nn.GroupNorm(8, CHANNELS)
        self.time = nn.Sequential(
            nn.Linear(12, CHANNELS), nn.SiLU(), nn.Linear(CHANNELS, CHANNELS)
        )
        self.cortical = nn.Linear(CORTEX, CHANNELS, bias=False)
        self.optical_noise = nn.Parameter(torch.zeros(CHANNELS))
        self.afferent = nn.Conv2d(LATENT, CHANNELS, 1)
        self.efferent = nn.Conv2d(CHANNELS, LATENT, 1)

    def association(self, words):
        return torch.tanh(self.associate(words) * 8)

    def atlas(self, h):
        n = len(h)
        pooled = (
            (h * self.release.exp().clamp(max=4))
            .reshape(n, GROUPS, CHANNELS // GROUPS, SIDE, SIDE)
            .mean(2)
        )
        current = (pooled.flatten(1) @ self.contacts.T).reshape(n, GROUPS, SIDE, SIDE)
        return current.repeat_interleave(CHANNELS // GROUPS, 1) * self.anatomical

    def clean(self, z, sigma, cortex, external=None, *, optical=False):
        s = sigma.reshape(-1, 1, 1, 1)
        scaled = z * torch.rsqrt(1 + s.square())
        phase = sigma.reshape(-1, 1).clamp_min(0.001).log() * z.new_tensor(
            [0.5, 1, 2, 4, 8, 16]
        )
        modulation = self.time(
            torch.cat((phase.sin(), phase.cos()), 1)
        ) + self.cortical(cortex)
        if optical:
            modulation = modulation + self.optical_noise
        afferent = self.afferent(scaled) + modulation[:, :, None, None]
        if external is not None:
            afferent = afferent + external
        h = afferent
        for _ in range(3):
            broad = F.interpolate(
                self.long_range(F.avg_pool2d(h, 2)), size=(SIDE, SIDE), mode="nearest"
            )
            h = F.silu(
                self.gate(self.local(h) + broad + self.atlas(h) + afferent) + self.soma
            )
        estimate = z / (1 + s.square()) + self.efferent(h) * (
            s * torch.rsqrt(1 + s.square())
        )
        return estimate, h

    def advance(self, z, sigma, following, cortex, external=None, *, guidance=1.0):
        if guidance == 1.0:
            estimate, h = self.clean(z, sigma, cortex, external)
        else:
            doubled = external.repeat(2, 1, 1, 1) if external is not None else None
            estimates, fields = self.clean(
                z.repeat(2, 1, 1, 1),
                sigma.repeat(2),
                torch.cat((torch.zeros_like(cortex), cortex)),
                doubled,
            )
            plain, conditioned = estimates.chunk(2)
            estimate = plain + guidance * (conditioned - plain)
            h = fields.chunk(2)[1]
        ratio = following / sigma.reshape(-1, 1, 1, 1)
        return (estimate + (z - estimate) * ratio).clamp(-24, 24), h


def language_signal(text):
    from embodied_policy import features

    words = text.split()
    if not words:
        raise ValueError("A visual cue needs at least one word.")
    parts = [" ".join(words[i : i + 32]) for i in range(0, len(words), 28)]
    vectors = torch.cat([features(parts[i : i + 24]) for i in range(0, len(parts), 24)])
    return F.normalize(F.normalize(vectors, dim=1).mean(0), dim=0)
