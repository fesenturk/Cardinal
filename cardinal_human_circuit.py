"""H01 temporal cortex with explicitly engineered sensory and regional projections."""

import csv
from functools import lru_cache
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cardinal_spiking import PopulationSpikes


SOURCE = (
    Path(__file__).resolve().parent
    / "artifacts/cardinal-world/connectomes/sources/h01-somas-c3"
)
CHANNELS = (
    "vision",
    "hearing",
    "touch",
    "stride",
    "fast_injury",
    "soreness",
    "warmth",
    "unease",
    "curiosity",
    "startle",
    "reward",
    "loss",
    "aversion",
)
HASHES = {
    "edges.npz": "d685966d1818b32c89f6bd53c0a56a39c4e046899935c9318b250525d2cbd572",
    "metadata.npz": "ce26bffbb2107bb4c6805d0f52a313d59a6b6b52452807907ef3d9f260e87743",
    "somas-official.csv": "cc38c8670bbeb3d61f58af44a529392111a59196ca0b9e0f74849b0afe1ffaff",
}


@lru_cache(maxsize=1)
def anatomy():
    for name, expected in HASHES.items():
        with (SOURCE / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("H01 source checksum failed for " + name)
    with (SOURCE / "somas-official.csv").open(encoding="utf8", newline="") as stream:
        official = {
            tuple(int(row[k]) for k in ("x", "y", "z")): row
            for row in csv.DictReader(stream)
        }
    with np.load(SOURCE / "metadata.npz", allow_pickle=False) as meta:
        ids, xyz, layers, types = (
            meta[k] for k in ("segment_ids", "positions", "layers", "cell_types")
        )
        exc, inh = meta["is_excitatory"], meta["is_inhibitory"]
    for segment, coord, celltype in zip(ids, xyz, types, strict=True):
        row = official[tuple(coord)]
        if (
            str(segment) not in (row["c3_rep_manual"], row["c3_rep_strict"])
            or row["celltype"] != celltype
        ):
            raise ValueError(
                "H01 edge register does not match the official cell bodies"
            )
    with np.load(SOURCE / "edges.npz", allow_pickle=False) as data:
        raw = data["edges"]
    pre, post = raw[:, 0].astype(np.int64), raw[:, 1].astype(np.int64)
    n = len(ids)
    if pre.min() < 0 or post.min() < 0 or max(pre.max(), post.max()) >= n:
        raise ValueError("H01 synapse index out of range")
    # An agglomerated segment containing multiple somas cannot identify an endpoint.
    _, index, count = np.unique(ids, return_inverse=True, return_counts=True)
    keep = (count[index[pre]] == 1) & (count[index[post]] == 1)
    pre, post = pre[keep], post[keep]
    pairs, multiplicity = np.unique(post * n + pre, return_counts=True)
    dst, src = pairs // n, pairs % n
    # Effective gains are model parameters. Unclassified cells carry weak unsigned drive.
    polarity = np.where(inh, -1.0, np.where(exc, 1.0, 0.25))
    weight = (
        multiplicity
        * polarity[src]
        / np.maximum(1, np.bincount(post, minlength=n)[dst])
    )
    indptr = np.r_[0, np.cumsum(np.bincount(dst, minlength=n))].astype("int32")
    matrix = torch.sparse_csr_tensor(
        torch.from_numpy(indptr),
        torch.from_numpy(src.astype("int32")),
        torch.from_numpy(weight.astype("float32")),
        size=(n, n),
    )
    # The specimen's position and layers define disjoint input/readout populations.
    # Game-channel identity, gain and the cross-species projections are engineered.
    sector = np.empty(n, dtype=np.int64)
    for layer in np.unique(layers):
        cells = np.flatnonzero(layers == layer)
        ordered = cells[np.argsort(xyz[cells, 0], kind="stable")]
        sector[ordered] = np.arange(len(ordered)) * len(CHANNELS) // len(ordered)
    superficial = np.isin(layers, ("Layer 2", "Layer 3", "Layer 4"))
    deep = np.isin(layers, ("Layer 5", "Layer 6"))
    readout = torch.from_numpy(
        (np.arange(len(CHANNELS))[:, None] == sector) * deep
    ).float()
    if not torch.all(readout.sum(1) > 0):
        raise ValueError("Missing H01 cortical output population")
    readout /= readout.sum(1, keepdim=True)
    return dict(
        matrix=matrix,
        sector=torch.from_numpy(sector),
        incoming=torch.from_numpy(superficial).float(),
        readout=readout,
        neurons=n,
        connected=int(len(np.unique(np.r_[pre, post]))),
        contacts=len(pre),
        pairs=len(pairs),
        ambiguous_excluded=int((~keep).sum()),
    )


class HumanCorticalCircuit(nn.Module):
    def __init__(self, graph):
        super().__init__()
        self.data = anatomy()
        n = self.data["neurons"]
        self.register_buffer("rates", torch.zeros(n))
        self.spikes = PopulationSpikes(n, 0)
        self.register_buffer("output", torch.zeros(len(CHANNELS)))
        self.input_fly = [graph.inputs[name][0] for name in CHANNELS]
        self.input_atlas = [graph.inputs[name][1] for name in CHANNELS]
        self.temporal = (
            graph.region("superiortemporal", "middletemporal", "inferiortemporal")
            + graph.fly_count
        )
        self.frontal = (
            graph.region(
                "rostralmiddlefrontal", "caudalmiddlefrontal", "lateralorbitofrontal"
            )
            + graph.fly_count
        )
        self.backward = torch.cat([*self.input_fly, *self.input_atlas])
        self.backward_channel = torch.repeat_interleave(
            torch.arange(len(CHANNELS)).repeat(2),
            torch.tensor(
                [len(indices) for indices in (*self.input_fly, *self.input_atlas)]
            ),
        )

    @torch.no_grad()
    def advance(self, previous, current, seconds):
        if seconds <= 0:
            return
        d = self.data
        incoming = torch.stack(
            [
                (0.5 * previous[f].mean() + 0.5 * previous[h].mean())
                for f, h in zip(self.input_fly, self.input_atlas)
            ]
        )
        association = 0.5 * (
            previous[self.temporal].mean() + previous[self.frontal].mean()
        )
        self.spikes.advance(self.rates, seconds)
        local = torch.mv(d["matrix"], self.spikes.transmission(self.rates))
        target = (
            0.72 * local
            + 0.94 * incoming[d["sector"]] * d["incoming"]
            + 0.18 * association
        ).clamp(0, 1)
        self.rates.lerp_(target, -math.expm1(-seconds / 0.22))
        self.output.copy_(d["readout"] @ self.rates)
        current.index_add_(0, self.backward, 0.19 * self.output[self.backward_channel])
        current[self.temporal] += 0.20 * self.output.mean()
        current[self.frontal] += 0.15 * self.output.max()

    def report(self):
        return dict(
            neurons=self.data["neurons"],
            connected_neurons=self.data["connected"],
            contacts=self.data["contacts"],
            pairs=self.data["pairs"],
            ambiguous_excluded=self.data["ambiguous_excluded"],
            firing=int(self.spikes.events.count_nonzero()),
            total_spikes=int(self.spikes.totals[1]),
            outputs=dict(zip(CHANNELS, self.output.tolist())),
            source="H01 temporal-cortex sample",
        )
