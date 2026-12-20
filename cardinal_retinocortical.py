"""A calibrated visual prosthesis on registered fly receptors, optic cells and human parcels.

Only downstream population recordings enter the inverse. The engineered spatial registration
and scanning order are part of the instrument, not an inferred human visual representation.
"""

import csv
import numpy as np
import torch
from torch.nn import functional as F


SIDE = 4
LANES = 4096
SCHEMA = 3


def bands():
    i = torch.arange(SIDE, dtype=torch.float32)
    matrix = torch.cos(np.pi / SIDE * i[:, None] * (i + 0.5)) * (2 / SIDE) ** 0.5
    matrix[0] /= 2**0.5
    return matrix


def frequency_field(rgb):
    """Local receptive fields with spatial-frequency and opponent-colour channels."""
    a = (
        torch.as_tensor(np.asarray(rgb).copy(), dtype=torch.float32).permute(2, 0, 1)
        / 255
    )
    r, g, b = a.unbind()
    lum = (r + 2 * g + b) / 4
    field = torch.stack((lum - 0.5, (r - b) / 2, (2 * g - r - b) / 4))
    h, w = lum.shape
    field = F.pad(field[None], (0, -w % SIDE, 0, -h % SIDE), mode="replicate")[0]
    blocks = field.unfold(1, SIDE, SIDE).unfold(2, SIDE, SIDE).contiguous()
    dct = bands()
    coef = (dct @ blocks @ dct.T) / 2
    return (coef.sign() * coef.abs().sqrt()).flatten()


def inverse_field(signal, height, width):
    h, w = (height + SIDE - 1) // SIDE, (width + SIDE - 1) // SIDE
    val = signal[: 3 * h * w * SIDE * SIDE].view(3, h, w, SIDE, SIDE)
    dct = bands()
    blocks = dct.T @ (2 * val.sign() * val.square()) @ dct
    field = blocks.permute(0, 1, 3, 2, 4).reshape(3, h * SIDE, w * SIDE)[
        :, :height, :width
    ]
    y, rb, g = field.unbind()
    rgb = torch.stack((y + 0.5 - g + rb, y + 0.5 + g, y + 0.5 - g - rb), dim=-1)
    return rgb.clamp(0, 1).mul(255).round().to(torch.uint8).numpy()


def readout_gain(visual, frontal):
    return 0.165 * (0.86 + 0.18 * visual.mean() + 0.18 * frontal.mean())


def native_edges(packet):
    return torch.sparse_csr_tensor(
        torch.as_tensor(packet["row"]),
        torch.as_tensor(packet["column"]),
        torch.as_tensor(packet["weight"]),
        size=(LANES, LANES),
    )


@torch.inference_mode()
def decode(packet):
    """Reconstruct from postsynaptic firing rates and concurrent cortical gain alone."""
    if int(packet["schema"]) != SCHEMA:
        raise ValueError("Unknown retinocortical recording")
    h, w = map(int, packet["shape"])
    if not (0 < min(h, w) and max(h, w) <= 2048):
        raise ValueError("Invalid recording geometry")
    y = (
        torch.as_tensor(packet["firing"].astype(np.int32)).float() / 65535
        - torch.as_tensor(packet["rest"]).float()
    ) / readout_gain(
        torch.as_tensor(packet["visual_before"]),
        torch.as_tensor(packet["frontal_before"]),
    )
    count = (3 * ((h + 3) // 4) * ((w + 3) // 4) * 16 + LANES - 1) // LANES
    if y.shape != (count, LANES):
        raise ValueError("Incomplete optic exposure")
    mat = native_edges(packet)
    # Each row is an independent exposure. Keep its seven inversion steps together so
    # a full-HD reconstruction does not stream several full frames through RAM per step.
    rows_per_batch = 64 if y.nbytes > 8 * 1024**2 else len(y)
    for samples in y.split(rows_per_batch):
        x = samples
        for _ in range(7):
            lateral = x.roll(1, 1).mul_(0.09)
            torch.sub(samples, lateral, out=lateral)
            native = torch.sparse.mm(mat, x.T).T
            x = lateral.sub_(native.mul_(0.06)).div_(0.85)
        samples.copy_(x)
    return inverse_field(y.flatten(), h, w)


class RetinocorticalPath:
    def __init__(self, graph, excluded):
        from cardinal_whole_brain import ASSETS

        blocked = set(torch.as_tensor(excluded).flatten().tolist())
        source = ASSETS.parent / "sources/flywire-annotations-v2.1.0.tsv"
        groups = {"retina": [], "optic": []}
        with source.open(encoding="utf8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                tag = (row["super_class"], row["cell_class"])
                key = (
                    "retina"
                    if tag == ("sensory", "visual")
                    else "optic"
                    if tag == ("optic", "LA>ME")
                    else None
                )
                if key:
                    groups[key].append(int(row["root_id"]))

        def register(roots):
            keys = np.asarray(roots, np.uint64)
            at = np.searchsorted(graph.roots, keys)
            ok = at < len(graph.roots)
            cells = at[ok][graph.roots[at[ok]] == keys[ok]]
            cells = np.array(sorted(set(cells.tolist()) - blocked), dtype=np.int64)
            if len(cells) < LANES:
                raise ValueError("Insufficient registered visual neurons")
            xyz = graph.position[cells]
            order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
            return torch.from_numpy(
                cells[order[np.linspace(0, len(cells) - 1, LANES, dtype=int)]].copy()
            )

        self.retina = register(groups["retina"])
        self.optic = register(groups["optic"])

        def region(names):
            return torch.tensor(
                [
                    graph.fly_count + i
                    for i, (_, name) in enumerate(graph.labels)
                    if name in names and graph.fly_count + i not in blocked
                ],
                dtype=torch.long,
            )

        self.visual = region(
            {
                "pericalcarine",
                "lingual",
                "cuneus",
                "lateraloccipital",
                "Calcarine",
                "Occipital_Mid",
                "Occipital_Sup",
            }
        )
        self.frontal = region(
            {
                "frontalpole",
                "rostralmiddlefrontal",
                "superiorfrontal",
                "Frontal_Sup_2",
                "Frontal_Mid_2",
            }
        )
        if not self.visual.numel() or not self.frontal.numel():
            raise ValueError("Missing visual or frontal registration")
        start = graph.crow[self.optic].long()
        count = graph.crow[self.optic + 1].long() - start
        ptr = F.pad(count.cumsum(0), (1, 0))
        edges = torch.arange(int(ptr[-1])) + (start - ptr[:-1]).repeat_interleave(count)
        lookup = torch.full((graph.size,), -1, dtype=torch.long)
        lookup[self.retina] = torch.arange(LANES)
        pre = lookup[graph.columns[edges].long()]
        valid = pre >= 0
        post = torch.arange(LANES).repeat_interleave(count)[valid]
        weights = graph.weights[edges][valid].clone()
        norm = torch.zeros(LANES).scatter_add_(0, post, weights.abs()).clamp_min(1.0e-8)
        self.static = dict(
            schema=np.int32(SCHEMA),
            retina_nodes=self.retina.numpy(),
            optic_nodes=self.optic.numpy(),
            visual_nodes=self.visual.numpy(),
            frontal_nodes=self.frontal.numpy(),
            row=F.pad(post.bincount(minlength=LANES).cumsum(0), (1, 0)).int().numpy(),
            column=pre[valid].int().numpy(),
            weight=(weights / norm[post]).numpy(),
        )
        self.synapses = native_edges(self.static)

    @torch.inference_mode()
    def expose(self, rgb, rates):
        h, w, c = rgb.shape
        if c != 3 or rgb.dtype != np.uint8 or max(h, w) > 2048:
            raise ValueError("Expected an RGB8 sensory exposure")
        fields = frequency_field(rgb)
        fields = F.pad(fields, (0, -len(fields) % LANES)).reshape(-1, LANES)
        before = rates[self.retina]
        rest = 0.35 + 0.12 * rates[self.optic]
        visual, frontal = rates[self.visual], rates[self.frontal]
        gain = readout_gain(visual, frontal)
        # The acquisition scans local spatial-frequency fields over the same registered cells.
        # Each optical sample is taken from the resident's global downstream population.
        release = 0.5 + 0.37 * fields
        recorded = []
        # Batch the immutable recurrent projection. Stimulation and measurement still use distinct cells.
        released = []
        for stimulation in release:
            rates[self.retina] = stimulation
            released.append((rates[self.retina] - 0.5) / 0.37)
        measured = torch.stack(released)
        current = (
            0.85 * measured
            + 0.09 * measured.roll(1, 1)
            + 0.06 * torch.sparse.mm(self.synapses, measured.T).T
        )
        for excitation in current:
            rates[self.optic] = rest + gain * excitation
            recorded.append(rates[self.optic])
        firing = torch.stack(recorded)
        # Preserve stimulus-specific tonic activity after the fast exposure; both regions participate in the next graph tick.
        energy = current.abs().mean(0)
        optic_before = (rest - 0.35) / 0.12
        rates[self.retina] = torch.lerp(before, release.mean(0), 0.045)
        rates[self.optic] = torch.lerp(optic_before, energy.clamp(0, 1), 0.07)
        pooled = F.adaptive_avg_pool1d(energy[None, None], len(visual)).flatten()
        rates[self.visual] = visual + 0.11 * (1 - visual) * pooled
        evidence = F.adaptive_avg_pool1d(
            (rates[self.visual] - visual)[None, None], len(frontal)
        ).flatten()
        rates[self.frontal] = frontal + 0.20 * (1 - frontal) * evidence
        packet = dict(
            self.static,
            shape=np.asarray([h, w], np.int32),
            rest=rest.numpy(),
            visual_before=visual.numpy(),
            frontal_before=frontal.numpy(),
            visual_after=rates[self.visual].numpy(),
            frontal_after=rates[self.frontal].numpy(),
            firing=firing.mul(65535).round().int().numpy().astype(np.uint16),
        )
        return packet
