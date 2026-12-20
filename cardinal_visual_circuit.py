"""Learned visual currents on Cardinal's existing graph. The sole image readout samples its rates."""

from functools import lru_cache
import io
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

SYNAPSES = (
    Path(__file__).resolve().parent
    / "artifacts/cardinal-world/visual-circuit/synapses.pt"
)
PULSE = 8
STEPS = 36


@lru_cache(maxsize=1)
def synapses():
    data = torch.load(SYNAPSES, map_location="cpu", weights_only=True)
    if data["version"] != 1:
        raise ValueError("Unknown visual synapse layout")
    return data


def pixels(measurement):
    """Absolute unit gain. A zero population is black, including when every rate is zero."""
    return np.rint(255 * np.clip(measurement, 0, 1)).astype(np.uint8)


def png_bytes(rgb, *, compression=6):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, "PNG", compress_level=compression)
    return stream.getvalue()


def integrate_currents(initial, currents, gains, impulses):
    """Replay the measured membrane-rate integration. Takes only physical simulator measurements."""
    state = np.asarray(initial, dtype=np.float64).copy()
    for current, gain, impulse in zip(currents, gains, impulses, strict=True):
        state += impulse
        state += float(gain) * (np.asarray(current, dtype=np.float64) - state)
    return state


def cue_activity(subject, data, cancelled=lambda: False):
    """Words reach associative parcels only. Longer notes use overlapping language windows."""
    from embodied_policy import features

    words = re.findall(r"\S+", subject)
    chunks = [" ".join(words[i : i + 32]) for i in range(0, len(words), 28)]
    scores = []
    for i in range(0, len(chunks), 24):
        if cancelled():
            return None
        encoded = F.normalize(features(chunks[i : i + 24]), dim=1)
        scores.append(encoded @ data["words"].T)
    similarities = torch.cat(scores)
    rank = 0.55 * similarities.max(0).values + 0.45 * similarities.mean(0)
    strongest = float(rank.max())
    # A weak semantic association gives less current even when it ranks first.
    strength = max(0.0, min(1.0, (strongest - 0.18) / 0.40))
    activation = strength * torch.exp(12 * (rank - rank.max()))
    values, indices = rank.topk(3)
    related = [
        dict(name=data["names"][j], similarity=round(float(v), 3))
        for j, v in zip(indices, values)
    ]
    return activation, related, strength


class VisualCircuit:
    """Bidirectionally coupled visual, association and patch populations.

    No private activation buffer advances this circuit. Every recurrent operand below is gathered
    anew from the composite graph's rates or spike traces. Network currents enter its normal integrator.
    """

    def __init__(self, graph, reserved=None, data=None):
        self.data = data if data is not None else synapses()
        d = self.data
        self.h, self.w = d["height"], d["width"]
        classes, modes, features = d["assemblies"].shape
        self.style_dim = d["variation"].shape[2]
        rng = torch.Generator().manual_seed(73421)
        excluded = graph.epg
        if reserved is not None:
            excluded = torch.cat((excluded, reserved.indices))
        fly = graph.inputs["vision"][0]
        fly = fly[~torch.isin(fly, excluded)]
        fly = fly[torch.randperm(len(fly), generator=rng)]
        cursor = 0

        def take(n):
            nonlocal cursor
            subset = fly[cursor : cursor + n]
            if len(subset) != n:
                raise ValueError("The graph has too few available visual neurons")
            cursor += n
            return subset

        def sheet(channels):
            # Assign an engineered retinal grid to anatomically located visual neurons.
            ids = take(channels * self.h * self.w)
            xyz = torch.from_numpy(graph.position[ids.numpy()].copy())
            columns = xyz[:, 0].argsort(stable=True).reshape(self.w, -1)
            order = columns.gather(
                1, xyz[columns, 2].argsort(dim=1, descending=True, stable=True)
            )
            return (
                ids[order]
                .reshape(self.w, self.h, channels)
                .permute(2, 1, 0)
                .contiguous()
            )

        self.rgb = sheet(3)
        self.patch = sheet(d["patch_in"].shape[0])
        self.features = take(features)
        self.assemblies = take(classes * modes).reshape(classes, modes)
        self.style = take(self.style_dim)
        cortex = torch.tensor(
            [
                graph.fly_count + i
                for i, (_, name) in enumerate(graph.labels)
                if name.startswith(("S1000 Vis", "S1000 DorsAttn", "S1000 Temp"))
            ]
        )
        cortex = cortex[~torch.isin(cortex, excluded)]
        if len(cortex) < classes:
            raise ValueError("Missing cortical association parcels")
        self.cortex = cortex[torch.linspace(0, len(cortex) - 1, classes).long()]
        self.fly_nodes = torch.cat(
            (
                self.rgb.flatten(),
                self.patch.flatten(),
                self.features,
                self.assemblies.flatten(),
                self.style,
            )
        )
        all_nodes = torch.arange(graph.size)
        other = all_nodes[
            ~torch.isin(all_nodes, torch.cat((self.fly_nodes, self.cortex, excluded)))
        ]
        self.background = other[
            torch.randperm(len(other), generator=rng)[: self.style_dim * 2 * 32]
        ].reshape(self.style_dim, 2, 32)
        self.receptor_map = self.rgb.permute(1, 2, 0).contiguous()
        self.rgb_location = torch.full((graph.size,), -1, dtype=torch.long)
        self.rgb_location[self.receptor_map.flatten()] = torch.arange(
            self.receptor_map.numel()
        )
        # Keep only synapses entering displayed cells. CSR rows are reordered into image order.
        ids = self.receptor_map.flatten()
        starts = graph.crow[ids].long()
        counts = graph.crow[ids + 1].long() - starts
        self.row_ptr = F.pad(counts.cumsum(0), (1, 0))
        edge = torch.arange(int(self.row_ptr[-1])) + torch.repeat_interleave(
            starts - self.row_ptr[:-1], counts
        )
        self.pre_nodes, self.edge_pre = torch.unique(
            graph.columns[edge].long(), sorted=True, return_inverse=True
        )
        self.edge_weight = graph.weights[edge]
        self.mode = "perception"
        self.step = 0
        self.cue = None
        self.eye = None
        self.recall = None
        self.eye_stamp = None
        self.previous_code = None
        self.transition = torch.zeros(features, features)
        self.pairs = 0
        self.last_source = "none"

    def readout_weights(self):
        return {
            name: self.data[name].numpy().copy()
            for name in ("mean", "basis", "scale", "patch_out", "patch_out_bias")
        }

    def save(self):
        return dict(version=1, transition=self.transition.clone(), pairs=self.pairs)

    def restore(self, saved):
        if (
            saved
            and saved.get("version") == 1
            and saved["transition"].shape == self.transition.shape
        ):
            self.transition.copy_(saved["transition"])
            self.pairs = int(saved["pairs"])

    def code(self, image):
        d = self.data
        return ((image.flatten() - d["mean"]) @ d["basis"].T / d["scale"]).clamp(-4, 4)

    def receive(self, session, scan):
        if not scan or self.eye_stamp == (session, scan["tick"]):
            return
        stamp = (session, scan["tick"])
        image = torch.from_numpy(
            np.frombuffer(scan["rgb"], dtype=np.uint8).copy()
        ).reshape(self.h, self.w, 3)
        image = image.permute(2, 0, 1).float() / 255
        z = self.code(image)
        # Update an online next-view projection only from actual consecutive retinal measurements.
        if (
            self.previous_code is not None
            and self.eye_stamp[0] == session
            and 0 < stamp[1] - self.eye_stamp[1] <= 40
        ):
            old = self.previous_code
            error = (z - old - self.transition @ old).clamp(-2, 2)
            self.transition += (
                0.065 * torch.outer(error, old) / (1.0 + old.square().sum())
            )
            self.pairs += 1
        self.eye_stamp, self.eye, self.previous_code = stamp, image, z

    def start(self, mode, cue=None):
        self.mode, self.step, self.cue = mode, 0, cue
        self.recall = (
            self.eye.clone() if mode == "recall" and self.eye is not None else None
        )

    def release(self):
        self.mode, self.cue, self.recall = "perception", None, None

    @staticmethod
    def conv(x, w, b):
        n = w.shape[-1] // 2
        return F.conv2d(F.pad(x[None], (n, n, n, n), mode="replicate"), w, b)[
            0
        ].sigmoid()

    @torch.no_grad()
    def inject(self, target, rates, spikes, seconds):
        if seconds <= 0:
            return
        d = self.data
        photograph = (
            self.eye
            if self.mode == "perception"
            else self.recall
            if self.mode == "recall" and self.step < PULSE
            else None
        )
        suggestion = self.cue if self.mode == "cue" and self.step < PULSE else None
        self.last_source = (
            "eye"
            if photograph is not None
            else "words"
            if suggestion is not None
            else "none"
        )
        self.optical_input = photograph
        image = rates[self.rgb]
        feature = (rates[self.features] - 0.5) * 8
        cortex = rates[self.cortex]
        assembly = rates[self.assemblies]
        code = self.code(image)
        distance = (d["assemblies"][:, :, :40] - code[:40]).square().mean(2)
        sensory_match = (-1.6 * distance.amin(1)).softmax(0)
        sensory_match = sensory_match / sensory_match.max().clamp_min(1.0e-6)
        competition = torch.exp(10 * (cortex - cortex.max()))
        if suggestion is not None:
            association = 0.95 * suggestion + 0.05 * sensory_match
        elif photograph is not None:
            association = sensory_match
        else:
            association = 0.88 * competition + 0.12 * sensory_match
        # Excitation with lateral inhibition selects a distributed mix of experience-dependent assemblies.
        score = (
            5 * cortex[:, None]
            - 1.50 * distance
            + 1.20 * assembly
            + 0.18 * spikes[self.assemblies]
        )
        assembly_drive = torch.exp(1.7 * (score - score.max())).clamp(0, 1)
        active = (assembly - assembly.max() + 0.24).clamp_min(0).square()
        active = active / active.sum().clamp_min(1.0e-8)
        style_input = (
            (rates[self.background] + 0.55 * spikes[self.background])
            .mean(-1)
            .diff(dim=1)
            .flatten()
        )
        style_input = torch.tanh(
            style_input / style_input.square().mean().sqrt().clamp_min(0.006)
        )
        style = (rates[self.style] - 0.5) * 2.8
        # Both terms are learned synapses into feature cells. Pixels have no connection from language.
        expected = torch.einsum("cm,cmf->f", active, d["assemblies"])
        selected = active.flatten().topk(min(24, active.numel())).indices
        mixture = active.flatten()[selected]
        variation = d["variation"].flatten(0, 1)[selected]
        expected += torch.einsum(
            "n,nsf,s->f", mixture / mixture.sum().clamp_min(1.0e-8), variation, style
        )
        if self.mode in ("autonomous", "recall") and self.pairs:
            expected += 0.28 * (self.transition @ feature).clamp(-1, 1)
        feedforward = 0.86 if photograph is not None else 0.19
        next_feature = torch.lerp(expected, code, feedforward)
        spatial_current = (
            (d["mean"] + (feature * d["scale"]) @ d["basis"])
            .reshape_as(image)
            .clamp(0, 1)
        )
        neighbors = self.conv(rates[self.patch], d["patch_out"], d["patch_out_bias"])
        retinal_current = 0.78 * spatial_current + 0.22 * neighbors
        if photograph is not None:
            retinal_current = torch.lerp(retinal_current, photograph, 0.95)

        def project(indices, current, gain=0.978):
            target[indices] = torch.lerp(
                target[indices].clamp(0, 1), current.clamp(0, 1), gain
            )

        project(self.cortex, association, 0.96)
        project(self.assemblies, assembly_drive)
        project(self.features, 0.5 + next_feature / 8)
        project(self.style, 0.5 + 0.46 * style_input)
        project(self.patch, self.conv(image, d["patch_in"], d["patch_in_bias"]))
        project(self.rgb, retinal_current)
        self.last_learned_current = 0.978 * retinal_current.permute(1, 2, 0)

    def observed(self):
        self.step += 1
        if self.step >= PULSE:
            self.cue, self.recall = None, None

    def sample(self, rates):
        return rates[self.receptor_map].numpy().copy()

    def record(self, rates, spikes, history, sources, ticks):
        # Keep an atomic whole-graph snapshot so an independent reader can reconstruct every PNG byte.
        return dict(
            rates=rates.numpy().copy(),
            spike_trace=spikes.numpy().copy(),
            rgb_indices=self.receptor_map.numpy().copy(),
            association_indices=self.cortex.numpy().copy(),
            feature_indices=self.features.numpy().copy(),
            frames=np.stack(history),
            input_sources=np.array(sources),
            ticks=np.array(ticks, dtype=np.int64),
        )

    def description(self, observed):
        # Quantify only information available from the displayed signal.
        split = self.h // 2
        top, bottom = observed[:split].mean((0, 1)), observed[split:].mean((0, 1))
        status = (
            "brighter above"
            if top.mean() - bottom.mean() > 0.06
            else "brighter below"
            if bottom.mean() - top.mean() > 0.06
            else "similar brightness above and below"
        )
        return f"A coarse colour field, {status}.", np.round(
            observed.mean((0, 1)) * 255
        ).astype(int).tolist()
