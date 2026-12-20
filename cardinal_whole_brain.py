"""Immutable anatomy shared between independent resident instances."""

from functools import cached_property, lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

ASSETS = (
    Path(__file__).resolve().parent
    / "artifacts/cardinal-world/connectomes/fafb-v783-human-multiscale-v2"
)


class WholeBrainGraph:
    def __init__(self):
        self.meta = json.loads((ASSETS / "manifest.json").read_text(encoding="utf8"))
        if self.meta["version"] != "fafb-v783-human-multiscale-v2":
            raise ValueError("Unsupported whole-brain atlas")
        for name, checksum in self.meta["files"].items():
            with (ASSETS / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                    raise ValueError("Whole-brain asset checksum failed for " + name)
        self.roots = np.load(ASSETS / "roots.npy")
        self.fly_count = len(self.roots)
        self.labels = [tuple(pair) for pair in self.meta["human_labels"]]
        self.size = self.fly_count + len(self.labels)
        if (
            self.fly_count != 139255
            or len(self.labels) != self.meta["human_regions"]
            or len(set(self.labels)) != len(self.labels)
            or self.meta["human_atlases"]["aal3_parcels"] != 166
        ):
            raise ValueError("Incomplete joint node register")
        self.crow = torch.from_numpy(np.load(ASSETS / "row.npy"))
        self.columns = torch.from_numpy(np.load(ASSETS / "column.npy"))
        self.weights = torch.from_numpy(np.load(ASSETS / "weight.npy"))
        if (
            len(self.crow) != self.size + 1
            or self.crow[-1].item() != len(self.weights)
            or len(self.columns) != len(self.weights)
        ):
            raise ValueError("Inconsistent sparse topology")
        self.matrix = torch.sparse_csr_tensor(
            self.crow,
            self.columns,
            self.weights,
            size=(self.size, self.size),
            check_invariants=True,
        )
        self._cuda_source = self._cuda_matrix = None
        self.recurrence_backend = "cpu"
        self.cpu_reference_s = None
        self.slow_gpu_steps = 0
        self.next_gpu_trial = 0.0
        self.cpu_substitutions = 0
        with np.load(ASSETS / "inputs.npz") as inputs:
            self.epg = torch.from_numpy(inputs["epg"]).long()
            self.phase = torch.from_numpy(inputs["phase"])
            self.inputs = {
                name: (
                    torch.from_numpy(inputs[name + "_fly"]).long(),
                    self.fly_count + torch.from_numpy(inputs[name + "_human"]).long(),
                )
                for name in self.meta["channels"]
            }
        self.axes = torch.stack((self.phase.cos(), self.phase.sin()))
        self.order = self.phase.argsort()
        self.position = np.fromfile(ASSETS / "coordinates.bin", dtype="<f4").reshape(
            self.size, 3
        )
        self.receptors = torch.from_numpy(np.load(ASSETS / "receptors.npy"))
        self.receptor_names = self.meta["human_atlases"]["molecular"]["names"]

    def region(self, *names):
        return torch.tensor(
            [i for i, (_, name) in enumerate(self.labels) if name in names],
            dtype=torch.long,
        )

    @cached_property
    def coordinate_bounds(self):
        # Native fly coordinates are in micrometers; human atlas centers use millimeters.
        return {
            part: {
                "min": points.min(axis=0).tolist(),
                "max": points.max(axis=0).tolist(),
            }
            for part, points in (
                ("fly", self.position[: self.fly_count]),
                ("human", self.position[self.fly_count :]),
            )
        }

    def accelerate(self):
        if self._cuda_source is self.matrix or not torch.cuda.is_available():
            return
        needed = self.weights.numel() * (
            self.weights.element_size() + self.columns.element_size()
        )
        if torch.cuda.mem_get_info()[0] < needed + 256 * 1024**2:
            return
        try:
            matrix = self.matrix.to("cuda")
            sample = torch.linspace(0.01, 0.77, self.size)

            def measure(fn):
                result = fn()
                start = time.perf_counter()
                for _ in range(5):
                    result = fn()
                return result, time.perf_counter() - start

            native, cpu_time = measure(lambda: torch.mv(self.matrix, sample))
            self.cpu_reference_s = cpu_time / 5
            gpu, gpu_time = measure(lambda: torch.mv(matrix, sample.to("cuda")).cpu())
            if gpu_time < cpu_time and torch.allclose(
                native, gpu, atol=2e-6, rtol=1e-5
            ):
                self._cuda_matrix = matrix
                self._cuda_source = self.matrix
                self.recurrence_backend = "cuda"
        except (RuntimeError, MemoryError):
            self._cuda_matrix = self._cuda_source = None

    def recurrent_current(self, release):
        if self._cuda_source is self.matrix:
            start = time.perf_counter()
            if start < self.next_gpu_trial:
                out = torch.mv(self.matrix, release)
                self.cpu_substitutions += 1
                elapsed = time.perf_counter() - start
                self.cpu_reference_s = 0.85 * self.cpu_reference_s + 0.15 * elapsed
                self.recurrence_backend = "cpu (GPU busy)"
                return out
            try:
                out = torch.mv(self._cuda_matrix, release.to("cuda")).cpu()
                self.recurrence_backend = "cuda"
                elapsed = time.perf_counter() - start
                slow = self.cpu_reference_s is not None and elapsed > max(
                    0.004, 1.5 * self.cpu_reference_s
                )
                self.slow_gpu_steps = self.slow_gpu_steps + 1 if slow else 0
                if self.slow_gpu_steps >= 2:
                    self.next_gpu_trial = start + 3.0
                    self.slow_gpu_steps = 0
                return out
            except (RuntimeError, MemoryError):
                self._cuda_matrix = self._cuda_source = None
                self.recurrence_backend = "cpu"
        return torch.mv(self.matrix, release)

    def index_for_root(self, root):
        if not 0 <= root < 2**64:
            return None
        key = np.uint64(root)
        i = int(np.searchsorted(self.roots, key))
        return i if i < self.fly_count and self.roots[i] == key else None

    def cell(self, index, rate):
        fly = index < self.fly_count
        begin, end = self.crow[index : index + 2].tolist()
        cols = self.columns[begin:end]
        weights = self.weights[begin:end]

        def node(i):
            return (
                str(self.roots[i])
                if i < self.fly_count
                else " ".join(self.labels[i - self.fly_count])
            )

        top = weights.abs().topk(min(6, len(weights))).indices.tolist()
        result = dict(
            index=index,
            name=node(index),
            kind="Fly neuron" if fly else "Human region",
            rate=rate,
            coordinate=self.position[index].tolist(),
            unit="µm" if fly else "mm",
            incoming=end - begin,
            inputs=[
                dict(
                    index=int(cols[j]),
                    name=node(int(cols[j])),
                    weight=round(float(weights[j]), 5),
                    engineered=(int(cols[j]) < self.fly_count) != fly,
                )
                for j in top
            ],
        )
        if not fly:
            h = index - self.fly_count
            if h < 68 or h >= len(self.labels) - 1000:
                result["receptors"] = {
                    name: round(float(value), 3)
                    for name, value in zip(self.receptor_names, self.receptors[h])
                }
                result["receptor_source"] = (
                    "Lausanne PET" if h < 68 else "Projected Schaefer-400 PET"
                )
        return result


@lru_cache(maxsize=1)
def whole_graph():
    return WholeBrainGraph()
