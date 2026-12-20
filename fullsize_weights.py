"""Stream full-sized tensors to disk and serve their quantized representations."""

from collections import OrderedDict
import json
import math
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch.nn import functional as F


GROUP = 128


class FrozenLinear(torch.autograd.Function):
    """Reconstruct frozen weights in backward instead of retaining a dense copy."""

    @staticmethod
    def forward(ctx, value, tensor, bias):
        ctx.tensor = tensor
        return tensor.linear(value, bias)

    @staticmethod
    def backward(ctx, gradient):
        tensor = ctx.tensor
        if tensor.shape[0] <= 16384:
            result = gradient @ tensor.all(gradient.device)
        else:
            result = torch.zeros(
                *gradient.shape[:-1],
                tensor.shape[-1],
                device=gradient.device,
                dtype=gradient.dtype,
            )
            for start in range(0, tensor.shape[0], 4096):
                span = slice(start, start + 4096)
                result.add_(gradient[..., span] @ tensor.rows(span, gradient.device))
        return result, None, None


def pack_four_bit(weight):
    shape = list(weight.shape)
    columns = shape[-1]
    padded = math.ceil(columns / GROUP) * GROUP
    rows = weight.reshape(-1, columns)
    packed = torch.empty(len(rows), padded // 2, dtype=torch.uint8, device=rows.device)
    scales = torch.empty(
        len(rows), padded // GROUP, dtype=torch.float16, device=rows.device
    )
    for start in range(0, len(rows), 4096):
        span = slice(start, start + 4096)
        groups = F.pad(rows[span].float(), (0, padded - columns)).reshape(
            -1, padded // GROUP, GROUP
        )
        scale = groups.abs().amax(dim=-1).clamp_min(1e-8) / 7
        values = (
            (groups / scale.unsqueeze(-1))
            .round()
            .clamp(-7, 7)
            .to(torch.int8)
            .flatten(1)
        )
        unsigned = (values + 8).to(torch.uint8)
        packed[span] = unsigned[:, ::2] | (unsigned[:, 1::2] << 4)
        scales[span] = scale.half()
    return packed, scales, shape


def unpack_four_bit(packed, scales, columns, dtype):
    pairs = torch.stack((packed & 15, packed >> 4), dim=-1)
    values = pairs.reshape(packed.shape[0], -1, GROUP).to(dtype) - 8
    result = (values * scales.to(dtype).unsqueeze(-1)).flatten(1)
    return result[:, :columns]


class StreamWriter:
    def __init__(self, directory):
        self.directory = directory
        self.raw = directory / "weights"
        self.quantized = directory / "q4"
        self.raw.mkdir()
        self.quantized.mkdir()
        self.entries = {}
        self.parameters = 0

    def __setitem__(self, name, value):
        if name in self.entries:
            raise ValueError(f"Duplicate tensor {name}")
        value = value.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if not value.isfinite().all():
            raise ValueError(f"Nonfinite tensor {name}")
        filename = name + ".safetensors"
        save_file({"weight": value}, str(self.raw / filename))
        if value.ndim >= 2:
            packed, scales, shape = pack_four_bit(value)
            save_file(
                {"packed": packed, "scales": scales}, str(self.quantized / filename)
            )
            kind = "q4_symmetric"
        else:
            shape = list(value.shape)
            save_file({"weight": value}, str(self.quantized / filename))
            kind = "fp16"
        self.entries[name] = {"file": filename, "shape": shape, "encoding": kind}
        self.parameters += value.numel()

    def finish(self):
        metadata = {
            "format": 1,
            "group_size": GROUP,
            "parameters": self.parameters,
            "tensors": self.entries,
        }
        (self.directory / "weights.index.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )


class QuantizedTensor:
    def __init__(self, entry, directory, device, dtype):
        self.shape = tuple(entry["shape"])
        self.device = torch.device(device)
        self.dtype = dtype
        self.packed = self.scales = self.value = None
        with safe_open(
            str(directory / entry["file"]), framework="pt", device="cpu"
        ) as source:
            if entry["encoding"] == "q4_symmetric":
                self.packed = source.get_tensor("packed").to(device)
                self.scales = source.get_tensor("scales").to(device)
            else:
                # Retain the storage dtype, especially for memory-mapped CPU
                # matrices. Cast only the requested rows on the compute device.
                self.value = source.get_tensor("weight").to(device)

    def rows(self, indices=None, device=None):
        target = self.device if device is None else torch.device(device)
        if self.value is not None:
            value = (
                self.value.reshape(-1, self.shape[-1])
                if len(self.shape) >= 2
                else self.value
            )
            result = value if indices is None else value[indices]
            # Transfer compact storage before converting to the compute dtype.
            return result.to(device=target).to(dtype=self.dtype)
        packed = self.packed if indices is None else self.packed[indices]
        scales = self.scales if indices is None else self.scales[indices]
        single = packed.ndim == 1
        if single:
            packed, scales = packed[None], scales[None]
        result = unpack_four_bit(
            packed.to(target), scales.to(target), self.shape[-1], self.dtype
        )
        return result[0] if single else result

    def all(self, device=None):
        return self.rows(device=device).reshape(self.shape)

    def expert(self, indices, device):
        count, rows, _ = self.shape
        del count
        picks = (
            indices.to(self.device)[:, None] * rows
            + torch.arange(rows, device=self.device)[None]
        )
        return self.rows(picks.flatten(), device).reshape(
            len(indices), rows, self.shape[-1]
        )

    def linear(self, value, bias=None):
        if len(self.shape) != 2:
            raise ValueError(f"Expected a matrix, got {self.shape}")
        # Output vocabularies are decoded in chunks to keep temporary storage bounded.
        if self.shape[0] <= 16384:
            return F.linear(value, self.all(value.device), bias)
        results = []
        for start in range(0, self.shape[0], 4096):
            span = slice(start, start + 4096)
            results.append(
                F.linear(
                    value,
                    self.rows(span, value.device),
                    bias[span] if bias is not None else None,
                )
            )
        return torch.cat(results, dim=-1)


class QuantizedStore:
    def __init__(
        self,
        directory,
        device,
        dtype,
        reserve_gib=4,
        *,
        include=None,
        host_weights=False,
    ):
        info = json.loads(
            (directory / "weights.index.json").read_text(encoding="utf-8")
        )
        if info["format"] != 1 or info["group_size"] != GROUP:
            raise ValueError("Unsupported quantized checkpoint")
        self.device, self.dtype = device, dtype
        self.data = OrderedDict()
        root = directory / "q4"
        if device.type == "cuda" and not host_weights:
            # WDDM can page CUDA allocations into shared system memory before
            # cudaMemGetInfo reports exhaustion. Leave room for the desktop,
            # dequantization workspaces, and the CUDA allocator's cached blocks.
            residency_cap = 4 if reserve_gib >= 9 else 6 if reserve_gib >= 7 else 8
            available = max(
                0,
                min(
                    residency_cap * 1024**3,
                    torch.cuda.mem_get_info(device)[0] - reserve_gib * 1024**3,
                ),
            )
        else:
            available = 0
        total = 0
        for name, entry in info["tensors"].items():
            if include is not None and not include(name):
                continue
            size = (root / entry["file"]).stat().st_size
            on_device = device if total + size <= available else torch.device("cpu")
            self.data[name] = QuantizedTensor(entry, root, on_device, dtype)
            if on_device.type == "cuda":
                total += size
        self.device_bytes = total


class QuantizedView:
    def __init__(self, store, prefix):
        self.device = store.device
        self.data = {
            name.removeprefix(prefix): tensor
            for name, tensor in store.data.items()
            if name.startswith(prefix)
        }
        self.adapters = {}

    def __getitem__(self, name):
        return self.data[name].all(self.device)

    def __contains__(self, name):
        return name in self.data

    def linear(self, name, value):
        bias = self.data.get(name + "_bias")
        bias = bias.all(value.device) if bias is not None else None
        if torch.is_grad_enabled() and value.requires_grad:
            result = FrozenLinear.apply(value, self.data[name], bias)
        else:
            result = self.data[name].linear(value, bias)
        if name in self.adapters:
            result = result + self.adapters[name](value)
        return result

    def embedding(self, name, index):
        result = self.data[name].rows(index, self.device)
        if name in self.adapters:
            result = result + self.adapters[name].embedding(index)
        return result

    def experts(self, name, indices):
        return self.data[name].expert(indices, self.device)
