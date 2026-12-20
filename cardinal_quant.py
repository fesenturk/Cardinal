"""FP32 PyTorch decoding with the original packed GGML tensors and CUDA kernels."""

import ctypes as ct
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class Kernels:
    def __init__(self, source=None):
        source = Path(source or Path(__file__).with_name("cardinal_kernels.cu"))
        code = source.read_bytes()
        major, minor = torch.cuda.get_device_capability()
        architecture = f"compute_{major}{minor}"
        key = hashlib.sha256(code + architecture.encode()).hexdigest()[:20]
        cache = Path(os.environ["LOCALAPPDATA"]) / "Cardinal" / "cuda"
        cache.mkdir(parents=True, exist_ok=True)
        ptx = cache / (key + ".ptx")
        if not ptx.exists():
            binary = Path(os.environ["CUDA_PATH"]) / "bin"
            self.dll_path = os.add_dll_directory(str(binary))
            rtc = ct.CDLL(
                str(
                    next(
                        x
                        for x in sorted(binary.glob("nvrtc64_*.dll"))
                        if ".alt." not in x.name
                    )
                )
            )
            program = ct.c_void_p()
            self.check(
                rtc.nvrtcCreateProgram(
                    ct.byref(program), code, b"cardinal.cu", 0, None, None
                )
            )
            options = (ct.c_char_p * 2)(
                b"--std=c++17", f"--gpu-architecture={architecture}".encode()
            )
            try:
                status = rtc.nvrtcCompileProgram(program, 2, options)
                size = ct.c_size_t()
                if status:
                    rtc.nvrtcGetProgramLogSize(program, ct.byref(size))
                    log = ct.create_string_buffer(size.value)
                    rtc.nvrtcGetProgramLog(program, log)
                    raise RuntimeError(log.value.decode())
                self.check(rtc.nvrtcGetPTXSize(program, ct.byref(size)))
                data = ct.create_string_buffer(size.value)
                self.check(rtc.nvrtcGetPTX(program, data))
                tmp = ptx.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(data.raw)
                tmp.replace(ptx)
            finally:
                rtc.nvrtcDestroyProgram(ct.byref(program))
        self.driver = ct.WinDLL("nvcuda")
        torch.empty(1, device="cuda")
        self.module = ct.c_void_p()
        self.check(
            self.driver.cuModuleLoadData(ct.byref(self.module), ptx.read_bytes())
        )
        self.functions = {}
        self.has_routed = True
        for kind in (7, 8, 12, 13, 14):
            for mode in ("mv", "deq", "routed"):
                handle = ct.c_void_p()
                status = self.driver.cuModuleGetFunction(
                    ct.byref(handle), self.module, f"{mode}{kind}".encode()
                )
                if (
                    mode == "routed" and status == 500
                ):  # CUDA_ERROR_NOT_FOUND in an earlier packaged kernel.
                    self.has_routed = False
                    continue
                self.check(status)
                self.functions[mode, kind] = handle
        handle = ct.c_void_p()
        scan_status = self.driver.cuModuleGetFunction(
            ct.byref(handle), self.module, b"delta_scan_128"
        )
        if scan_status == 0:
            self.functions["scan", 128] = handle
        elif scan_status != 500:
            self.check(scan_status)

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA operation returned {code}")

    def launch(self, mode, kind, grid, block, args):
        parameters = [
            ct.c_void_p(x.data_ptr())
            if isinstance(x, torch.Tensor)
            else ct.c_float(x)
            if isinstance(x, float)
            else ct.c_int(x)
            for x in args
        ]
        pointers = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in parameters))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(
            self.driver.cuLaunchKernel(
                self.functions[mode, int(kind)],
                *grid,
                *block,
                0,
                stream,
                pointers,
                None,
            )
        )

    def decode(self, raw, kind, columns):
        rows = raw.numel() // raw.shape[-1]
        output = torch.empty(
            (*raw.shape[:-1], columns), device=raw.device, dtype=torch.float32
        )
        self.launch(
            "deq",
            kind,
            ((output.numel() + 255) // 256, 1, 1),
            (256, 1, 1),
            (raw, output, rows, columns, raw.shape[-1]),
        )
        return output

    def mv(self, raw, kind, x):
        rows, stride = raw.shape[-2:]
        batches = raw.shape[0] if raw.ndim == 3 else 1
        x = x.contiguous()
        out = torch.empty((batches, rows), device=raw.device)
        self.launch(
            "mv",
            kind,
            ((rows + 3) // 4, batches, 1),
            (32, 4, 1),
            (raw, x, out, rows, x.shape[-1], stride, batches),
        )
        return out

    def routed(self, raw, kind, x, experts, repeats):
        rows, stride = raw.shape[-2:]
        out = x.new_empty((experts.numel(), rows))
        self.launch(
            "routed",
            kind,
            ((rows + 3) // 4, experts.numel(), 1),
            (32, 4, 1),
            (raw, x.contiguous(), experts, out, rows, x.shape[-1], stride, repeats),
        )
        return out

    def delta_scan(self, query, key, value, beta, retention, prior):
        steps, heads, columns = value.shape
        inputs = (query, key, value, beta, retention, prior)
        if (
            torch.is_grad_enabled()
            or (heads, columns) != (48, 128)
            or steps < 1
            or query.shape != (steps, heads, 128)
            or key.shape != query.shape
            or beta.shape != (steps, heads)
            or retention.shape != beta.shape
            or prior.shape != (heads, 128, columns)
            or value.device.type != "cuda"
            or any(x.dtype != torch.float32 or x.device != value.device for x in inputs)
        ):
            from cardinal_blocks import delta_recurrence

            return delta_recurrence(*inputs)
        history = value.new_empty((steps, heads, columns))
        last = torch.empty_like(prior, memory_format=torch.contiguous_format)
        self.launch(
            "scan",
            128,
            ((columns + 31) // 32, heads, 1),
            (32, 1, 1),
            (
                *[tensor.contiguous() for tensor in inputs],
                last,
                history,
                steps,
                heads,
                columns,
            ),
        )
        return history, last


def upload(array, *, asynchronous=False):
    # mmap inputs are immutable. The CPU view is only used as a transfer source.
    return torch.from_numpy(np.asarray(array)).to("cuda", non_blocking=asynchronous)


class PackedSource:
    def __init__(self, tensors, fields, kernels, cache_bytes=0):
        self.tensors, self.fields, self.kernels = tensors, fields, kernels
        self.device = "cuda"
        self.cache = {}
        self.vectors = {}
        self.vector_allowance = 0
        self.remaining = cache_bytes
        self.async_upload = False
        self.direct_expert_upload = False
        self.routed_prefill = 0
        self.prefill_group = 0
        self.prefetch_dense = False
        self.copy_stream = None
        self.in_flight = {}
        self.host_weights = {}
        self.use_host_weights = False
        self.prefill_registered_reads = 0
        self.weight_pool = None

    def prepare_feedforward(self, prefix):
        names = [
            prefix + suffix
            for suffix in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
        ]
        names = [
            n
            for n in names
            if n not in self.cache and self.tensors[n].data.nbytes > self.remaining
        ]
        if not names:
            return
        if self.copy_stream is None:
            free = (
                torch.cuda.mem_get_info()[0]
                + torch.cuda.memory_reserved()
                - torch.cuda.memory_allocated()
            )
            if free < sum(self.tensors[n].data.nbytes for n in names) + 256 * 1024**2:
                self.prefetch_dense = False
                return
            self.copy_stream = torch.cuda.Stream()
        self.in_flight.clear()
        try:
            with torch.cuda.stream(self.copy_stream):
                for name in names:
                    source = (
                        self.host_weights.get(name) if self.use_host_weights else None
                    )
                    weight = upload(
                        self.tensors[name].data if source is None else source,
                        asynchronous=True,
                    )
                    self.in_flight[name] = (weight, self.copy_stream.record_event())
        except torch.cuda.OutOfMemoryError:
            self.in_flight.clear()
            self.prefetch_dense = False

    def field(self, name, default=None):
        return self.fields.get(name, default)

    def raw(self, name, indices=None, *, decode=False):
        tensor = self.tensors[name]
        if indices is None and name in self.in_flight:
            packed, ready = self.in_flight.pop(name)
            stream = torch.cuda.current_stream()
            stream.wait_event(ready)
            packed.record_stream(stream)
            return packed
        if name in self.cache:
            raw = self.cache[name]
            if indices is None:
                return raw
            if isinstance(indices, (list, np.ndarray)):
                indices = torch.as_tensor(indices, device="cuda")
            return raw[indices]
        raw = tensor.data
        if (
            self.direct_expert_upload
            and isinstance(indices, np.ndarray)
            and indices.ndim == 1
            and raw.ndim == 3
        ):
            # Expert rows are immutable, contiguous mmap slices. Copy them directly into
            # the CUDA batch so NumPy never constructs a second multi-megabyte host array.
            cpu = torch.from_numpy(raw)
            packed = torch.empty(
                (len(indices), *cpu.shape[1:]), dtype=cpu.dtype, device=self.device
            )
            for destination, index in zip(packed.unbind(0), indices, strict=True):
                destination.copy_(cpu[int(index)], non_blocking=True)
            return packed
        if indices is not None:
            raw = raw[indices]
        # Registered pages contain the same immutable packed tensor during prefill and decode.
        source = (
            self.host_weights.get(name)
            if indices is None and self.use_host_weights
            else None
        )
        if source is not None and not decode:
            self.prefill_registered_reads += 1
        raw = raw if source is None else source
        keep = indices is None and raw.nbytes <= self.remaining
        asynchronous = self.async_upload or source is not None
        if keep and self.weight_pool is not None:
            # Persistent weights cannot strand free pieces of the prefill scratch segments.
            try:
                with torch.cuda.use_mem_pool(self.weight_pool):
                    packed = upload(raw, asynchronous=asynchronous)
            except torch.cuda.OutOfMemoryError:
                self.weight_pool = None
                packed = upload(raw, asynchronous=asynchronous)
        else:
            packed = upload(raw, asynchronous=asynchronous)
        if keep:
            self.cache[name] = packed
            self.remaining -= packed.numel() * packed.element_size()
        return packed

    def read(self, name, indices=None):
        if indices is None and name in self.vectors:
            return self.vectors[name]
        meta = self.tensors[name]
        raw = self.raw(name, indices)
        result = (
            raw.float()
            if int(meta.tensor_type) in (0, 1)
            else self.kernels.decode(raw, meta.tensor_type, int(meta.shape[0]))
        )
        if self.vector_allowance and indices is None and len(meta.shape) == 1:
            size = result.numel() * result.element_size()
            if size <= self.vector_allowance:
                self.vectors[name] = result
                self.vector_allowance -= size
        return result

    def linear(self, name, x, indices=None):
        meta = self.tensors[name]
        if x.ndim == 2 and len(x) == 1 and int(meta.tensor_type) in (7, 8, 12, 13, 14):
            return self.kernels.mv(
                self.raw(name, indices, decode=True), meta.tensor_type, x
            )
        return F.linear(x, self.read(name, indices))

    def expert_step(self, prefix, normalized, selected, probabilities, scales):
        ids = selected[0].cpu().numpy()
        gate_key, down_key = (
            prefix + k for k in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight")
        )
        pair = self.kernels.mv(
            self.raw(gate_key, ids),
            self.tensors[gate_key].tensor_type,
            normalized.expand(len(ids), -1),
        )
        gate, up = pair.chunk(2, dim=-1)
        values = self.kernels.mv(
            self.raw(down_key, ids),
            self.tensors[down_key].tensor_type,
            F.gelu(gate, approximate="tanh") * up,
        )
        return (values * (scales[selected[0]] * probabilities[0])[:, None]).sum(
            0, keepdim=True
        )

    def expert_batch(self, prefix, normalized, selected, probabilities, scales):
        # Transfer each distinct selected expert once per small group of tokens.
        # The router's top-k choices and probabilities are used without approximation.
        unique, indices = np.unique(
            selected.cpu().numpy().reshape(-1), return_inverse=True
        )
        routes = torch.from_numpy(indices.astype(np.int32)).to(normalized.device)
        gate_key = prefix + "ffn_gate_up_exps.weight"
        down_key = prefix + "ffn_down_exps.weight"
        pair = self.kernels.routed(
            self.raw(gate_key, unique),
            self.tensors[gate_key].tensor_type,
            normalized,
            routes,
            selected.shape[1],
        )
        gate, up = pair.chunk(2, dim=1)
        hidden = F.gelu(gate, approximate="tanh") * up
        values = self.kernels.routed(
            self.raw(down_key, unique),
            self.tensors[down_key].tensor_type,
            hidden,
            routes,
            1,
        )
        return (
            values.reshape(*selected.shape, -1)
            * (scales[selected] * probabilities).unsqueeze(-1)
        ).sum(1)

    def expert_prefill(self, prefix, normalized, selected, probabilities, scales):
        # Stable grouping reproduces nonzero() row/rank order inside each sorted expert.
        flat = selected.cpu().numpy().reshape(-1)
        order = np.argsort(flat, kind="stable")
        experts, counts = np.unique(flat[order], return_counts=True)
        row_rank = torch.from_numpy(np.stack(np.divmod(order, selected.size(1)))).to(
            normalized.device
        )
        gate_key, down_key = (
            prefix + suffix
            for suffix in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight")
        )
        combined = torch.zeros_like(normalized)
        offset = 0
        for start in range(0, len(experts), self.prefill_group):
            ids = experts[start : start + self.prefill_group]
            first, last = int(ids[0]), int(ids[-1])
            index = slice(first, last + 1) if last - first + 1 == len(ids) else ids
            pairs = self.read(gate_key, index)
            downs = self.read(down_key, index)
            for j, expert in enumerate(ids):
                end = offset + int(counts[start + j])
                rows, ranks = row_rank[:, offset:end].unbind()
                offset = end
                inputs = normalized[rows]
                gate, up = pairs[j].chunk(2, dim=0)
                hidden = F.gelu(F.linear(inputs, gate), approximate="tanh") * F.linear(
                    inputs, up
                )
                result = F.linear(hidden, downs[j]) * scales[int(expert)]
                combined.index_add_(0, rows, result * probabilities[rows, ranks, None])
            del pairs, downs, gate, up
        return combined
