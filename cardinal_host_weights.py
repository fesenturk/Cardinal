"""Serve immutable, streamed checkpoint weights through bounded read-only CUDA registrations."""

import ctypes as ct
import json
import mmap
import os
import time
from collections import defaultdict
from contextlib import contextmanager, ExitStack
from pathlib import Path

import numpy as np
import torch

try:
    import psutil
except ImportError:
    psutil = None

MIB = 1024**2
POLICY = (
    Path(__file__).resolve().parent
    / "artifacts/cardinal-performance/long-decode-policy.json"
)
MODES = {"stock", "registered", "trim", "registered_trim"}


class DecodeTransfers:
    def __init__(self, model):
        self.banks = model.banks
        self.lexicon = model.lex
        self.driver = self.lexicon.kernels.driver
        self.device = model.device
        self.registrations = []
        self.pending = None
        self.registered_bytes = 0
        self.registration_ms = 0.0
        self.registration_error = None
        self.trim_count = 0
        self.pressure_releases = 0
        self.next_memory_check = 0.0
        self.pause_registration_until = 0.0
        self.available_bytes = 0
        self.trace = None
        self.mode = "stock"
        self.recurrent_layers = [
            layer for layer in model.blocks["qwen"] if layer.has("attn_qkv.weight")
        ]
        self.scan_valid = None
        self.scan_enabled = False
        self.weight_pool = None
        self.reassigned_cache_bytes = 0
        self.limit_mib = 8192
        if (
            POLICY.is_file()
            and os.environ.get("CARDINAL_DISABLE_TRANSFER_OPTIMIZATION") != "1"
            and os.environ.get("CARDINAL_DISABLE_ACCELERATORS") != "1"
        ):
            policy = json.loads(POLICY.read_text(encoding="utf8"))
            if (
                policy.get("gpu") == torch.cuda.get_device_name(self.device)
                and policy.get("torch") == str(torch.__version__)
                and policy.get("validated") is True
                and policy.get("mode") in MODES
            ):
                self.limit_mib = min(
                    8192, max(0, int(policy["registration_limit_mib"]))
                )
                self.set_mode(policy["mode"])
                self.set_scan(policy.get("recurrent_scan") is True)
                self.banks["gemma"].prefill_group = (
                    4 if policy.get("prefill_group") == 4 else 0
                )
                if policy.get("weight_pool") is True:
                    self.isolate_weights()
                    self.reassign_lexical_cache()

    def reassign_lexical_cache(self):
        # Embeddings are gathered by token IDs. Only the full readout table uses
        # persistent cache space here. Spend its unused allowance on streamed layers.
        if self.lexicon.cache or set(self.lexicon.tensors) != {"embedding", "readout"}:
            return
        readout_bytes = self.lexicon.tensors["readout"].data.nbytes
        spare = self.lexicon.remaining - readout_bytes
        if spare > 0:
            self.lexicon.remaining = readout_bytes
            self.banks["qwen"].remaining += spare
            self.reassigned_cache_bytes += spare

    def isolate_weights(self):
        if self.weight_pool is None:
            if self.lexicon.cache:
                raise ValueError(
                    "Testing CUDA allocation pools requires a freshly loaded checkpoint"
                )
            self.weight_pool = torch.cuda.MemPool()
            for bank in (*self.banks.values(), self.lexicon):
                bank.weight_pool = self.weight_pool

    def set_scan(self, enabled):
        from cardinal_blocks import delta_recurrence

        kernels = self.banks["qwen"].kernels
        if enabled and self.scan_valid is None:
            self.scan_valid = False
            if ("scan", 128) in kernels.functions and self.recurrent_layers:
                try:
                    self.scan_valid = self.check_scan(kernels, delta_recurrence)
                except torch.cuda.OutOfMemoryError:
                    self.scan_valid = False
        self.scan_enabled = bool(enabled and self.scan_valid)
        for layer in self.recurrent_layers:
            layer.delta_scan = (
                kernels.delta_scan if self.scan_enabled else delta_recurrence
            )

    @torch.inference_mode()
    def check_scan(self, kernels, native):
        rng = torch.Generator(device=self.device).manual_seed(7203)

        def sample(*shape):
            return torch.randn(
                shape, device=self.device, dtype=torch.float32, generator=rng
            )

        q, k = sample(5, 48, 128), sample(5, 48, 128)
        v = sample(5, 48, 256)[:, :, ::2]
        args = (
            q,
            k,
            v,
            sample(5, 48).sigmoid(),
            sample(5, 48).sigmoid(),
            sample(48, 128, 128),
        )
        expected = native(*args)
        got = kernels.delta_scan(*args)
        return all(
            torch.equal(a.view(torch.int32), b.view(torch.int32))
            for a, b in zip(expected, got, strict=True)
        )

    def set_mode(self, mode):
        self.mode = mode
        for bank in self.banks.values():
            bank.use_host_weights = mode in ("registered", "registered_trim")

    def plan(self):
        # Separate file views keep ordinary pageable transfers outside every registered
        # address range, including tensors that share an edge page in the original mmap.
        by_file = defaultdict(list)
        for bank in self.banks.values():
            for name, tensor in bank.tensors.items():
                data = tensor.data
                if (
                    name in bank.cache
                    or data.ndim != 2
                    or not data.flags.c_contiguous
                    or data.nbytes < max(MIB, bank.remaining + 1)
                    or not isinstance(data.base, np.memmap)
                ):
                    continue
                base = data.base
                offset = base.offset + data.ctypes.data - base.ctypes.data
                by_file[Path(base.filename)].append(
                    (offset, offset + data.nbytes, bank, name, data)
                )
        groups = []
        remaining = self.limit_mib * MIB
        granularity = mmap.ALLOCATIONGRANULARITY
        for path, entries in by_file.items():
            stream = None
            for begin, end, bank, name, data in sorted(entries, key=lambda e: e[0]):
                if (
                    stream is None
                    or begin - stream[2] > MIB
                    or end - stream[1] > 256 * MIB
                ):
                    start = begin - begin % granularity
                    if end - start > remaining:
                        continue
                    stream = [path, start, start, []]
                    groups.append(stream)
                extra = end - stream[2]
                if extra > remaining:
                    continue
                remaining -= extra
                stream[2] = end
                stream[3].append((bank, name, begin, data.shape, data.dtype))
        return groups[::-1]

    def register_next(self):
        if psutil is None:
            self.registration_error = "Host memory counters unavailable"
            return
        now = time.monotonic()
        if now >= self.next_memory_check:
            self.available_bytes = psutil.virtual_memory().available
            self.next_memory_check = now + 0.5
            if self.available_bytes < 768 * MIB and self.registrations:
                torch.cuda.synchronize(self.device)
                released = 0
                while self.registrations and released < 384 * MIB:
                    released += self.release_one(requeue=True)
                self.pressure_releases += 1
                self.next_memory_check = now + 3.0
                self.pause_registration_until = now + 20.0
        if now < self.pause_registration_until or self.available_bytes < 1280 * MIB:
            return
        if self.pending is None:
            self.pending = self.plan()
        if not self.pending:
            return
        group = self.pending.pop()
        path, start, end, tensors = group
        since = time.perf_counter()
        try:
            view = np.memmap(
                path, mode="r", dtype=np.uint8, offset=start, shape=(end - start,)
            )
        except (OSError, MemoryError) as exc:
            self.registration_error = type(exc).__name__
            self.pending.clear()
            return
        status = self.driver.cuMemHostRegister_v2(
            ct.c_void_p(view.ctypes.data), ct.c_size_t(view.nbytes), 8
        )
        self.registration_ms += 1000 * (time.perf_counter() - since)
        if status:
            # Registration is optional. All original, immutable weight sources remain valid.
            self.registration_error = int(status)
            self.pending.clear()
            return
        self.registrations.append((view, group))
        self.registered_bytes += view.nbytes
        for bank, name, begin, shape, dtype in tensors:
            bank.host_weights[name] = np.ndarray(
                shape, dtype=dtype, buffer=view, offset=begin - start
            )

    def before_decode(self, ids, cache):
        if len(ids) != 1 or not cache["qwen"][0].get("position", 0):
            return
        if self.mode in ("trim", "registered_trim") and not cache.get(
            "_decode_memory_checked"
        ):
            cache["_decode_memory_checked"] = True
            unused = torch.cuda.memory_reserved(
                self.device
            ) - torch.cuda.memory_allocated(self.device)
            if (
                unused >= 512 * MIB
                and torch.cuda.mem_get_info(self.device)[0] < 2048 * MIB
            ):
                torch.cuda.empty_cache()
                self.trim_count += 1
        if self.mode in ("registered", "registered_trim"):
            self.register_next()

    def warm_host_weights(self, player_waiting):
        if self.mode not in ("registered", "registered_trim") or not self.lexicon.cache:
            return
        deadline = time.monotonic() + 0.25
        while time.monotonic() < deadline and not player_waiting():
            previous = self.registered_bytes
            # Startup can register many regions in one scheduling interval.
            # Sample actual host headroom before locking each additional region.
            self.next_memory_check = 0.0
            self.register_next()
            if self.registered_bytes <= previous:
                break

    def status(self):
        return dict(
            mode=self.mode,
            registered_mib=round(self.registered_bytes / MIB, 1),
            reassigned_cache_mib=round(self.reassigned_cache_bytes / MIB, 1),
            prefill_registered_reads=sum(
                getattr(bank, "prefill_registered_reads", 0)
                for bank in (*self.banks.values(), self.lexicon)
            ),
            registration_ms=round(self.registration_ms, 1),
            registration_error=self.registration_error,
            trim_count=self.trim_count,
            pressure_releases=self.pressure_releases,
            recurrent_scan=self.scan_enabled,
            recurrent_verified=self.scan_valid,
            prefill_group=self.banks["gemma"].prefill_group,
            weight_pool=self.weight_pool is not None
            and all(
                bank.weight_pool is self.weight_pool
                for bank in (*self.banks.values(), self.lexicon)
            ),
        )

    def release_one(self, *, requeue):
        view, group = self.registrations[-1]
        self.lexicon.kernels.check(
            self.driver.cuMemHostUnregister(ct.c_void_p(view.ctypes.data))
        )
        for bank, name, *_ in group[3]:
            bank.host_weights.pop(name, None)
        self.registrations.pop()
        self.registered_bytes -= view.nbytes
        if requeue:
            self.pending.append(group)
        return view.nbytes

    def close(self):
        if not self.registrations:
            return
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            while self.registrations:
                self.release_one(requeue=False)
        self.pending = None

    @contextmanager
    def trial(self, options, result):
        if not isinstance(options, dict) or set(options) - {
            "mode",
            "trace",
            "recurrent",
            "prefill_group",
            "weight_pool",
        }:
            raise ValueError("Invalid decode benchmark options")
        mode = options.get("mode", self.mode)
        if mode not in MODES:
            raise ValueError("Unknown decode transfer mode")
        old = self.mode
        old_scan = self.scan_enabled
        old_group = self.banks["gemma"].prefill_group
        try:
            if options.get("weight_pool") is True:
                # Allocation ownership lasts for this loaded checkpoint, including subsequent turns.
                self.isolate_weights()
            self.set_mode(mode)
            if "recurrent" in options:
                self.set_scan(options["recurrent"] is True)
            if "prefill_group" in options:
                if options["prefill_group"] not in (0, 4):
                    raise ValueError(
                        "The calibrated expert group sizes are zero and four"
                    )
                self.banks["gemma"].prefill_group = options["prefill_group"]
            self.trace = result if options.get("trace") is True else None
            yield
        finally:
            self.trace = None
            self.set_mode(old)
            self.set_scan(old_scan)
            self.banks["gemma"].prefill_group = old_group

    @contextmanager
    def trace_step(self):
        # Only one generated token in an explicitly requested diagnostic turn is traced.
        from unittest.mock import patch

        result, self.trace = self.trace, None
        counts = defaultdict(int)
        host_ms = defaultdict(float)
        spans = []

        def timed(bank, family, original):
            def raw(name, indices=None, **kwargs):
                data = bank.tensors[name].data
                if name not in bank.cache and name not in bank.in_flight:
                    size = data.nbytes
                    if indices is not None:
                        rows = 1 if np.isscalar(indices) else len(indices)
                        size = rows * data[0].nbytes
                    counts[family] += size
                start = time.perf_counter()
                out = original(name, indices, **kwargs)
                host_ms[family] += 1000 * (time.perf_counter() - start)
                return out

            return raw

        def prepare(bank, family, original):
            def run(prefix):
                start = time.perf_counter()
                original(prefix)
                host_ms[family] += 1000 * (time.perf_counter() - start)
                counts[family] += sum(t.nbytes for t, _ in bank.in_flight.values())

            return run

        def readout(original):
            def run(name, *args, **kwargs):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                out = original(name, *args, **kwargs)
                end.record()
                spans.append((start, end))
                return out

            return run

        with ExitStack() as stack:
            for family, bank in self.banks.items():
                stack.enter_context(
                    patch.object(bank, "raw", timed(bank, family, bank.raw))
                )
                stack.enter_context(
                    patch.object(
                        bank,
                        "prepare_feedforward",
                        prepare(bank, family, bank.prepare_feedforward),
                    )
                )
            stack.enter_context(
                patch.object(self.lexicon, "linear", readout(self.lexicon.linear))
            )
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            yield
            torch.cuda.synchronize(self.device)
            result["token_profile"] = dict(
                wall_ms=round(1000 * (time.perf_counter() - start), 1),
                source_mib={k: round(v / MIB, 1) for k, v in counts.items()},
                host_weight_calls_ms={k: round(v, 1) for k, v in host_ms.items()},
                lexical_gpu_ms=round(sum(a.elapsed_time(b) for a, b in spans), 2),
                pytorch_allocated_mib=round(
                    torch.cuda.memory_allocated(self.device) / MIB
                ),
                pytorch_reserved_mib=round(
                    torch.cuda.memory_reserved(self.device) / MIB
                ),
                inactive_split_mib=round(
                    torch.cuda.memory_stats(self.device)[
                        "inactive_split_bytes.all.current"
                    ]
                    / MIB
                ),
                device_free_mib=round(torch.cuda.mem_get_info(self.device)[0] / MIB),
            )
