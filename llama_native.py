"""Windows llama.cpp bindings for residual-stream access at engine 6c01da627."""

import ctypes as ct
import os
import subprocess

import numpy as np

from runtime import engine_directory


Ptr = ct.c_void_p
I32 = ct.c_int32
I64 = ct.c_int64
U32 = ct.c_uint32
Size = ct.c_size_t
Bool = ct.c_bool
Float = ct.c_float
Eval = ct.CFUNCTYPE(Bool, Ptr, Bool, Ptr)
Progress = ct.CFUNCTYPE(Bool, Float, Ptr)
Log = ct.CFUNCTYPE(None, ct.c_int, ct.c_char_p, Ptr)


class ModelParams(ct.Structure):
    _fields_ = [
        ("devices", Ptr),
        ("tensor_buft_overrides", Ptr),
        ("n_gpu_layers", I32),
        ("split_mode", I32),
        ("load_mode", I32),
        ("lazy_mode", I32),
        ("main_gpu", I32),
        ("tensor_split", Ptr),
        ("progress_callback", Progress),
        ("progress_callback_user_data", Ptr),
        ("kv_overrides", Ptr),
        ("vocab_only", Bool),
        ("check_tensors", Bool),
        ("use_extra_bufts", Bool),
        ("no_host", Bool),
        ("no_alloc", Bool),
        ("load_mtp", Bool),
    ]


class ContextParams(ct.Structure):
    _fields_ = [
        ("n_ctx", U32),
        ("n_batch", U32),
        ("n_ubatch", U32),
        ("n_seq_max", U32),
        ("n_rs_seq", U32),
        ("n_outputs_max", U32),
        ("n_outputs_max_per_seq", U32),
        ("n_threads", I32),
        ("n_threads_batch", I32),
        ("ctx_type", I32),
        ("rope_scaling_type", I32),
        ("pooling_type", I32),
        ("attention_type", I32),
        ("flash_attn_type", I32),
        ("rope_freq_base", Float),
        ("rope_freq_scale", Float),
        ("yarn_ext_factor", Float),
        ("yarn_attn_factor", Float),
        ("yarn_beta_fast", Float),
        ("yarn_beta_slow", Float),
        ("yarn_orig_ctx", U32),
        ("defrag_thold", Float),
        ("cb_eval", Eval),
        ("cb_eval_user_data", Ptr),
        ("type_k", I32),
        ("type_v", I32),
        ("moe_cache_size", Size),
        ("abort_callback", Ptr),
        ("abort_callback_data", Ptr),
        ("embeddings", Bool),
        ("offload_kqv", Bool),
        ("no_perf", Bool),
        ("op_offload", Bool),
        ("swa_full", Bool),
        ("kv_unified", Bool),
        ("samplers", Ptr),
        ("n_samplers", Size),
        ("ctx_other", Ptr),
    ]


class OpenerContextParams(ct.Structure):
    """Context layout in the separately installed llama.cpp b1b770d90."""

    _fields_ = []
    for _name, _kind in ContextParams._fields_:
        if _name != "defrag_thold":
            _fields_.append((_name, _kind))
        if _name == "moe_cache_size":
            _fields_.append(("moe_cache_cpu_share", Float))


class Batch(ct.Structure):
    _fields_ = [
        ("n_tokens", I32),
        ("token", Ptr),
        ("embd", Ptr),
        ("pos", Ptr),
        ("n_seq_id", Ptr),
        ("seq_id", Ptr),
        ("logits", Ptr),
    ]


class TensorShape(ct.Structure):
    _fields_ = [("type", I32), ("buffer", Ptr), ("ne", I64 * 4), ("nb", Size * 4)]


def bind(library, name, result, *arguments):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = list(arguments)
    return function


class Engine:
    def __init__(self, log_path, directory=None):
        root = directory or engine_directory()
        version = subprocess.run(
            [str(root / "llama-server.exe"), "--version"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        opener = "b1b770d90" in version.stdout + version.stderr
        if not opener and "6c01da627" not in version.stdout + version.stderr:
            raise RuntimeError(
                "The residual bindings require llama.cpp 6c01da627 or b1b770d90"
            )
        cuda = root if opener else root / "cuda_v12"
        self.dll_paths = [os.add_dll_directory(str(folder)) for folder in (root, cuda)]
        self.ggml = ct.CDLL(str(root / "ggml.dll"))
        self.base = ct.CDLL(str(root / "ggml-base.dll"))
        self.llama = ct.CDLL(str(root / ("llama.dll" if opener else "libllama.dll")))
        self.log_handle = log_path.open("ab", buffering=0)
        self.log = Log(
            lambda level, message, _: (
                self.log_handle.write(message) if message else None
            )
        )
        bind(self.llama, "llama_log_set", None, Log, Ptr)(self.log, None)
        load = bind(self.ggml, "ggml_backend_load", Ptr, ct.c_char_p)
        self.plugin_libraries = []
        for plugin in (root / "ggml-cpu-zen4.dll", cuda / "ggml-cuda.dll"):
            self.plugin_libraries.append(ct.CDLL(str(plugin)))
            if not load(os.fsencode(plugin)):
                raise RuntimeError(f"Could not load {plugin}. See {log_path}")
        bind(self.llama, "llama_backend_init", None)()
        self.model_params = bind(self.llama, "llama_model_default_params", ModelParams)
        context_type = OpenerContextParams if opener else ContextParams
        self.context_params = bind(
            self.llama, "llama_context_default_params", context_type
        )
        self.load_model = bind(
            self.llama, "llama_model_load_from_file", Ptr, ct.c_char_p, ModelParams
        )
        self.free_model = bind(self.llama, "llama_model_free", None, Ptr)
        self.make_context = bind(
            self.llama, "llama_init_from_model", Ptr, Ptr, context_type
        )
        self.free_context = bind(self.llama, "llama_free", None, Ptr)
        self.get_vocab = bind(self.llama, "llama_model_get_vocab", Ptr, Ptr)
        self.vocab_size = bind(self.llama, "llama_vocab_n_tokens", I32, Ptr)
        self.width = bind(self.llama, "llama_model_n_embd", I32, Ptr)
        self.n_layer = bind(self.llama, "llama_model_n_layer", I32, Ptr)
        self.get_memory = bind(self.llama, "llama_get_memory", Ptr, Ptr)
        self.clear_memory = bind(self.llama, "llama_memory_clear", None, Ptr, Bool)
        self.remove_tail = bind(
            self.llama, "llama_memory_seq_rm", Bool, Ptr, I32, I32, I32
        )
        self.batch = bind(self.llama, "llama_batch_get_one", Batch, Ptr, I32)
        self.decode = bind(self.llama, "llama_decode", I32, Ptr, Batch)
        self.logits = bind(
            self.llama, "llama_get_logits_ith", ct.POINTER(Float), Ptr, I32
        )
        self.tokenize = bind(
            self.llama,
            "llama_tokenize",
            I32,
            Ptr,
            ct.c_char_p,
            I32,
            Ptr,
            I32,
            Bool,
            Bool,
        )
        self.piece = bind(
            self.llama, "llama_token_to_piece", I32, Ptr, I32, Ptr, I32, I32, Bool
        )
        self.is_eog = bind(self.llama, "llama_vocab_is_eog", Bool, Ptr, I32)
        self.tensor_name = bind(self.base, "ggml_get_name", ct.c_char_p, Ptr)
        self.tensor_get = bind(
            self.base, "ggml_backend_tensor_get", None, Ptr, Ptr, Size, Size
        )
        self.tensor_set = bind(
            self.base, "ggml_backend_tensor_set", None, Ptr, Ptr, Size, Size
        )


class Decoder:
    def __init__(
        self, engine, path, gpu_layers, layer_ids, context=1024, *, probes=None
    ):
        self.engine = engine
        self.layer_names = {f"l_out-{layer}".encode(): layer for layer in layer_ids}
        self.probe_widths = {}
        if probes:
            self.layer_names.update({name.encode(): name for name in probes})
            self.probe_widths.update(probes)
        self.capture = False
        self.capture_all = False
        self.edit = None
        self.state = {}
        self.error = None
        self.context = None
        self.callback = Eval(self.observe)
        params = engine.model_params()
        params.n_gpu_layers = gpu_layers
        params.progress_callback = Progress(lambda fraction, data: True)
        self.model = engine.load_model(os.fsencode(path), params)
        if not self.model:
            raise RuntimeError(f"Could not load {path}")
        try:
            self.vocab = engine.get_vocab(self.model)
            self.width = engine.width(self.model)
            self.layers = engine.n_layer(self.model)
            size = engine.context_params()
            size.n_ctx = context
            size.n_batch = 256
            size.n_ubatch = 256
            size.n_threads = min(8, os.cpu_count() or 4)
            size.n_threads_batch = min(8, os.cpu_count() or 4)
            size.cb_eval = self.callback
            self.context = engine.make_context(self.model, size)
            if not self.context:
                raise RuntimeError(f"Could not allocate decoding context for {path}")
            self.memory = engine.get_memory(self.context)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        self.close()

    def close(self):
        if self.context:
            self.engine.free_context(self.context)
            self.context = None
        if self.model:
            self.engine.free_model(self.model)
            self.model = None

    def observe(self, tensor, ask, _):
        if not self.capture:
            return not ask
        layer = self.layer_names.get(self.engine.tensor_name(tensor))
        if ask or layer is None:
            return layer is not None if ask else True
        try:
            shape = ct.cast(tensor, ct.POINTER(TensorShape)).contents
            width = self.probe_widths.get(layer, self.width)
            if (
                shape.type != 0
                or shape.ne[0] != width
                or shape.nb[0] != 4
                or min(shape.ne) < 1
            ):
                raise RuntimeError(
                    f"Unexpected residual dimensions at block {layer}: {tuple(shape.ne)}"
                )
            if self.capture_all:
                if tuple(shape.ne[2:]) != (1, 1) or shape.nb[1] != width * 4:
                    raise RuntimeError(
                        f"Unexpected trace layout for {layer}: {tuple(shape.ne)} / {tuple(shape.nb)}"
                    )
                value = np.empty((shape.ne[1], width), dtype=np.float32)
                self.engine.tensor_get(tensor, value.ctypes.data, 0, value.nbytes)
                if not np.isfinite(value).all():
                    raise RuntimeError(f"Nonfinite activation trace for {layer}")
                self.state[layer] = value
                return True
            offset = sum(
                (shape.ne[dimension] - 1) * shape.nb[dimension]
                for dimension in (1, 2, 3)
            )
            value = np.empty(width, dtype=np.float32)
            self.engine.tensor_get(tensor, value.ctypes.data, offset, value.nbytes)
            if not np.isfinite(value).all():
                raise RuntimeError(
                    f"The decoder produced an invalid residual at block {layer}"
                )
            if self.edit is not None:
                value = np.ascontiguousarray(self.edit(layer, value), dtype=np.float32)
                if value.shape != (width,) or not np.isfinite(value).all():
                    raise RuntimeError(
                        f"The bridge produced an invalid residual at block {layer}"
                    )
                self.engine.tensor_set(tensor, value.ctypes.data, offset, value.nbytes)
            self.state[layer] = value
            return True
        except Exception as error:
            self.error = error
            return False

    def tokens(self, text, *, special=True, add_special=None):
        capacity = len(text) + 16
        ids = (I32 * capacity)()
        add_special = special if add_special is None else add_special
        count = self.engine.tokenize(
            self.vocab, text, len(text), ids, capacity, add_special, special
        )
        if count < 0:
            raise ValueError(
                f"Tokenizer requested {-count} slots for {capacity} allocated"
            )
        return list(ids[:count])

    def bytes(self, token):
        buffer = ct.create_string_buffer(512)
        count = self.engine.piece(self.vocab, token, buffer, len(buffer), 0, False)
        if count < 0:
            raise ValueError(f"Token {token} needs a longer output buffer")
        return buffer.raw[:count]

    def reset(self):
        self.engine.clear_memory(self.memory, False)

    def rewind(self, index):
        return self.engine.remove_tail(self.memory, 0, index, -1)

    def forward(self, tokens, *, capture=False, edit=None):
        if not tokens:
            raise ValueError("Decoder requires at least one input token")
        self.capture, self.edit, self.state, self.error = capture, edit, {}, None
        try:
            for start in range(0, len(tokens), 256):
                ids = np.ascontiguousarray(tokens[start : start + 256], dtype=np.int32)
                result = self.engine.decode(
                    self.context, self.engine.batch(ids.ctypes.data, len(ids))
                )
                if self.error:
                    raise self.error
                if result:
                    raise RuntimeError(f"llama_decode returned {result}")
            values = self.engine.logits(self.context, -1)
            if not values:
                raise RuntimeError("llama.cpp returned no next-token logits")
            logits = np.ctypeslib.as_array(
                values, shape=(self.engine.vocab_size(self.vocab),)
            ).copy()
            if capture and set(self.state) != set(self.layer_names.values()):
                raise RuntimeError(
                    f"Expected {len(self.layer_names)} residuals, received {len(self.state)}"
                )
            return logits, self.state
        finally:
            self.capture, self.edit = False, None

    def prefill(self, tokens, *, capture=False, edit=None):
        if len(tokens) > 1:
            self.forward(tokens[:-1])
        return self.forward(tokens[-1:], capture=capture, edit=edit)

    def trace(self, tokens, *, inspect_logits=()):
        """Capture contiguous activation rows and selected native next-token predictions."""
        if not tokens or len(tokens) > 256:
            raise ValueError(
                "A native trace must fit in one microbatch of 1 to 256 tokens"
            )
        ids = np.ascontiguousarray(tokens, dtype=np.int32)
        requested = np.ones(len(ids), dtype=np.int8)
        batch = self.engine.batch(ids.ctypes.data, len(ids))
        batch.logits = requested.ctypes.data
        self.capture, self.capture_all, self.state, self.error = True, True, {}, None
        try:
            result = self.engine.decode(self.context, batch)
            if self.error:
                raise self.error
            if result:
                raise RuntimeError(f"llama_decode returned {result}")
            if set(self.state) != set(self.layer_names.values()):
                raise RuntimeError(
                    f"Trace is missing {set(self.layer_names.values()) - set(self.state)}"
                )
            if any(len(values) != len(ids) for values in self.state.values()):
                raise RuntimeError(
                    "The native graph did not retain one activation per input token"
                )
            predicted = []
            for row in inspect_logits:
                values = self.engine.logits(self.context, row)
                if not values:
                    raise RuntimeError(f"No native logits at token {row}")
                scores = np.ctypeslib.as_array(
                    values, shape=(self.engine.vocab_size(self.vocab),)
                )
                predicted.append(int(np.argmax(scores)))
            return self.state, np.asarray(predicted, dtype=np.int32)
        finally:
            self.capture, self.capture_all = False, False
