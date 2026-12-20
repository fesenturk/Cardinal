"""Read GGUF weight blocks and write a standard, independently loadable child GGUF."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os

import gguf
import numpy as np

from breed import require
from llama_native import Bool, I32, I64, Ptr, Size, bind
from runtime import engine_directory


Q8 = gguf.GGMLQuantizationType.Q8_0
ToFloat = ct.CFUNCTYPE(None, Ptr, Ptr, I64)


class TypeTraits(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("block_size", I64),
        ("interleave", I64),
        ("type_size", Size),
        ("quantized", Bool),
        ("to_float", ToFloat),
        ("from_float_ref", Ptr),
    ]


class Weights:
    def __init__(self, threads=5, directory=None):
        directory = directory or engine_directory()
        self.dll_path = os.add_dll_directory(str(directory))
        library = ct.CDLL(str(directory / "ggml-base.dll"))
        self.get_traits = bind(
            library, "ggml_get_type_traits", ct.POINTER(TypeTraits), I32
        )
        self.quantize_chunk = bind(
            library, "ggml_quantize_chunk", Size, I32, Ptr, Ptr, I64, I64, I64, Ptr
        )
        self.threads = threads
        self.pool = ThreadPoolExecutor(max_workers=threads)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown()
        self.dll_path.close()

    def row_chunks(self, rows, columns):
        size = max(1, min(self.threads, (rows * columns + 3_000_000) // 3_000_000))
        step = (rows + size - 1) // size
        return [(start, min(start + step, rows)) for start in range(0, rows, step)]

    def dequantize(self, tensor, data=None):
        raw = np.ascontiguousarray(tensor.data if data is None else data)
        if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
            return raw
        if tensor.tensor_type == gguf.GGMLQuantizationType.F16:
            return raw.astype(np.float32)
        if tensor.tensor_type == gguf.GGMLQuantizationType.BF16:
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        columns = int(tensor.shape[0])
        traits = self.get_traits(int(tensor.tensor_type)).contents
        require(
            traits.quantized and bool(traits.to_float),
            f"Unsupported quantization for {tensor.name}",
        )
        require(
            columns % traits.block_size == 0
            and raw.dtype == np.uint8
            and raw.shape[-1] == columns // traits.block_size * traits.type_size,
            f"Corrupt quantized rows in {tensor.name}",
        )
        output = np.empty((*raw.shape[:-1], columns), dtype=np.float32)
        rows = output.size // columns

        def run(chunk):
            start, stop = chunk
            traits.to_float(
                raw.ctypes.data + start * raw.shape[-1],
                output.ctypes.data + start * columns * 4,
                (stop - start) * columns,
            )

        chunks = self.row_chunks(rows, columns)
        if len(chunks) == 1:
            run(chunks[0])
        else:
            list(self.pool.map(run, chunks))
        return output

    def quantize_q8(self, matrix):
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        rows, columns = matrix.shape
        output = np.empty(
            gguf.quant_shape_to_byte_shape(matrix.shape, Q8), dtype=np.uint8
        )

        def run(chunk):
            start, stop = chunk
            written = self.quantize_chunk(
                int(Q8),
                matrix.ctypes.data + start * columns * 4,
                output.ctypes.data + start * output.shape[1],
                0,
                stop - start,
                columns,
                None,
            )
            require(
                written == (stop - start) * output.shape[1],
                "Incomplete quantized tensor",
            )

        list(self.pool.map(run, self.row_chunks(rows, columns)))
        return output


def child_writer(path, parent, edited, provenance):
    writer = gguf.GGUFWriter(path, "qwen35")
    for key, field in parent.fields.items():
        if key.startswith("GGUF.") or key in {
            "general.architecture",
            "general.name",
            "general.file_type",
        }:
            continue
        kind = field.types[0]
        inner = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), kind, sub_type=inner)
    writer.add_name("Quinella Qwen Gemma weight fusion")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    for key, value in provenance.items():
        writer.add_string(f"quinella.fusion.{key}", str(value))
    for tensor in parent.tensors:
        if tensor.name in edited:
            rows, columns = map(int, tensor.shape[::-1])
            shape = gguf.quant_shape_to_byte_shape((rows, columns), Q8)
            writer.add_tensor_info(
                tensor.name, shape, np.dtype(np.uint8), int(np.prod(shape)), Q8
            )
        else:
            writer.add_tensor_info(
                tensor.name,
                tensor.data.shape,
                tensor.data.dtype,
                int(tensor.n_bytes),
                tensor.tensor_type,
            )
    return writer


def write_preview(path, name, updates, rank):
    writer = gguf.GGUFWriter(path, "qwen35")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_name(name)
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(rank))
    for tensor, (left, right) in updates.items():
        require(left.shape[1] == right.shape[0] == rank, f"Invalid rank for {tensor}")
        a, b = (left, right.T) if tensor == "token_embd.weight" else (right, left)
        writer.add_tensor(f"{tensor}.lora_a", np.ascontiguousarray(a, dtype=np.float16))
        writer.add_tensor(f"{tensor}.lora_b", np.ascontiguousarray(b, dtype=np.float16))
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
