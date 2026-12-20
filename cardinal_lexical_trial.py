"""Temporarily select verified, materialized Q8 output rows on the serialized local inference service."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def signature(path):
    stat = path.stat()
    return str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=4)
def verify(files, width):
    base_path, path, base_bias, new_bias, base_meta, new_meta, recipe = (
        Path(item[0]) for item in files
    )
    before, after = (
        json.loads(f.read_text(encoding="utf8")) for f in (base_meta, new_meta)
    )
    parent_hash = before["validation"]["readout"].pop("sha256")
    expected = after["validation"]["readout"].pop("sha256")
    receipt = json.loads(recipe.read_text(encoding="utf8"))
    if (
        before != after
        or receipt["parent_readout"] != parent_hash
        or receipt["readout_sha256"] != expected
    ):
        raise ValueError("The staged output table has incompatible lexical metadata")
    ids = tuple(receipt["ids"])
    if (
        not ids
        or len(ids) > 1024
        or list(ids) != sorted(set(ids))
        or any(type(i) != int or not 0 <= i < before["vocabulary"] for i in ids)
    ):
        raise ValueError("Invalid native output row selection")
    shape = (before["rows"], width // 32 * 34)
    if any(f.stat().st_size != shape[0] * shape[1] for f in (base_path, path)):
        raise ValueError("Incomplete native output matrix")
    left = np.memmap(base_path, "u1", "r", shape=shape)
    right = np.memmap(path, "u1", "r", shape=shape)
    old_digest, new_digest = hashlib.sha256(), hashlib.sha256()
    allowed = set(ids)
    for start in range(0, len(left), 2048):
        a, b = left[start : start + 2048], right[start : start + 2048]
        old_digest.update(a)
        new_digest.update(b)
        changed = np.flatnonzero(np.any(a != b, axis=1)) + start
        if not allowed.issuperset(map(int, changed)):
            raise ValueError("An undeclared native output row changed")
    if old_digest.hexdigest() != parent_hash or new_digest.hexdigest() != expected:
        raise ValueError("Native table does not match its recorded checkpoint hash")
    a, b = np.load(base_bias), np.load(new_bias)
    if (
        a.shape != b.shape
        or a.dtype != b.dtype
        or not np.isfinite(b).all()
        or not allowed.issuperset(map(int, np.flatnonzero(a != b)))
    ):
        raise ValueError("An undeclared or invalid lexical bias changed")
    return ids


@contextmanager
def open_rows(model, target):
    base = model.directory
    if (base / "readout.q8").samefile(target / "readout.q8"):
        yield
        return
    files = [
        base / "readout.q8",
        target / "readout.q8",
        base / "lexical-bias.npy",
        target / "lexical-bias.npy",
        base / "lexical.json",
        target / "lexical.json",
        target / "lexical-row-fit.json",
    ]
    ids = list(
        verify(tuple(signature(path) for path in files), sum(model.config["widths"]))
    )
    table = model.lex.tensors["readout"]
    original = table.data
    other = np.memmap(files[1], dtype=original.dtype, mode="r", shape=original.shape)
    index = torch.tensor(ids, device=model.device, dtype=torch.long)
    selected = torch.from_numpy(other[ids].copy()).to(model.device)
    original_rows = torch.from_numpy(original[ids].copy()).to(model.device)
    bias = model.bias[index].clone()
    try:
        table.data = other
        with torch.inference_mode():
            if "readout" in model.lex.cache:
                model.lex.cache["readout"].index_copy_(
                    0, index, selected.reshape_as(model.lex.cache["readout"][index])
                )
            model.bias[index] = torch.from_numpy(np.load(files[3])[ids]).to(model.bias)
        yield
    finally:
        table.data = original
        with torch.inference_mode():
            if "readout" in model.lex.cache:
                model.lex.cache["readout"].index_copy_(
                    0,
                    index,
                    original_rows.reshape_as(model.lex.cache["readout"][index]),
                )
            model.bias[index] = bias
