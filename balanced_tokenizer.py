"""A byte-preserving tokenizer with its own IDs and both parents' vocabulary ranks."""

from dataclasses import dataclass
import json
import re

import numpy as np


ROLES = ("bos", "eos", "system", "user", "assistant", "image")
BOS, EOS, SYSTEM, USER, ASSISTANT, IMAGE = range(len(ROLES))


def gpt2_bytes():
    original = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    remaining = [byte for byte in range(256) if byte not in original]
    return {
        **{chr(byte): byte for byte in original},
        **{chr(256 + i): byte for i, byte in enumerate(remaining)},
    }


BYTE_IDS = gpt2_bytes()
RESERVED = re.compile(r"<unused\d+>|\[PAD\d+\]")


def token_bytes(piece, family):
    if family == "gpt2":
        return bytes(BYTE_IDS[char] for char in piece)
    if re.fullmatch(r"<0x[\dA-Fa-f]{2}>", piece):
        return bytes([int(piece[3:5], 16)])
    return piece.replace("▁", " ").encode("utf-8")


@dataclass
class ParentVocabulary:
    ids: dict
    ranks: dict
    controls: tuple
    size: int
    merges: int

    @classmethod
    def read(cls, source):
        family = source.field("tokenizer.ggml.model")
        if family not in {"gpt2", "gemma4"}:
            raise ValueError(f"Unsupported parent vocabulary {family}")
        tokens = source.field("tokenizer.ggml.tokens")
        kinds = source.field("tokenizer.ggml.token_type")
        merges = source.field("tokenizer.ggml.merges")
        ids = {}
        for index, (piece, kind) in enumerate(zip(tokens, kinds, strict=True)):
            if kind not in (1, 6) or not piece or RESERVED.fullmatch(piece):
                continue
            ids.setdefault(token_bytes(piece, family), index)
        if any(bytes([value]) not in ids for value in range(256)):
            raise ValueError(f"Incomplete byte alphabet for {family}")
        ranks = {piece: index / len(tokens) for piece, index in ids.items()}
        merge_ranks = {}
        for index, merge in enumerate(merges):
            left, separator, right = merge.partition(" ")
            if separator and left and right:
                try:
                    combined = token_bytes(left, family) + token_bytes(right, family)
                except KeyError:
                    continue
                if combined in ids:
                    merge_ranks.setdefault(combined, index / len(merges))
        ranks.update(merge_ranks)
        named = {piece: index for index, piece in enumerate(tokens)}
        eos = source.field("tokenizer.ggml.eos_token_id")
        bos = source.field("tokenizer.ggml.bos_token_id")
        if family == "gpt2":
            opener = named["<|im_start|>"]
            image = named.get("<|vision_start|>", opener)
        else:
            opener = named["<|turn>"]
            image = named.get("<|image>", opener)
        assistant = ids[b"assistant"] if b"assistant" in ids else ids[b"model"]
        controls = (
            (bos,),
            (eos,),
            (opener, ids[b"system"]),
            (opener, ids[b"user"]),
            (opener, assistant),
            (image,),
        )
        return cls(ids, ranks, controls, len(tokens), len(merges))

    def lexical_rows(self, pieces):
        """Map a new token to its native row or to rows spelling the same bytes."""
        sizes = lengths_by_byte(self.ids)
        rows = []
        offsets = [0]
        for control in self.controls:
            rows.extend(control)
            offsets.append(len(rows))
        for piece in pieces:
            exact = self.ids.get(piece)
            if exact is not None:
                rows.append(exact)
            else:
                start = 0
                while start < len(piece):
                    for length in sizes[piece[start]]:
                        if start + length <= len(piece):
                            index = self.ids.get(piece[start : start + length])
                            if index is not None:
                                rows.append(index)
                                start += length
                                break
                    else:
                        raise ValueError(f"Could not map byte {piece[start]}")
            offsets.append(len(rows))
        return np.asarray(rows, dtype=np.int32), np.asarray(offsets, dtype=np.int32)


def lengths_by_byte(pieces):
    lengths = [set() for _ in range(256)]
    for piece in pieces:
        lengths[piece[0]].add(len(piece))
    return [sorted(values, reverse=True) for values in lengths]


class Tokenizer:
    def __init__(self, pieces, costs):
        self.pieces = pieces
        self.costs = costs
        self.ids = {piece: index for index, piece in enumerate(pieces)}
        self.lengths = lengths_by_byte(pieces)

    @classmethod
    def combine(cls, first, second):
        pieces = sorted(
            first.ids.keys() | second.ids.keys(), key=lambda piece: (len(piece), piece)
        )
        costs = [
            1 + 0.5 * (first.ranks.get(piece, 1) + second.ranks.get(piece, 1))
            for piece in pieces
        ]
        return cls(pieces, costs)

    @property
    def size(self):
        return len(self.pieces) + len(ROLES)

    def save(self, path):
        data = {
            "format": 1,
            "controls": ROLES,
            "lexical": [
                [piece.hex(), round(cost, 9)]
                for piece, cost in zip(self.pieces, self.costs)
            ],
        }
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["format"] != 1 or tuple(data["controls"]) != ROLES:
            raise ValueError(f"Unsupported tokenizer at {path}")
        return cls(
            [bytes.fromhex(piece) for piece, _ in data["lexical"]],
            [cost for _, cost in data["lexical"]],
        )

    def encode(self, text):
        raw = text.encode("utf-8")
        best = [float("inf")] * len(raw) + [0.0]
        choices = [0] * len(raw)
        for start in range(len(raw) - 1, -1, -1):
            for length in self.lengths[raw[start]]:
                stop = start + length
                if stop > len(raw):
                    continue
                index = self.ids.get(raw[start:stop])
                if (
                    index is not None
                    and (cost := self.costs[index] + best[stop]) < best[start]
                ):
                    best[start] = cost
                    choices[start] = index
        result = []
        start = 0
        while start < len(raw):
            index = choices[start]
            result.append(index + len(ROLES))
            start += len(self.pieces[index])
        return result

    def bytes(self, token):
        return self.pieces[token - len(ROLES)] if token >= len(ROLES) else b""

    def decode(self, tokens):
        return b"".join(map(self.bytes, tokens)).decode("utf-8", errors="replace")
