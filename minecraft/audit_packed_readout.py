"""Compare complete standalone weights against the previously installed Cardinal-M release."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def inspect(before, after, dest):
    original = json.loads((before / "lexical.json").read_text())
    final = json.loads((after / "lexical.json").read_text())
    config = json.loads((after / "config.json").read_text())
    count = final["rows"]
    width = sum(config["widths"])
    if original["rows"] != count:
        raise ValueError("The vocabulary sizes differ")
    size = width // 32 * 34
    hashes = [hashlib.sha256(), hashlib.sha256()]
    changed = []
    byte_count = 0
    with (
        (before / "readout.q8").open("rb") as old,
        (after / "readout.q8").open("rb") as new,
    ):
        for start in range(0, count, 2048):
            amount = min(2048, count - start)
            a = old.read(amount * size)
            b = new.read(amount * size)
            if len(a) != amount * size or len(b) != len(a):
                raise ValueError("A packed matrix is truncated")
            hashes[0].update(a)
            hashes[1].update(b)
            diff = np.frombuffer(a, dtype=np.uint8) != np.frombuffer(b, dtype=np.uint8)
            byte_count += int(diff.sum())
            changed.extend(
                (
                    start + np.flatnonzero(diff.reshape(amount, size).any(axis=1))
                ).tolist()
            )
        if old.read(1) or new.read(1):
            raise ValueError("Unexpected data follows a readout")
    digests = [h.hexdigest() for h in hashes]
    if (
        digests != [v["validation"]["readout"]["sha256"] for v in (original, final)]
        or not changed
    ):
        raise ValueError(
            "Readout manifests or the recorded weight edit do not match the files"
        )
    shared = {
        name: (before / name).samefile(after / name)
        for name in (
            "blocks.bin",
            "embedding.q8",
            "tokenizer.json",
            "correspondence.safetensors",
            "readout-energy.safetensors",
        )
    }
    result = dict(
        before=str(before.resolve()),
        after=str(after.resolve()),
        total_parameters=config["parameters"],
        vocabulary_rows=count,
        hidden_width=width,
        packed_readout_bytes=count * size,
        before_sha256=digests[0],
        after_sha256=digests[1],
        changed_rows=len(changed),
        changed_bytes=byte_count,
        changed_row_ids=changed,
        same_underlying_files=shared,
        conditional_social_readout_present=(
            after / "social-readout.safetensors"
        ).exists(),
        serving_profile=config.get("default_chat_profile", "concise"),
    )
    if not all(shared.values()):
        raise ValueError("A purportedly frozen foundation file differs")
    tmp = dest.with_suffix(".pending")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf8")
    tmp.replace(dest)
    print(
        result["changed_rows"],
        "changed rows out of",
        count,
        "in",
        result["packed_readout_bytes"],
        "bytes",
        digests[1],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    inspect(a.before, a.after, a.out)
