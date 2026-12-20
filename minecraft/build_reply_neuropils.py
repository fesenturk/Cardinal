"""Index each registered fly cell by the neuropil containing most of its recorded output contacts."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


FOLDER = Path(__file__).resolve().parents[1] / "artifacts/cardinal-world/connectomes"
ATLAS = FOLDER / "fafb-v783-human-multiscale-v2"
SOURCE = FOLDER / "sources/proofread_connections_783.feather"
SOURCE_SHA256 = "24f960ae3e7d4f8cd30db3b62e99fb5179cc3d1e76d8c155bfb441e9737d3faf"


def build():
    with SOURCE.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Unexpected FlyWire connection table")
    roots = np.load(ATLAS / "roots.npy")
    counts = {}
    total = 0
    with pa.memory_map(str(SOURCE), "r") as stream:
        options = pa.ipc.IpcReadOptions(included_fields=[0, 2, 3])
        reader = pa.ipc.open_file(stream, options=options)
        for batch_id in range(reader.num_record_batches):
            batch = reader.get_batch(batch_id)
            presynaptic = (
                batch["pre_pt_root_id"].to_numpy().astype(roots.dtype, copy=False)
            )
            cells = roots.searchsorted(presynaptic)
            if np.any(cells >= len(roots)) or not np.array_equal(
                roots[cells], presynaptic
            ):
                raise ValueError("Unregistered FlyWire root")
            neuropils = pc.dictionary_encode(pc.fill_null(batch["neuropil"], "UNASGD"))
            ids = neuropils.indices.to_numpy()
            contacts = batch["syn_count"].to_numpy()
            total += int(contacts.sum())
            for index, name in enumerate(neuropils.dictionary.to_pylist()):
                if name not in counts:
                    counts[name] = np.zeros(len(roots), dtype=np.int32)
                mask = ids == index
                np.add.at(counts[name], cells[mask], contacts[mask])
    if total != 54492922:
        raise ValueError("Unexpected FlyWire contact count")
    # Lexical tie break, with a separate category for cells without an output contact.
    names = ["No recorded output", *sorted(counts)]
    assigned = np.zeros(len(roots), dtype=np.uint8)
    best = np.zeros(len(roots), dtype=np.int32)
    for index, name in enumerate(names[1:], start=1):
        better = counts[name] > best
        assigned[better] = index
        best[better] = counts[name][better]
    with (ATLAS / "roots.npy").open("rb") as stream:
        root_hash = file_digest(stream, "sha256").hexdigest()
    np.savez_compressed(
        ATLAS / "reply-neuropils.npz",
        names=names,
        assigned=assigned,
        roots_sha256=root_hash,
        contacts=total,
    )
    print(f"Indexed {len(roots):,} neurons across {len(counts)} FlyWire labels")


if __name__ == "__main__":
    build()
