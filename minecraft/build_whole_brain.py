"""Build Cardinal's sparse PyTorch graph from versioned public anatomy. Requires NumPy, SciPy and PyArrow."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np
import pyarrow.feather as feather
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import SOURCE, cortical_labels, HASHES

BASE = SOURCE.parent
OUTPUT = BASE / "fafb-v783-human-multiscale-v2"
FLY = 139255
ZEN = "https://zenodo.org/records/10676866/files/"
ANN = "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/ebd66db2596fcc39c6950fb54ea3efa00f7fe8a0/supplemental_files/"
ATLAS = "https://raw.githubusercontent.com/neurodata/neuroparc/5a5e7469671e65cb58087c47b69d0edb71dc2966/atlases/label/Human/Metadata-json/"
HCP = "https://raw.githubusercontent.com/MICA-MNI/ENIGMA/b08974b55243060cbc1fad12c87048037446e8f7/enigmatoolbox/datasets/matrices/hcp_connectivity/"
PET = "https://raw.githubusercontent.com/netneurolab/hansen_receptors/f8b41da92a733f99368c1f39d4959731aa1316c1/"
SOURCES = {
    "proofread_root_ids_783.npy": (
        ZEN + "proofread_root_ids_783.npy?download=1",
        "7c7b7e818e9232e5ab64793d52ba20574dbe9da3a6509fbc74193b0f259a01be",
    ),
    "proofread_connections_783.feather": (
        ZEN + "proofread_connections_783.feather?download=1",
        "24f960ae3e7d4f8cd30db3b62e99fb5179cc3d1e76d8c155bfb441e9737d3faf",
    ),
    "flywire-annotations-v2.1.0.tsv": (
        ANN + "Supplemental_file1_neuron_annotations.tsv",
        "30be6c73975a70c56d930e27911f36455d3886e15abf383b78edd2a5d679e0b6",
    ),
    "desikan-centres.json": (
        ATLAS + "Desikan_space-MNI152NLin6_res-2x2x2.json",
        "06e383a8da49f535b98b871ac711e1576c5cf550ecc0ad9e5849476569655e51",
    ),
    "desikan-klein-centres.json": (
        ATLAS + "DesikanKlein_space-MNI152NLin6_res-2x2x2.json",
        "be242903c1ae7f4224db608a0e50d600e8450a2cc49c1733bb421d49a1165a7f",
    ),
    "enigma-structural.csv": (
        HCP + "strucMatrix_with_sctx.csv",
        "ee3825eed9d83786fbfa4804c13c78ef4b94267ad48b517e2a732f2c05300634",
    ),
    "enigma-labels.csv": (
        HCP + "strucLabels_with_sctx.csv",
        "331333840228ccb9489d7b63f6d12c08bef9ee12ec0fbe95e27b7d86759ce97a",
    ),
    "aal3.tar.gz": (
        "https://www.gin.cnrs.fr/wp-content/uploads/AAL3v1_for_SPM12.tar.gz",
        "0bf8d134ba7a29110205c05babd0ada02c626946b8cd70ae2b008cea8f64d37f",
    ),
    "smith70.nii.gz": (
        "https://www.fmrib.ox.ac.uk/datasets/brainmap+rsns/rsn70.nii.gz",
        "18574ee83c2ca203eae1badd100fd43f5aebce36fc96feb4736d663c02f08535",
    ),
    "desikan-volume.nii.gz": (
        ATLAS.replace("Metadata-json/", "")
        + "Desikan_space-MNI152NLin6_res-2x2x2.nii.gz",
        "c82866702cdafed74e053f5dca193f95c180d49693a0f38537bb2307ad932c5d",
    ),
    "klein-volume.nii.gz": (
        ATLAS.replace("Metadata-json/", "")
        + "DesikanKlein_space-MNI152NLin6_res-2x2x2.nii.gz",
        "2f6badad0d15495d186978d56caaf193585325ee1109f44b81a74592c0f4cabf",
    ),
    "receptor_data_scale033.csv": (
        PET + "results/receptor_data_scale033.csv",
        "bf3e707fda6004749cec5571dc0720e12f8895c5827642e1f690787b0ff095e2",
    ),
    "receptor_data_scale400.csv": (
        PET + "results/receptor_data_scale400.csv",
        "d3fc11edfa5d0fb12723fea4548d6f27c662d9728dfde725b4c818a00182cb0a",
    ),
    "receptor_names_pet.npy": (
        PET + "data/receptor_names_pet.npy",
        "82c22479f1ecba401de9ce80c7808c26e75643f2dddbd4e0d1e345c10496d712",
    ),
}
for register in ("hcp_surface_sources.json", "schaefer_volume_sources.json"):
    entries = json.loads((Path(__file__).with_name(register)).read_text())
    SOURCES.update(
        {
            n: v
            for n, v in entries.items()
            if not n.endswith("_conte69.csv") or n == "glasser_360_conte69.csv"
        }
    )
DEEP = {
    "accumb": ("accumbens", 26, 58),
    "amyg": ("amygdala", 18, 54),
    "caud": ("caudate", 11, 50),
    "hippo": ("hippocampus", 17, 53),
    "pal": ("pallidum", 13, 52),
    "put": ("putamen", 12, 51),
    "thal": ("thalamus", 10, 49),
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_sources(download):
    for name, (url, expected) in SOURCES.items():
        path = SOURCE / name
        candidate = path if path.exists() else path.with_suffix(path.suffix + ".part")
        if not candidate.exists():
            if not download:
                raise FileNotFoundError(f"Missing {name}. Rebuild with --download")
            with urlopen(url, timeout=180) as response, candidate.open("wb") as file:
                copyfileobj(response, file, 1024 * 1024)
        if (
            name == "aal3.tar.gz"
            and digest(candidate)
            == "b37b2558811765b475a350839b79703d880dd81c17ce11d88bba1221ec3768a7"
        ):
            candidate.write_bytes(gzip.decompress(candidate.read_bytes()))
        if digest(candidate) != expected:
            raise ValueError(f"Source checksum mismatch for {name}")
        if candidate != path:
            candidate.replace(path)
    for name in ("human-sc.npy", "human-labels.xlsx"):
        if digest(SOURCE / name) != HASHES[name]:
            raise ValueError(f"Original cortical source changed: {name}")


def human_anatomy():
    labels = cortical_labels()
    original = np.load(SOURCE / "human-sc.npy")
    source_labels = (SOURCE / "enigma-labels.csv").read_text().strip().split(",")
    source = np.loadtxt(SOURCE / "enigma-structural.csv", delimiter=",")
    source = np.where(source != 0, np.logaddexp(0, source), 0.0)
    deep_labels = [(side, entry[0]) for side in ("L", "R") for entry in DEEP.values()]
    lookup = [f"{side}_{name}" for side, name in labels] + [
        side + key for side in ("L", "R") for key in DEEP
    ]
    if (
        set(lookup) != set(source_labels)
        or len(set(lookup)) != 82
        or source.shape != (82, 82)
    ):
        raise ValueError(
            "HCP labels do not match the cortical register and deep nuclei"
        )
    order = [source_labels.index(label) for label in lookup]
    merged = source[np.ix_(order, order)].copy()
    merged[:68, :68] = 0
    deep_edges = np.count_nonzero(np.triu(merged, 1))
    # Sources use different units. Match their median positive weights before row normalisation.
    merged /= np.median(merged[merged > 0])
    merged[:68, :68] = original / np.median(original[original > 0])
    np.fill_diagonal(merged, 0)
    if not np.allclose(merged, merged.T) or not (merged[68:].sum(1) > 0).all():
        raise ValueError("Human atlas failed symmetry or connectivity checks")
    named = json.loads((SOURCE / "desikan-centres.json").read_text())["rois"]
    numeric = json.loads((SOURCE / "desikan-klein-centres.json").read_text())["rois"]
    centres = {}
    for roi in named.values():
        if not roi["center"] or roi["label"][:2] not in ("L_", "R_"):
            continue
        side, name = roi["label"].split("_", 1)
        name = re.sub(r"_(cortex|gyrus|lobule)$", "", name)
        name = re.sub("[^a-z]", "", name.lower()).replace(
            "bankssuperiortemporalsulcus", "bankssts"
        )
        centres[side, name] = roi["center"]
    for side, idx in (("L", 0), ("R", 1)):
        centres[side, "insula"] = numeric[str((1035, 2035)[idx])]["center"]
        for name, left, right in DEEP.values():
            centres[side, name] = numeric[str((left, right)[idx])]["center"]
    labels += deep_labels
    return labels, merged, np.array([centres[key] for key in labels]), int(deep_edges)


def fly_connections(ids):
    cols = ["pre_pt_root_id", "post_pt_root_id", "syn_count"]
    table = feather.read_table(
        SOURCE / "proofread_connections_783.feather", columns=cols, memory_map=True
    )
    postings, pres, counts = [np.empty(table.num_rows, np.int32) for _ in range(3)]
    start = 0
    for chunk in table.to_batches(max_chunksize=262144):
        stop = start + len(chunk)
        for out, key in ((pres, 0), (postings, 1)):
            # Signed/unsigned mixtures promote these 60-bit IDs to inexact float64 in searchsorted.
            roots = chunk.column(key).to_numpy().astype(ids.dtype, copy=False)
            ix = np.searchsorted(ids, roots)
            if (ix == FLY).any() or not np.array_equal(ids[ix], roots):
                raise ValueError("Unregistered source or target")
            out[start:stop] = ix
        counts[start:stop] = chunk.column(2).to_numpy()
        start = stop
    if counts.min() < 1 or counts.sum(dtype=np.int64) != 54492922:
        raise ValueError("Proofread synapse count differs from the pinned release")
    graph = sparse.csr_matrix((counts, (postings, pres)), shape=(FLY, FLY))
    return graph, table.num_rows


def rows_normalized(matrix, gain):
    den = np.asarray(abs(matrix).sum(1)).ravel()
    return matrix.multiply((gain / np.maximum(den, 1.0e-12))[:, None]).tocsr()


def build(output):
    ids = np.sort(np.load(SOURCE / "proofread_root_ids_783.npy"))
    with (SOURCE / "flywire-annotations-v2.1.0.tsv").open(encoding="utf8") as file:
        rows = sorted(
            csv.DictReader(file, delimiter="\t"), key=lambda r: int(r["root_id"])
        )
    if len(np.unique(ids)) != FLY or not np.array_equal(
        ids, [int(r["root_id"]) for r in rows]
    ):
        raise ValueError("Every proofread neuron needs exactly one annotation row")
    labels, human, human_xyz, deep_edges = human_anatomy()
    from human_atlases import extend

    labels, human, human_xyz, human_atlases = extend(
        SOURCE, labels, human, human_xyz, DEEP
    )
    from cortical_maps import incorporate

    nbase = len(labels)
    labels, human, human_xyz, surface_info, p400 = incorporate(
        SOURCE, labels, human, human_xyz, human_atlases
    )
    human_atlases["surface"] = surface_info
    receptor_names = np.load(SOURCE / "receptor_names_pet.npy").tolist()

    def standardize(name):
        a = np.loadtxt(SOURCE / name, delimiter=",")
        if not np.isfinite(a).all() or (a.std(0) == 0).any():
            raise ValueError("Invalid PET maps")
        return np.clip((a - a.mean(0)) / a.std(0), -2, 2)

    receptors = np.zeros((len(labels), len(receptor_names)), np.float32)
    receptors[:68] = standardize("receptor_data_scale033.csv")
    receptors[-1000:] = p400 @ standardize("receptor_data_scale400.csv")
    np.save(output / "receptors.npy", receptors)
    human_atlases["molecular"] = dict(
        names=receptor_names, direct_cortical=68, projected_cortical=1000
    )
    field = lambda key: np.array([r[key] for r in rows])
    side, group, cls, sub, hb = (
        field(key)
        for key in (
            "side",
            "super_class",
            "cell_class",
            "cell_sub_class",
            "hemibrain_type",
        )
    )
    nt = field("top_nt")
    coords = np.empty((FLY, 3), np.float32)
    anchored = 0
    for i, row in enumerate(rows):
        prefix = "soma" if all(row["soma_" + axis] for axis in "xyz") else "pos"
        anchored += int(prefix == "pos")
        coords[i] = [
            float(row[prefix + "_" + axis]) * scale
            for axis, scale in zip("xyz", (0.004, 0.004, 0.04))
        ]
    del rows
    # Input/output channels are explicit modeling choices at the game interface.
    routes = {
        "vision": (np.isin(cls, ["visual", "ocellar"]), ("pericalcarine", "lingual")),
        "hearing": (sub == "auditory", ("transversetemporal", "Thal_MGN")),
        "touch": ((cls == "mechanosensory") & (sub != "auditory"), ("postcentral",)),
        "stride": (
            group == "ascending",
            ("precentral", "postcentral", "Cerebellum_4_5", "Red_N"),
        ),
        "fast_injury": (
            np.isin(sub, ["head bristle", "eye bristle"]),
            ("thalamus", "Thal_VPL", "postcentral", "insula"),
        ),
        "soreness": (group == "ascending", ("insula", "caudalanteriorcingulate")),
        "warmth": (cls == "MBON", ("medialorbitofrontal", "accumbens")),
        "unease": (cls == "DAN", ("amygdala", "rostralanteriorcingulate")),
        "curiosity": (cls == "Kenyon_Cell", ("hippocampus", "superiorparietal")),
        "startle": (
            group == "descending",
            ("amygdala", "thalamus", "LC", "precentral"),
        ),
        "reward": (cls == "gustatory", ("accumbens", "VTA", "medialorbitofrontal")),
        "loss": (cls == "MBON", ("hippocampus", "rostralanteriorcingulate")),
        "aversion": (cls == "DAN", ("insula", "amygdala")),
    }
    channels = {}
    to_human, from_fly = [], []
    view_bridges = []
    for channel, (cells, parcels) in routes.items():
        fly = np.flatnonzero(cells).astype(np.int32)
        human_idx = np.array(
            [i for i, (_, name) in enumerate(labels) if name in parcels], np.int32
        )
        if not fly.size or not human_idx.size:
            raise ValueError("Unmapped pathway " + channel)
        channels[channel] = (fly, human_idx)
        for h in human_idx:
            matches = fly[side[fly] == {"L": "left", "R": "right"}[labels[h][0]]]
            if not matches.size:
                raise ValueError("Unmapped hemisphere in " + channel)
            to_human.append(np.full(len(matches), h, np.int32))
            from_fly.append(matches)
            near = np.median(coords[matches], axis=0)
            representative = matches[
                np.argmin(np.linalg.norm(coords[matches] - near, axis=1))
            ]
            view_bridges.append([int(representative), int(h), channel])
    pairs = (np.concatenate(to_human), np.concatenate(from_fly))
    cross = sparse.csr_matrix(
        (np.ones(len(pairs[0]), np.float32), pairs), shape=(len(labels), FLY)
    )
    raw, source_rows = fly_connections(ids)
    fly_edges, synapses = raw.nnz, int(raw.sum(dtype=np.int64))
    degree_in = np.diff(raw.indptr)
    degree_out = np.bincount(raw.indices, minlength=FLY)
    epg = np.flatnonzero(np.isin(hb, ["EPG", "EPGt"]))
    relay = np.flatnonzero(
        np.isin(hb, ["EPG", "EPGt", "PEN_a(PEN1)", "PEN_b(PEN2)", "PEG"])
    )
    subset = raw[relay][:, relay].T.toarray().astype(float)
    subset /= np.maximum(subset.sum(1, keepdims=True), 1)
    e = np.searchsorted(relay, epg)
    ring = subset[np.ix_(e, e)] + subset[e] @ subset[:, e]
    ring += ring.T.copy()
    d = np.maximum(ring.sum(1), 1e-12) ** -0.5
    _, vec = np.linalg.eigh(d[:, None] * ring * d)
    angle = np.arctan2(vec[:, -3], vec[:, -2])
    angle = ((angle - angle[0]) * (1 if np.sin(angle[1] - angle[0]) >= 0 else -1)) % (
        2 * np.pi
    )
    fly_net = raw.astype(np.float32)
    del raw
    fly_net = rows_normalized(fly_net, 0.78)
    sign = np.ones(FLY, np.float32)
    sign[np.isin(nt, ["glutamate", "gaba"])] = -1
    sign[np.isin(nt, ["dopamine", "serotonin", "octopamine", ""])] = 0.35
    fly_net.data *= sign[fly_net.indices]
    human_net = rows_normalized(sparse.csr_matrix(human, dtype=np.float32), 0.78)
    joint = sparse.bmat(
        [
            [fly_net, rows_normalized(cross.T, 0.20)],
            [rows_normalized(cross, 0.20), human_net],
        ],
        format="csr",
    )
    joint.sort_indices()
    n = FLY + len(labels)
    if (
        joint.shape != (n, n)
        or not np.isfinite(joint.data).all()
        or (joint.data == 0).any()
    ):
        raise ValueError("Invalid joint dynamics")
    np.save(output / "row.npy", joint.indptr.astype(np.int32, copy=False))
    np.save(output / "column.npy", joint.indices.astype(np.int32, copy=False))
    np.save(output / "weight.npy", joint.data.astype(np.float32, copy=False))
    np.save(output / "roots.npy", ids)
    np.savez(
        output / "inputs.npz",
        epg=epg,
        phase=angle.astype(np.float32),
        **{
            channel + "_" + suffix: values[i]
            for channel, values in channels.items()
            for i, suffix in enumerate(("fly", "human"))
        },
    )
    xyz = np.vstack([coords, human_xyz]).astype("<f4")
    if not np.isfinite(xyz).all():
        raise ValueError("Missing anatomical position")
    xyz.tofile(output / "coordinates.bin")
    a, b = np.nonzero(np.triu(human, 1))
    weight = human[a, b]
    samples = []
    for mask in (
        b < nbase,
        (a >= nbase) & (b < nbase + 360),
        a >= nbase + 360,
        (a < nbase) & (b >= nbase),
        (a < nbase + 360) & (b >= nbase + 360),
    ):
        ix = np.flatnonzero(mask)
        samples.extend(ix[np.argsort(weight[ix])[-80:]].tolist())
    edge_view = [
        [int(a[i]), int(b[i]), round(float(weight[i]), 7)] for i in sorted(set(samples))
    ]
    meta = dict(
        version="fafb-v783-human-multiscale-v2",
        fly_cells=FLY,
        human_regions=len(labels),
        cortical=68,
        subcortical=len(DEEP) * 2,
        human_atlases=human_atlases,
        fly_pairs=fly_edges,
        fly_synapses=synapses,
        source_edge_rows=source_rows,
        fly_without_input=int((degree_in == 0).sum()),
        fly_without_output=int((degree_out == 0).sum()),
        human_pairs=len(weight),
        deep_pairs=deep_edges,
        bridge_pairs=cross.nnz,
        joint_edges=joint.nnz,
        heading_cells=len(epg),
        soma_positions=FLY - anchored,
        anchor_positions=anchored,
        human_labels=[list(pair) for pair in labels],
        human_edges=edge_view,
        bridge_examples=view_bridges,
        channels={k: [len(f), len(h)] for k, (f, h) in channels.items()},
        sources={k: {"url": url, "sha256": sha} for k, (url, sha) in SOURCES.items()},
        files={p.name: digest(p) for p in sorted(output.iterdir())},
    )
    (output / "manifest.json").write_text(
        json.dumps(meta, separators=(",", ":")), encoding="utf8"
    )
    print({k: v for k, v in meta.items() if isinstance(v, (int, str))}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    prepare_sources(args.download)
    with tempfile.TemporaryDirectory(dir=BASE) as staging:
        staging = Path(staging)
        build(staging)
        # Publish only a verified complete asset set; immutable release directories are reusable.
        if OUTPUT.exists():
            if (staging / "manifest.json").read_bytes() != (
                OUTPUT / "manifest.json"
            ).read_bytes():
                raise RuntimeError(
                    "Versioned graph already exists with different content"
                )
        else:
            os.replace(staging, OUTPUT)
