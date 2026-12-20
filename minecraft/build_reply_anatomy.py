"""Rebuild the reply viewer's compact 3D atlas from the pinned anatomical sources.

Run with the project's NumPy, nibabel and Cardinal dependencies. Add --download
to fetch the FlyWire mesh archive if absent. The running viewer only needs JSON.
"""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_region_activity import HEMISPHERES, _fly_name
from cardinal_human_circuit import HASHES as H01_HASHES

ATLAS = ROOT / "artifacts/cardinal-world/connectomes/fafb-v783-human-multiscale-v2"
SOURCE = ATLAS.parent / "sources"
ARCHIVE = "JFRC2NP.surf.fw.zip"
MESH_URL = (
    "https://raw.githubusercontent.com/navis-org/fafbseg-py/master/fafbseg/data/"
    + ARCHIVE
)
MESH_SHA256 = "75637dc4aee119211ab20788da0cb6c5a0495cc4bdaf9ae09cd17a7a44cf34b1"


def check(path, checksum):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Unexpected anatomical source: {path.name}")


def append_points(group, xyz, region):
    group["points"].extend(
        [x, y, z, int(region)] for x, y, z in xyz.astype(float).round(2).tolist()
    )


def append_mesh(group, vertices, faces, region, max_vertices):
    # Cluster nearby vertices; retain the orientation and connectivity of the
    # source faces. Never triangulate arbitrary points from separate structures.
    origin = vertices.min(axis=0)
    width = np.ptp(vertices, axis=0).max() / 40
    while True:
        bins = np.floor((vertices - origin) / width).astype(np.int32)
        _, mapping, counts = np.unique(
            bins, axis=0, return_inverse=True, return_counts=True
        )
        mapping = mapping.reshape(-1)
        if len(counts) <= max_vertices:
            break
        width *= 1.12
    centers = np.column_stack(
        [np.bincount(mapping, weights=axis) / counts for axis in vertices.T]
    )
    triangles = mapping[faces]
    ordered = np.sort(triangles, axis=1)
    keep = np.all(np.diff(ordered, axis=1) != 0, axis=1)
    _, indices = np.unique(ordered[keep], axis=0, return_index=True)
    offset = len(group["points"])
    append_points(group, centers, region)
    group["triangles"].extend((triangles[keep][indices] + offset).tolist())


def fly_geometry(download):
    path = SOURCE / ARCHIVE
    if not path.exists() and download:
        with urlopen(MESH_URL, timeout=30) as stream:
            blob = stream.read(1081525)
        if len(blob) != 1081524:
            raise ValueError("Unexpected FlyWire mesh archive length")
        path.write_bytes(blob)
    check(path, MESH_SHA256)
    with np.load(ATLAS / "reply-neuropils.npz", allow_pickle=False) as archive:
        labels = [
            v
            for v in archive["names"].tolist()
            if v not in ("UNASGD", "No recorded output")
        ]
    group = dict(
        unit="µm",
        source="FlyWire FAFB14.1 · Ito neuropil boundaries transformed to FlyWire space",
        references=[
            "https://doi.org/10.5281/zenodo.10567",
            "https://fafbseg-py.readthedocs.io/en/latest/source/generated/fafbseg.flywire.get_neuropil_volumes.html",
        ],
        names=[_fly_name(v) for v in labels],
        points=[],
        triangles=[],
    )
    with ZipFile(path) as archive:
        for i, label in enumerate(labels):
            header, body = archive.read(label + ".ply").split(b"end_header\n", 1)
            fields = header.decode("ascii").splitlines()
            if (
                "format binary_little_endian 1.0" not in fields
                or "property list int int vertex_indices" not in fields
            ):
                raise ValueError("Unexpected FlyWire triangular mesh encoding")
            n, m = (
                int(re.search(rb"element " + key + rb" (\d+)", header)[1])
                for key in (b"vertex", b"face")
            )
            xyz = np.frombuffer(body, "<f4", n * 3).reshape(-1, 3) / 1000.0
            raw = np.frombuffer(body, "<i4", m * 4, n * 12).reshape(-1, 4)
            if not np.all(raw[:, 0] == 3) or len(body) != n * 12 + m * 16:
                raise ValueError("Unexpected FlyWire mesh dimensions")
            append_mesh(group, xyz, raw[:, 1:], i, 120)
    return group


def human_geometry(manifest, rng):
    labels = [tuple(entry) for entry in manifest["human_labels"]]
    sources = manifest["sources"]
    files = (
        "conte69_32k_lh.gii",
        "conte69_32k_rh.gii",
        "glasser_360_conte69.csv",
        "strucLabels_with_sctx_glasser_360.csv",
        "schaefer1000-labels.txt",
        "schaefer1000-mni.nii.gz",
        "aal3.tar.gz",
        "desikan-centres.json",
        "desikan-volume.nii.gz",
    )
    for name in files:
        check(SOURCE / name, sources[name]["sha256"])
    group = dict(
        unit="mm",
        source="Conte69 cortical surface and registered atlas parcel locations",
        references=[sources[name]["url"] for name in files],
        names=[
            HEMISPHERES[side] + " " + name.replace("_", " ") for side, name in labels
        ],
        points=[],
        triangles=[],
    )
    index = {label: i for i, label in enumerate(labels)}
    surface_ids = np.loadtxt(SOURCE / "glasser_360_conte69.csv", dtype=np.int32)
    glasser_names = (
        (SOURCE / "strucLabels_with_sctx_glasser_360.csv")
        .read_text()
        .strip()
        .split(",")[:360]
    )
    for i, hemi in enumerate(("lh", "rh")):
        data = nib.load(SOURCE / f"conte69_32k_{hemi}.gii")
        xyz = data.agg_data("pointset")
        append_mesh(group, xyz, data.agg_data("triangle"), -1, 1150)
        ids = surface_ids[i * len(xyz) : (i + 1) * len(xyz)]
        for code in np.unique(ids[ids > 0]):
            side, name = glasser_names[code - 1].split("_", 1)
            if side != ("L", "R")[i]:
                continue
            points = xyz[ids == code]
            append_points(
                group,
                points[rng.choice(len(points), min(len(points), 12), replace=False)],
                index[side, "HCP " + name],
            )

    def volume_points(image, codes, limit):
        volume = np.asanyarray(image.dataobj)
        coordinates = np.column_stack(np.nonzero(volume))
        values = volume[tuple(coordinates.T)]
        sort = np.argsort(values, kind="stable")
        voxels = coordinates[sort]
        codes_in_file, starts, counts = np.unique(
            values[sort], return_index=True, return_counts=True
        )
        for code, start, count in zip(codes_in_file, starts, counts):
            if code in codes:
                subset = voxels[
                    start + rng.choice(count, min(count, limit), replace=False)
                ]
                append_points(
                    group, nib.affines.apply_affine(image.affine, subset), codes[code]
                )

    # Each atlas uses its own registered native affine. Overlapping atlas
    # parcellations remain separate rather than forcing a single parcel label.
    schaefer_names = [
        s.split()[1]
        for s in (SOURCE / "schaefer1000-labels.txt").read_text().splitlines()
    ]
    schaefer_codes = {
        i + 1: index["L" if "_LH_" in s else "R", "S1000 " + s.split("H_", 1)[1]]
        for i, s in enumerate(schaefer_names)
    }
    volume_points(nib.load(SOURCE / "schaefer1000-mni.nii.gz"), schaefer_codes, 4)
    with tarfile.open(SOURCE / "aal3.tar.gz") as archive:
        image = nib.Nifti1Image.from_bytes(
            archive.extractfile("./AAL3/AAL3v1.nii").read()
        )
    volume_points(
        image, {r["id"]: r["node"] for r in manifest["human_atlases"]["registry"]}, 24
    )
    desikan = {}
    for key, record in json.loads((SOURCE / "desikan-centres.json").read_text())[
        "rois"
    ].items():
        name = record["label"]
        if name.startswith(("L_", "R_")):
            side, part = name.split("_", 1)
            part = re.sub(r"_(cortex|gyrus|lobule)$", "", part)
            part = re.sub("[^a-z]", "", part.lower()).replace(
                "bankssuperiortemporalsulcus", "bankssts"
            )
            if (side, part) in index:
                desikan[int(key)] = index[side, part]
    volume_points(nib.load(SOURCE / "desikan-volume.nii.gz"), desikan, 24)
    # Preserve all registered locations, including deep nuclei represented by
    # an atlas center when we have no separately labeled volume for that node.
    xyz = np.fromfile(ATLAS / "coordinates.bin", dtype="<f4").reshape(-1, 3)[
        manifest["fly_cells"] :
    ]
    for i, center in enumerate(xyz):
        append_points(group, center[None, :], i)
    return group


def tissue_geometry(rng):
    path = SOURCE / "h01-somas-c3" / "metadata.npz"
    check(path, H01_HASHES["metadata.npz"])
    with np.load(path, allow_pickle=False) as data:
        labels, xyz = data["layers"], data["positions"].astype(np.float64)
    # The table is indexed in the C3 segmentation's finest voxel grid.
    xyz *= [0.008, 0.008, 0.033]
    group = dict(
        unit="µm",
        source="H01 temporal cortex · sampled cell bodies and cortical layers",
        references=[
            "https://h01-release.storage.googleapis.com/data.html",
            "https://storage.googleapis.com/h01-release/data/20210601/c3/info",
        ],
        names=sorted(set(labels) - {"unknown", "unclassified"}),
        points=[],
        triangles=[],
    )
    for name in sorted(set(labels)):
        points = xyz[labels == name]
        chosen = rng.choice(len(points), min(len(points), 280), replace=False)
        region = group["names"].index(name) if name in group["names"] else -1
        append_points(group, points[chosen], region)
    return group


def build(download=False):
    manifest = json.loads((ATLAS / "manifest.json").read_text())
    check(ATLAS / "coordinates.bin", manifest["files"]["coordinates.bin"])
    rng = np.random.default_rng(783)
    return {
        "version": 1,
        "groups": {
            "fly": fly_geometry(download),
            "human": human_geometry(manifest, rng),
            "h01": tissue_geometry(rng),
        },
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--download", action="store_true")
    result = build(args.parse_args().download)
    output = ROOT / "cardinal_reply_anatomy.json"
    output.write_text(
        json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    for name, group in result["groups"].items():
        print(
            name, len(group["points"]), "points,", len(group["triangles"]), "triangles"
        )
