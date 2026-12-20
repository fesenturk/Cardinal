"""Register the complete non-empty AAL3v1 atlas and Oxford's 70 resting-state maps in MNI space."""

import gzip
import io
import json
import re
import tarfile
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.ndimage import map_coordinates, distance_transform_edt


def extend(source, labels, structural, xyz, deep_codes):
    with tarfile.open(source / "aal3.tar.gz") as tar:
        nii = nib.Nifti1Image.from_bytes(tar.extractfile("./AAL3/AAL3v1.nii").read())
        names = {
            int(line.split()[0]): line.split()[1]
            for line in tar.extractfile("./AAL3/AAL3v1.nii.txt")
            .read()
            .decode()
            .splitlines()
            if line.strip()
        }
    atlas = np.asarray(nii.dataobj, dtype=np.int32)
    parcel_ids = np.unique(atlas[atlas > 0])
    if len(parcel_ids) != 166:
        raise ValueError("Expected all 166 populated AAL3v1 parcels")
    smith = nib.load(source / "smith70.nii.gz")
    if smith.shape[-1] != 70:
        raise ValueError("Incomplete Smith component maps")
    voxel = np.array(np.nonzero(atlas > 0))
    values = atlas[tuple(voxel)]
    world = nib.affines.apply_affine(nii.affine, voxel.T)
    points = nib.affines.apply_affine(np.linalg.inv(smith.affine), world).T
    # Sample each small ROI at its own voxel centres, even if the functional map is coarser.
    counts = np.bincount(values, minlength=max(parcel_ids) + 1)[parcel_ids]
    data = smith.get_fdata(dtype=np.float32)
    fingerprint = np.empty((len(parcel_ids), 70), np.float32)
    for k in range(70):
        sampled = map_coordinates(
            data[..., k], points, order=1, mode="constant", cval=0, prefilter=False
        )
        fingerprint[:, k] = (
            np.bincount(values, weights=sampled, minlength=max(parcel_ids) + 1)[
                parcel_ids
            ]
            / counts
        )
    norms = np.linalg.norm(fingerprint, axis=1)
    covered = norms > 1.0e-8
    normalized = fingerprint / np.maximum(norms[:, None], 1.0e-8)
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, 0)
    # Use mutual or one-sided top-five positive fingerprint matches per covered parcel.
    # These functional-affinity edges are explicitly distinguishable from MRI tracts.
    top = np.argsort(similarity, axis=1)[:, -5:]
    affinity = np.zeros_like(similarity)
    for i, cols in enumerate(top):
        affinity[i, cols] = np.maximum(similarity[i, cols], 0)
    affinity = np.maximum(affinity, affinity.T)

    def aligned(name):
        image = nib.load(source / name)
        return np.asarray(
            resample_from_to(image, (atlas.shape, nii.affine), order=0).dataobj,
            dtype=np.int32,
        )

    dk = aligned("desikan-volume.nii.gz")
    dk_deep = aligned("klein-volume.nii.gz")
    coarse = np.full(atlas.shape, -1, np.int16)
    lookup = json.loads((source / "desikan-centres.json").read_text())["rois"]
    for key, region in lookup.items():
        text = region["label"]
        if text[:2] not in ("L_", "R_"):
            continue
        side, name = text.split("_", 1)
        name = re.sub(r"_(cortex|gyrus|lobule)$", "", name)
        name = re.sub("[^a-z]", "", name.lower()).replace(
            "bankssuperiortemporalsulcus", "bankssts"
        )
        if (side, name) in labels:
            coarse[dk == int(key)] = labels.index((side, name))
    for side, k in (("L", 0), ("R", 1)):
        coarse[dk_deep == (1035, 2035)[k]] = labels.index((side, "insula"))
        for name, left, right in deep_codes.values():
            coarse[dk_deep == (left, right)[k]] = labels.index((side, name))
    # Exact concept and hemisphere aliases share a state. Other parcellations may
    # overlap spatially; retain that overlap explicitly as a multiscale projection.
    aliases = {
        "N_Acc": "accumbens",
        "Paracentral_Lobule": "paracentral",
        "ParaHippocampal": "parahippocampal",
        "Cingulate_Post": "posteriorcingulate",
    }
    labels = list(labels)
    centres = xyz.tolist()
    original = len(labels)
    indices = []
    summaries = []
    overlaps = []
    for j, p in enumerate(parcel_ids):
        name = names[p]
        side = name[-1] if name.endswith(("_L", "_R")) else "M"
        base = name[:-2] if side != "M" else name
        key = (side, aliases.get(base, base.lower()))
        if key in labels:
            i = labels.index(key)
        else:
            i = len(labels)
            labels.append((side, base))
            centres.append(world[values == p].mean(0).tolist())
        indices.append(i)
        roi_coarse = coarse[tuple(voxel[:, values == p])]
        positive = roi_coarse[roi_coarse >= 0]
        for h, count in enumerate(np.bincount(positive, minlength=original)):
            fraction = count / counts[j]
            if i >= original and fraction >= 0.10:
                overlaps.append((i, h, float(fraction)))
        summaries.append(
            dict(
                id=int(p),
                name=name,
                node=i,
                voxels=int(counts[j]),
                functional_coverage=bool(covered[j]),
            )
        )
    n = len(labels)
    tract = np.zeros((n, n))
    tract[:original, :original] = structural
    functional = np.zeros((n, n))
    functional[np.ix_(indices, indices)] = affinity
    overlap = np.zeros((n, n))
    for i, j, w in overlaps:
        overlap[i, j] = overlap[j, i] = w

    def balanced_prior(matrix, gain):
        # Symmetric strength scaling limits high-degree regional hubs.
        d = np.sqrt(np.maximum(matrix.sum(1), 1.0e-9))
        return gain * matrix / (d[:, None] * d[None, :])

    combined = (
        balanced_prior(tract, 1.0)
        + balanced_prior(functional, 0.28)
        + balanced_prior(overlap, 0.35)
    )
    anatomical_priors = []
    for i in np.flatnonzero(combined.sum(1) == 0):
        j = indices.index(i)
        parcel = parcel_ids[j]
        # Some inferior cerebellar parcels fall outside the functional acquisition.
        # Their nearest labelled boundaries are an anatomical prior, never tractography.
        distance = distance_transform_edt(
            atlas != parcel, sampling=nib.affines.voxel_sizes(nii.affine)
        )
        nearest = np.full(max(parcel_ids) + 1, np.inf)
        np.minimum.at(nearest, values, distance[tuple(voxel)])
        neighbours = sorted(
            (float(nearest[k]), indices[q])
            for q, k in enumerate(parcel_ids)
            if k != parcel and combined[indices[q]].sum() > 0
        )[:2]
        for mm, dest in neighbours:
            combined[i, dest] = combined[dest, i] = 0.028 / (1 + mm / 5.0)
            anatomical_priors.append(
                dict(source=int(i), target=dest, boundary_distance_mm=round(mm, 2))
            )
    if not (combined.sum(1) > 0).all() or len(set(indices)) != len(parcel_ids):
        raise ValueError("A human atlas state is disconnected or duplicated")
    info = dict(
        aal3_parcels=len(indices),
        aal3_new=n - original,
        aal3_aliases=len(indices) - (n - original),
        functional_components=70,
        functional_covered=int(sum(covered)),
        registry=summaries,
        structural_pairs=int(np.count_nonzero(np.triu(tract, 1))),
        functional_pairs=int(np.count_nonzero(np.triu(functional, 1))),
        overlap_pairs=len(overlaps),
        spatial_priors=anatomical_priors,
    )
    return labels, combined, np.asarray(centres), info
