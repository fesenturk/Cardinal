"""Integrate HCP-MMP and multiresolution Schaefer maps without multiplying counts across scales."""

import tarfile
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np


def symmetric_scale(a):
    scale = np.maximum(a.sum(1), 1.0e-9) ** -0.5
    return scale[:, None] * a * scale[None, :]


def overlaps(a, b, na, nb):
    valid = (a > 0) & (b > 0)
    return np.bincount(
        ((a[valid] - 1) * nb + b[valid] - 1).astype(np.int64), minlength=na * nb
    ).reshape(na, nb)


def incorporate(source, labels, base, centres, info):
    n0 = len(labels)
    ng = 360
    nf = 1000
    glass = slice(n0, n0 + ng)
    fine = slice(n0 + ng, n0 + ng + nf)
    size = fine.stop
    full = np.zeros((size, size), np.float32)
    full[:n0, :n0] = base

    def data(stem):
        return np.loadtxt(source / (stem + ".csv"), delimiter=",")

    def names(n):
        return [
            r.split()[1]
            for r in (source / f"schaefer{n}-labels.txt").read_text().splitlines()
            if r.strip()
        ]

    def hcp(a):
        ids = (
            (source / ("strucLabels_with_sctx_" + a + ".csv"))
            .read_text()
            .strip()
            .split(",")
        )
        weights = data("strucMatrix_with_sctx_" + a)
        if (
            weights.shape != (len(ids), len(ids))
            or not np.isfinite(weights).all()
            or not np.allclose(weights, weights.T)
        ):
            raise ValueError("Invalid HCP atlas " + a)
        # ENIGMA publishes log-scaled tract strengths. A weak measured edge can be
        # negative on that scale. Softplus gives a positive model gain for every edge.
        return ids, np.where(weights != 0, np.logaddexp(0, weights), 0.0)

    gnames, gw = hcp("glasser_360")
    dnames = (source / "enigma-labels.csv").read_text().strip().split(",")[-14:]
    if gnames[-14:] != dnames:
        raise ValueError("Subcortical order differs")
    deep = np.arange(68, 82)
    gi = np.arange(glass.start, glass.stop)
    fi = np.arange(fine.start, fine.stop)
    # ENIGMA release indexes are 1-based in the left-then-right connectivity label order.
    surf = np.concatenate(
        [
            nib.load(source / ("conte69_32k_" + h + ".gii")).agg_data("pointset")
            for h in ("lh", "rh")
        ]
    )
    g = data("glasser_360_conte69").astype(np.int32)
    sides = np.where(np.arange(len(g)) < len(g) // 2, "L", "R")
    expected = np.array(["M"] + [s.split("_", 1)[0] for s in gnames[:ng]])
    mismatched = (g > 0) & (sides != expected[g])
    count_mismatch = int(mismatched.sum())
    g[mismatched] = 0

    def mean_coords(x, indices, n):
        counts = np.bincount(indices, minlength=n + 1)[1:]
        if (counts == 0).any():
            raise ValueError("Missing anatomical positions")
        return np.column_stack(
            [
                np.bincount(indices, weights=x[:, k], minlength=n + 1)[1:] / counts
                for k in range(3)
            ]
        )

    gc = mean_coords(surf, g, ng)
    gn = [(k.split("_", 1)[0], "HCP " + k.split("_", 1)[1]) for k in gnames[:ng]]
    fnames = names(nf)
    fn = [("L" if "_LH_" in k else "R", "S1000 " + k.split("H_", 1)[1]) for k in fnames]
    image = nib.load(source / "schaefer1000-mni.nii.gz")
    vol = np.asarray(image.dataobj, dtype=np.int32)
    vox = np.array(np.nonzero(vol)).T
    fc = mean_coords(nib.affines.apply_affine(image.affine, vox), vol[tuple(vox.T)], nf)
    allidx = np.r_[gi, deep]
    structural = symmetric_scale(gw)
    full[np.ix_(allidx, allidx)] += 0.70 * structural
    scale_info = {}
    projection400 = None
    for n in (100, 200, 300, 400):
        region_names, w = hcp("schaefer_" + str(n))
        if region_names != names(n) + dnames:
            raise ValueError("Schaefer-HCP label alignment failed at " + str(n))
        coarse = nib.load(source / f"schaefer{n}-mni.nii.gz")
        if coarse.shape != image.shape or not np.allclose(coarse.affine, image.affine):
            raise ValueError("Atlas grids differ")
        count = overlaps(vol, np.asarray(coarse.dataobj, dtype=np.int32), nf, n).astype(
            np.float32
        )
        if (count.sum(0) == 0).any() or (count.sum(1) == 0).any():
            raise ValueError("Incomplete Schaefer overlap")
        if n == 400:
            projection400 = count / count.sum(1)[:, None]
        p = count / np.sqrt(count.sum(1)[:, None] * count.sum(0)[None, :])
        s = symmetric_scale(w)
        full[fine, fine] += 0.16 * p @ s[:n, :n] @ p.T
        links = 0.16 * p @ s[:n, n:]
        full[np.ix_(fi, deep)] += links
        full[np.ix_(deep, fi)] += links.T
        scale_info[str(n)] = dict(
            regions=n, structural_pairs=int(np.count_nonzero(np.triu(w, 1)))
        )

    def couple(a, b, count):
        normalized = count / np.maximum(count.sum(1, keepdims=True), 1)
        normalized[normalized < 0.08] = 0
        # Keep the observed overlap for each retained link.
        reverse = count / np.maximum(count.sum(0, keepdims=True), 1)
        weight = 0.26 * np.sqrt(normalized * reverse)
        full[np.ix_(a, b)] += weight
        full[np.ix_(b, a)] += weight.T
        return int(np.count_nonzero(weight))

    v = np.rint(nib.affines.apply_affine(np.linalg.inv(image.affine), surf)).astype(int)
    valid = np.all((v >= 0) & (v < np.array(vol.shape)), axis=1)
    sampled = np.zeros(len(g), np.int32)
    sampled[valid] = vol[tuple(v[valid].T)]
    gs = couple(gi, fi, overlaps(g, sampled, ng, nf))
    with tarfile.open(source / "aal3.tar.gz") as tf:
        aal = nib.Nifti1Image.from_bytes(tf.extractfile("./AAL3/AAL3v1.nii").read())
    aval = np.asarray(
        resample_from_to(aal, (image.shape, image.affine), order=0).dataobj,
        dtype=np.int32,
    )
    assign = np.zeros(int(aval.max()) + 1, np.int32)
    for p in info["registry"]:
        assign[p["id"]] = p["node"] + 1
    sa = couple(fi, np.arange(n0), overlaps(vol, assign[aval], nf, n0))
    np.fill_diagonal(full, 0)
    if not (full.sum(1) > 0).all() or not np.allclose(full, full.T, atol=1.0e-5):
        raise ValueError("Disconnected or asymmetric cortical model")
    notes = dict(
        glasser_parcels=ng,
        glasser_structural_pairs=int(np.count_nonzero(np.triu(gw, 1))),
        schaefer_fine=nf,
        hcp_scales=scale_info,
        glasser_schaefer_overlap_pairs=gs,
        schaefer_aal_overlap_pairs=sa,
        excluded_contralateral_surface_vertices=count_mismatch,
    )
    return labels + gn + fn, full, np.vstack((centres, gc, fc)), notes, projection400
