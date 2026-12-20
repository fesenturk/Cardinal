"""Learn recurrent visual synapses from photographs and time-ordered resident eye measurements."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from embodied_policy import features

FOLDER = ROOT / "artifacts/cardinal-world/visual-circuit"
URL = "https://cave.cs.toronto.edu/kriz/cifar-100-binary.tar.gz"
MD5 = "03b5dce01913d631647c71ecec9e9cb8"
H, W, FEATURES, MODES, STYLE, PATCH = 16, 24, 112, 16, 8, 10


def photos(archive):
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, archive)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("CIFAR-100 differs from the publisher's checksum")
    with tarfile.open(archive, "r:gz") as package:

        def member(name):
            return package.extractfile("cifar-100-binary/" + name).read()

        labels = member("fine_label_names.txt").decode().splitlines()

        def read(split):
            raw = np.frombuffer(member(split + ".bin"), np.uint8).reshape(-1, 3074)
            image = torch.from_numpy(raw[:, 2:].copy()).reshape(-1, 3, 32, 32)
            resized = [
                F.interpolate(part.float() / 255, (H, W), mode="area")
                for part in image.split(1000)
            ]
            return torch.cat(resized), torch.from_numpy(raw[:, 1].copy()).long()

        return [s.replace("_", " ") for s in labels], *read("train"), *read("test")


def assemblies(samples, count):
    """Balanced splits require each learned assembly to pool multiple observations."""
    groups = [samples]
    while len(groups) < count:
        parts = []
        for group in groups:
            distances = group - group.mean(0)
            smooth = distances[:, :40]
            direction = torch.linalg.eigh(smooth.T @ smooth)[1][:, -1]
            order = (smooth @ direction).argsort()
            parts.extend(group[sl] for sl in order.tensor_split(2))
        groups = parts
    centers, factors = [], []
    for group in groups:
        mean = group.mean(0)
        _, s, vh = torch.linalg.svd(group - mean, full_matrices=False)
        modes = vh[:STYLE] * (s[:STYLE] / max(1, len(group) - 1) ** 0.5)[:, None]
        centers.append(mean)
        factors.append(F.pad(modes, (0, 0, 0, STYLE - len(modes))))
    return torch.stack(centers), torch.stack(factors), min(map(len, groups))


def patch_synapses(train, test, weights, steps):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inward = nn.Conv2d(3, PATCH, 5, padding=2, padding_mode="replicate").to(device)
    outward = nn.Conv2d(PATCH, 3, 5, padding=2, padding_mode="replicate").to(device)
    opt = torch.optim.AdamW([*inward.parameters(), *outward.parameters()], lr=0.009)

    def predict(x):
        return outward(inward(x).sigmoid()).sigmoid()

    def obscure(x):
        mask = (
            F.interpolate(
                torch.rand(len(x), 1, 4, 6, device=x.device), (H, W), mode="nearest"
            )
            < 0.21
        )
        blurred = F.interpolate(
            F.avg_pool2d(x, 2), (H, W), mode="bilinear", align_corners=False
        )
        return torch.where(
            mask, x.mean((2, 3), keepdim=True), blurred
        ) + 0.035 * torch.randn_like(x)

    for _ in range(steps):
        x = train[torch.randint(len(train), (72,))].to(device)
        guess = predict(obscure(x))
        loss = F.mse_loss(guess, x) + 0.12 * F.l1_loss(
            guess.diff(dim=-1), x.diff(dim=-1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        x = test[:512].to(device)
        damaged = obscure(x)
        base = float(F.mse_loss(damaged, x))
        measured = float(F.mse_loss(predict(damaged), x))
    for prefix, layer in (("patch_in", inward), ("patch_out", outward)):
        weights[prefix] = layer.weight.detach().cpu()
        weights[prefix + "_bias"] = layer.bias.detach().cpu()
    return dict(
        training_device=str(device),
        steps=steps,
        heldout_photos=len(x),
        damaged_mse=base,
        predicted_mse=measured,
    )


def fit(archive, eye_path, steps):
    torch.manual_seed(73421)
    torch.set_num_threads(5)
    names, train, groups, test, _ = photos(archive)
    eyes = np.load(eye_path, allow_pickle=False)
    eye = torch.from_numpy(eyes["rgb"].copy()).permute(0, 3, 1, 2).float() / 255
    cut = len(eye) * 4 // 5
    if cut < 16:
        raise ValueError("Collect at least 20 real optical timestamps")
    training = torch.cat([train, eye[:cut]])
    flat = training.flatten(1)
    mean = flat.mean(0)
    center = flat - mean
    eigen, axes = torch.linalg.eigh(center.T @ center / (len(center) - 1))
    basis = axes[:, -FEATURES:].flip(1).T.contiguous()
    scale = eigen[-FEATURES:].flip(0).clamp_min(1e-5).sqrt()
    codes = (center @ basis.T) / scale
    eyes_name = str(eyes["views"][0]).split("  ")[0]
    names.append(eyes_name.replace("Builtmore", "Biltmore"))
    groups = torch.cat([groups, torch.full((cut,), len(names) - 1)])
    centers, variations, supports = [], [], []
    for i in range(len(names)):
        samples = codes[groups == i]
        # The smaller optical stream uses fewer distinct assemblies; slots share their synapses.
        count = 2 ** max(0, min(4, (max(1, len(samples) // 12)).bit_length() - 1))
        c, v, n = assemblies(samples, count)
        centers.append(c.repeat_interleave(MODES // count, 0))
        variations.append(v.repeat_interleave(MODES // count, 0))
        supports.append(n)
    text_axes = F.normalize(
        torch.cat([features(names[n : n + 24]) for n in range(0, len(names), 24)]),
        dim=1,
    )
    weights = dict(
        version=1,
        height=H,
        width=W,
        names=names,
        mean=mean,
        basis=basis,
        scale=scale,
        assemblies=torch.stack(centers),
        variation=torch.stack(variations),
        words=text_axes,
    )
    patch = patch_synapses(training, test, weights, steps)
    with torch.no_grad():
        x = test.flatten(1) - mean
        guess = (x @ basis.T) @ basis
        eye_test = eye[cut:].flatten(1) - mean
        eguess = (eye_test @ basis.T) @ basis
        report = dict(
            cifar_source=URL,
            archive_md5=MD5,
            training_photos=len(train),
            heldout_photos=len(test),
            eye_training_frames=cut,
            eye_later_heldout_frames=len(eye) - cut,
            distinct_eye_views=len(np.unique(eyes["rgb"][:cut], axis=0)),
            min_photos_per_assembly=min(supports[:-1]),
            min_eye_timestamps_per_assembly=supports[-1],
            photographic_projection_mse=float(F.mse_loss(guess, x)),
            photo_mean_baseline=float(x.square().mean()),
            eye_projection_mse=float(F.mse_loss(eguess, eye_test)),
            patch_prediction=patch,
            sensor=[W, H],
            features=FEATURES,
            assemblies=len(names) * MODES,
            rendering="ordered RGB activity, unit gain, uint8 rounding",
        )
    FOLDER.mkdir(parents=True, exist_ok=True)
    pending = FOLDER / "synapses.part"
    torch.save(weights, pending)
    pending.replace(FOLDER / "synapses.pt")
    (FOLDER / "training.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=FOLDER / "training/cifar-100-binary.tar.gz"
    )
    parser.add_argument(
        "--eyes", type=Path, default=FOLDER / "training/resident-eyes.npz"
    )
    parser.add_argument("--steps", type=int, default=950)
    args = parser.parse_args()
    fit(args.archive, args.eyes, args.steps)
