"""Train and evaluate a noise-conditioned recurrent population, entirely on local data."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_denoising import (
    CHECKPOINT,
    CORTEX,
    FOLDER,
    LATENT,
    SIDE,
    SIGMAS,
    VisualNeurons,
    layout,
    population_matrix,
)
from cardinal_visual_imagination import VisualPopulation
from cardinal_whole_brain import whole_graph
from embodied_policy import features
from train_visual_circuit import MD5


def data():
    archive = FOLDER / "training/cifar-100-binary.tar.gz"
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError("Unexpected CIFAR-100 archive")
    with tarfile.open(archive) as tar:

        def member(name):
            return tar.extractfile("cifar-100-binary/" + name).read()

        names = member("fine_label_names.txt").decode().replace("_", " ").splitlines()

        def split(which):
            raw = np.frombuffer(member(which + ".bin"), np.uint8).reshape(-1, 3074)
            return torch.from_numpy(raw[:, 2:].copy()).reshape(
                -1, 3, 32, 32
            ), torch.from_numpy(raw[:, 1].copy()).long()

        return names, *split("train"), *split("test")


@torch.inference_mode()
def generate(model, cues, noise):
    z = noise * SIGMAS[0]
    for a, b in zip(SIGMAS, SIGMAS[1:]):
        z, _ = model.advance(z, z.new_full((len(z),), a), b, cues, guidance=2.3)
    return model.code.decode(z)


def dataset_split(total, seed):
    order = torch.randperm(total, generator=torch.Generator().manual_seed(seed))
    return order[1000:], order[:1000]


def run(steps, batch):
    torch.manual_seed(89517)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names, images, labels, test, ty = data()
    train, val = dataset_split(len(images), 38524)
    graph = whole_graph()
    wiring = layout(graph, VisualPopulation(graph))
    model = VisualNeurons(population_matrix(wiring))
    model.code.calibrate(images[train[:1000]])
    model.to(device)
    words = (
        F.normalize(
            torch.cat([features(names[i : i + 16]) for i in range(0, len(names), 16)]),
            dim=1,
        )
        .detach()
        .to(device)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00018)

    def batch_code(indices, flips=False):
        x = images[indices].to(device).float() / 255
        if flips and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return model.code.encode(x)

    valid = batch_code(val[:192])
    g = torch.Generator(device=device).manual_seed(60319)
    vnoise = torch.randn(valid.shape, device=device, generator=g)
    best = float("inf")
    path = FOLDER / "denoising-candidate.pt"
    curve = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        ids = train[torch.randint(len(train), (batch,))]
        clean = batch_code(ids, True)
        sigma = (torch.randn(batch, device=device) * 1.45 - 0.4).exp().clamp(0.025, 6)
        noise = torch.randn_like(clean)
        noisy = clean + sigma[:, None, None, None] * noise
        cortex = model.association(words[labels[ids].to(device)])
        cortex = cortex * torch.rand(batch, 1, device=device).ge(0.16)
        # Differing resident states and synaptic drive must be tolerated in deployment.
        cortex = cortex * (0.65 + 0.35 * torch.rand(batch, 1, device=device))
        optical = step % 5 == 0
        if optical:
            rgb = model.code.decode(clean)
            sd = 0.07 + 0.2 * torch.rand(batch, 1, 1, 1, device=device)
            noisy = model.code.encode((rgb + sd * torch.randn_like(rgb)).clamp(0, 1))
            sigma = sd.flatten() / 0.17
            cortex = torch.zeros_like(cortex)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            predicted, _ = model.clean(
                noisy,
                sigma,
                cortex,
                torch.randn_like(model.soma[None]) * 0.10,
                optical=optical,
            )
            weight = (1 + sigma.square()) / sigma.square()
            loss = ((predicted - clean).square().mean((1, 2, 3)) * weight).mean()
            if optical:
                loss = loss + 0.9 * (model.code.decode(predicted) - rgb).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        schedule.step()
        if step % 500 == 0 or step == steps:
            with torch.no_grad():
                s = valid.new_full((len(valid),), 1.0)
                vp, _ = model.clean(
                    valid + vnoise,
                    s,
                    model.association(words[labels[val[:192]].to(device)]),
                )
                error = float(
                    (model.code.decode(vp) - model.code.decode(valid)).square().mean()
                )
            curve.append([step, error])
            if error < best:
                best = error
                blob = dict(
                    schema=2,
                    model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    ids=wiring["ids"],
                    cortex=wiring["cortex"],
                    atlas_version=wiring["atlas_version"],
                    individual_edges=wiring["pre"].numel(),
                    step=step,
                )
                temp = path.with_suffix(".partial")
                torch.save(blob, temp)
                temp.replace(path)
            print(
                f"Updates {step}/{steps} validation RGB MSE {error:.6f} elapsed {time.perf_counter() - start:.1f}s",
                flush=True,
            )
    trained = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(trained["model"])
    with torch.inference_mode():
        # Same held-out noisy native image is presented to both circuits. No class cue.
        old = torch.load(FOLDER / "synapses.pt", map_location=device, weights_only=True)
        metric = torch.zeros(4, dtype=torch.float64)
        rng = torch.Generator(device=device).manual_seed(8511)
        for x in test[1024:3072].split(64):
            x = x.to(device).float() / 255
            noisy = (
                x + 0.17 * torch.randn(x.shape, device=device, generator=rng)
            ).clamp(0, 1)
            z = model.code.encode(noisy)
            restored, _ = model.clean(
                z,
                z.new_full((len(z),), 1.0),
                z.new_zeros((len(z), CORTEX)),
                optical=True,
            )
            native = model.code.decode(restored)
            small = F.interpolate(noisy, (16, 24), mode="area")
            proj = ((small.flatten(1) - old["mean"]) @ old["basis"].T) @ old[
                "basis"
            ] + old["mean"]
            patched = F.conv2d(
                F.pad(small, (2, 2, 2, 2), mode="replicate"),
                old["patch_in"],
                old["patch_in_bias"],
            ).sigmoid()
            k = old["patch_out"].shape[-1] // 2
            patched = F.conv2d(
                F.pad(patched, (k, k, k, k), mode="replicate"),
                old["patch_out"],
                old["patch_out_bias"],
            ).sigmoid()
            v1 = F.interpolate(
                0.78 * proj.reshape_as(small).clamp(0, 1) + 0.22 * patched,
                (32, 32),
                mode="bilinear",
                align_corners=False,
            )
            for j, result in enumerate((noisy, v1, native, model.code.decode(z))):
                metric[j] += (result - x).square().mean().item() * len(x)
        mse = (metric / 2048).tolist()
        from probe_visual_content import PhotoClassifier

        probe = PhotoClassifier().to(device).eval()
        probe.load_state_dict(
            torch.load(
                FOLDER / "training/evaluation-only-classifier-8.pt",
                map_location=device,
                weights_only=True,
            )
        )
        ranks = []
        for seed in (458981, 719100):
            noise = torch.randn(
                (100, LATENT, SIDE, SIDE),
                generator=torch.Generator(device=device).manual_seed(seed),
                device=device,
            )
            rgb = generate(model, model.association(words), noise)
            p = probe(F.interpolate(rgb, (16, 24), mode="area")).argsort(
                1, descending=True
            )
            ranks.extend(
                (
                    (p == torch.arange(100, device=device)[:, None]).long().argmax(1)
                    + 1
                ).tolist()
            )
        report = dict(
            steps=steps,
            selected_step=trained["step"],
            batch=batch,
            training_photos=len(train),
            validation_photos=len(val),
            test_photos=2048,
            device=torch.cuda.get_device_name() if device == "cuda" else "CPU",
            seconds=round(time.perf_counter() - start, 2),
            curve=curve,
            atlas_edges=trained["individual_edges"],
            damaged_mse=mse[0],
            v1_optical_projection_mse=mse[1],
            v2_denoising_mse=mse[2],
            v2_psnr_db=-10 * math.log10(mse[2]),
            v1_psnr_db=-10 * math.log10(mse[1]),
            uncued_test_target="native 32x32 held-out photo, RGB noise sd .17",
            cued_generation=dict(
                cases=len(ranks),
                top1=sum(i <= 1 for i in ranks),
                top5=sum(i <= 5 for i in ranks),
            ),
            soma_rms=float(model.soma.square().mean().sqrt()),
            release_rms=float(model.release.square().mean().sqrt()),
        )
    (FOLDER / "denoising-training.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch", type=int, default=80)
    args = parser.parse_args()
    run(args.steps, args.batch)
