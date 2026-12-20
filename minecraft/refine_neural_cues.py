"""Refine cue-to-neuron connections with multistep learning. No image classifier ships in the circuit."""

import copy
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from train_neural_denoising import data, dataset_split, generate
from probe_visual_content import PhotoClassifier
from cardinal_denoising import FOLDER, CORTEX, LATENT, SIDE, SIGMAS, VisualNeurons
from embodied_policy import features


class TrainingEye(nn.Module):
    def __init__(self):
        super().__init__()
        layer = []
        width = 3
        for out in (32, 64, 96):
            layer.extend(
                [
                    nn.Conv2d(width, out, 3, padding=1),
                    nn.GroupNorm(8, out),
                    nn.SiLU(),
                    nn.AvgPool2d(2),
                ]
            )
            width = out
        self.features = nn.Sequential(*layer, nn.Flatten(), nn.Linear(96 * 4 * 4, 100))

    def forward(self, x):
        return self.features((x - 0.5) * 4)


def run():
    torch.manual_seed(75612)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names, images, labels, test, truth = data()
    train, val = dataset_split(len(images), 38524)
    saved = torch.load(
        FOLDER / "denoising-candidate.pt", weights_only=True, map_location="cpu"
    )
    model = VisualNeurons(saved["model"]["contacts"]).to(device)
    model.load_state_dict(saved["model"])
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    words = (
        F.normalize(
            torch.cat([features(names[i : i + 16]) for i in range(0, 100, 16)]), dim=1
        )
        .detach()
        .to(device)
    )
    teacher = TrainingEye().to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=0.001)
    start = time.monotonic()

    def draw(n):
        ix = train[torch.randint(len(train), (n,))]
        real = images[ix].to(device).float() / 255
        return real.flip(-1) if torch.rand(()) < 0.5 else real, labels[ix].to(device)

    for step in range(1400):
        x, tag = draw(96)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(teacher(x), tag, label_smoothing=0.07).backward()
        opt.step()
    teacher.eval().requires_grad_(False)
    with torch.no_grad():
        vphoto = images[val[:192]].to(device).float() / 255
        teacher_accuracy = float(
            (teacher(vphoto).argmax(1).cpu() == labels[val[:192]]).float().mean()
        )
    model.requires_grad_(False)
    # These synapses carry cortical activity into the same learned optic neuron population.
    # Zero cortical drive makes their contribution exactly zero during optical restoration.
    trainable = [model.associate.weight, model.cortical.weight]
    for parameter in trainable:
        parameter.requires_grad_(True)
    opt = torch.optim.AdamW(trainable, lr=0.0005)
    g = torch.Generator(device=device).manual_seed(79166)
    devnoise = torch.randn((100, LATENT, SIDE, SIDE), generator=g, device=device)
    noisy = model.code.encode(
        (vphoto + 0.17 * torch.randn(vphoto.shape, generator=g, device=device)).clamp(
            0, 1
        )
    )
    empty = noisy.new_zeros((len(noisy), CORTEX))

    @torch.no_grad()
    def validate(candidate):
        pic = generate(candidate, candidate.association(words), devnoise)
        cue_loss = float(
            F.cross_entropy(teacher(pic), torch.arange(100, device=device))
        )
        clean, _ = candidate.clean(
            noisy, noisy.new_ones(len(noisy)), empty, optical=True
        )
        restore = float((candidate.code.decode(clean) - vphoto).square().mean())
        return cue_loss, restore

    baseline, mse0 = validate(ref)
    best = (baseline, 0, copy.deepcopy(model.state_dict()))
    curve = []
    for step in range(1, 1601):
        x, tag = draw(40)
        clean = model.code.encode(x)
        sigma = torch.empty(len(x), device=device).uniform_(-1.1, 1.5).exp()
        noisy_z = clean + torch.randn_like(clean) * sigma[:, None, None, None]
        c = model.association(words[tag])
        c = c * torch.rand(len(x), 1, device=device).ge(0.14)
        estimate, _ = model.clean(noisy_z, sigma, c)
        loss = (
            (estimate - clean).square().mean((1, 2, 3))
            * (1 + sigma.square())
            / sigma.square()
        ).mean()
        # Backpropagate the visual preference through three updates of the actual recurrent operator.
        if step % 3 == 0:
            tgt = tag[:24]
            ctx = model.association(words[tgt])
            z = torch.randn_like(clean[:24]) * SIGMAS[0]
            for a, b in ((5.0, 1.55), (1.55, 0.54), (0.54, 0.0)):
                z, _ = model.advance(z, z.new_full((len(z),), a), b, ctx, guidance=2.3)
                ctx = 0.965 * ctx
            rgb = model.code.decode(z)
            if torch.rand(()) < 0.5:
                rgb = rgb.flip(-1)
            loss = loss + 0.12 * F.cross_entropy(
                teacher(rgb), tgt, label_smoothing=0.12
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 0.9)
        opt.step()
        if step % 200 == 0:
            cue, mse = validate(model)
            curve.append((step, cue, mse))
            if mse <= 1.02 * mse0 and cue < best[0]:
                best = (cue, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    model.eval()
    # This independent frozen audit model has never supplied a training gradient or a model-selection score.
    judge = PhotoClassifier().to(device).eval()
    judge.load_state_dict(
        torch.load(
            FOLDER / "training/evaluation-only-classifier-8.pt",
            map_location=device,
            weights_only=True,
        )
    )

    def score(candidate):
        top1 = top5 = 0
        for seed in (43101, 43102, 43103, 43104):
            noise = torch.randn(
                (100, LATENT, SIDE, SIDE),
                generator=torch.Generator(device=device).manual_seed(seed),
                device=device,
            )
            rgb = generate(candidate, candidate.association(words), noise)
            rank = judge(F.interpolate(rgb, (16, 24), mode="area")).argsort(
                1, descending=True
            )
            match = rank == torch.arange(100, device=device)[:, None]
            top1 += int(match[:, 0].sum())
            top5 += int(match[:, :5].sum())
        return dict(n=400, top1=top1, top5=top5)

    @torch.no_grad()
    def restoration(candidate):
        g = torch.Generator(device=device).manual_seed(9126)
        ss = 0.0
        for pix in test[4096:6144].split(64):
            pix = pix.to(device).float() / 255
            z = candidate.code.encode(
                (pix + 0.17 * torch.randn(pix.shape, generator=g, device=device)).clamp(
                    0, 1
                )
            )
            y, _ = candidate.clean(
                z, z.new_ones(len(z)), z.new_zeros((len(z), CORTEX)), optical=True
            )
            ss += float((candidate.code.decode(y) - pix).square().mean()) * len(z)
        return -10 * math.log10(ss / 2048)

    with torch.inference_mode():
        a, b = score(ref), score(model)
        pa, pb = restoration(ref), restoration(model)
    improved = (
        b["top1"] > a["top1"]
        and b["top5"] >= a["top5"]
        and pb >= pa - 0.1
        and best[1] > 0
    )
    report = dict(
        training_updates=1600,
        auxiliary_training_updates=1400,
        teacher_validation_accuracy=teacher_accuracy,
        validation_restoration_mse_before=mse0,
        plastic_synapses="cortical afferents and cue transduction",
        selected_step=best[1],
        validation_before=baseline,
        validation_after=best[0],
        curve=curve,
        independent_free_samples_before=a,
        independent_free_samples_after=b,
        psnr_before_db=pa,
        psnr_after_db=pb,
        release_criterion="higher top one, nondecreasing top five, restoration loss at most 0.1 dB",
        criterion_met=improved,
        seconds=round(time.monotonic() - start, 2),
    )
    if improved:
        dst = FOLDER / "cue-refined.pt"
        temp = dst.with_suffix(".pending")
        torch.save(
            {
                **saved,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            temp,
        )
        temp.replace(dst)
    (FOLDER / "cue-refinement.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    run()
