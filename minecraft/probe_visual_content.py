"""Blind CIFAR-100 content probe. This classifier is used only for evaluation of saved RGB frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from train_visual_circuit import FOLDER, photos


class PhotoClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        previous = 3
        for width in (40, 72, 104):
            for _ in range(2):
                layers.extend(
                    (
                        nn.Conv2d(previous, width, 3, padding=1, bias=False),
                        nn.BatchNorm2d(width),
                        nn.ReLU(),
                    )
                )
                previous = width
            layers.append(nn.MaxPool2d(2))
        self.layers = nn.Sequential(*layers)
        self.label = nn.Linear(104 * 2 * 3, 100)

    def forward(self, x):
        return self.label(self.layers((x - 0.5) / 0.25).flatten(1))


def probe(folder, epochs):
    torch.manual_seed(8491)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names, x, y, xt, yt = photos(FOLDER / "training/cifar-100-binary.tar.gz")
    model = PhotoClassifier().to(device)
    saved = FOLDER / "training" / f"evaluation-only-classifier-{epochs}.pt"
    if saved.exists():
        model.load_state_dict(torch.load(saved, map_location=device, weights_only=True))
    else:
        x, y = x.to(device), y.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0013)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
        for epoch in range(epochs):
            for ids in torch.randperm(len(x), device=device).split(160):
                part = x[ids]
                if torch.rand(()) < 0.5:
                    part = part.flip(-1)
                dx, dy = torch.randint(-2, 3, (2,)).tolist()
                part = F.pad(part, (2, 2, 2, 2), mode="reflect")[
                    :, :, 2 + dy : 18 + dy, 2 + dx : 26 + dx
                ]
                with torch.autocast(
                    device, enabled=device == "cuda", dtype=torch.bfloat16
                ):
                    loss = F.cross_entropy(model(part), y[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            decay.step()
        torch.save(model.cpu().state_dict(), saved)
        model.to(device)
        del x, y
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(part.to(device)).cpu() for part in xt.split(192)])
        ranks = logits.argsort(dim=1, descending=True)
        report = dict(
            training_photos=50000,
            heldout_photos=len(yt),
            epochs=epochs,
            heldout_top1=float((ranks[:, 0] == yt).float().mean()),
            heldout_top5=float((ranks[:, :5] == yt[:, None]).any(1).float().mean()),
            chance_top1=0.01,
            probes={},
        )
        for stem, label in (("monkey", "chimpanzee"), ("sea", "sea")):
            raw = np.asarray(Image.open(folder / (stem + ".png"))).copy()
            a = torch.from_numpy(raw).permute(2, 0, 1)[None].float() / 255
            order = model(a.to(device))[0].argsort(descending=True).tolist()
            report["probes"][stem] = dict(
                expected=label,
                rank=order.index(names.index(label)) + 1,
                top5=[names[i] for i in order[:5]],
            )
    (folder / "blind-content-probe.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    probe(args.folder, args.epochs)
