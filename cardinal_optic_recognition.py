"""Describe a completed optic measurement. This observer receives only the decoded neural field."""

import numpy as np
import torch
from torch import nn


class OpticObserver(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        width = 3
        for size in (32, 64, 96):
            layers.extend(
                (
                    nn.Conv2d(width, size, 3, padding=1, bias=False),
                    nn.BatchNorm2d(size),
                    nn.SiLU(),
                    nn.Conv2d(size, size, 3, padding=1, bias=False),
                    nn.BatchNorm2d(size),
                    nn.SiLU(),
                    nn.AvgPool2d(2),
                )
            )
            width = size
        self.classify = nn.Sequential(*layers, nn.Flatten(), nn.Linear(96 * 4 * 4, 100))

    def forward(self, image):
        return self.classify((image - 0.5) * 4)


def load_observer(path):
    if not path.is_file():
        return None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = OpticObserver().eval()
    net.load_state_dict(saved["model"])
    return net, saved["names"], saved["temperature"]


@torch.inference_mode()
def describe(rgb, observer, *, include_distribution=False):
    image = np.clip(np.asarray(rgb, dtype=np.float32), 0, 1)
    if image.shape != (32, 32, 3):
        raise ValueError("Expected the calibrated 32 by 32 optical field")
    colors = np.array(
        [
            [0.78, 0.20, 0.17],
            [0.23, 0.49, 0.26],
            [0.22, 0.39, 0.7],
            [0.71, 0.57, 0.25],
            [0.48, 0.32, 0.23],
            [0.55, 0.35, 0.61],
            [0.25, 0.25, 0.25],
            [0.76, 0.76, 0.76],
        ],
        dtype=np.float32,
    )
    names = (
        "red",
        "green",
        "blue",
        "gold",
        "brown",
        "violet",
        "dark grey",
        "light grey",
    )

    def color(part):
        mean = part.mean(axis=(0, 1))
        return names[int(((colors - mean) ** 2).sum(1).argmin())]

    center = color(image[8:24, 8:24])
    top = color(image[:8])
    description = f"{center.capitalize()} near the center, {top} across the top."
    result = dict(center=center, top=top, description=description)
    if observer is not None:
        model, labels, temperature = observer
        score = (
            model(torch.from_numpy(image).permute(2, 0, 1)[None])[0] / temperature
        ).softmax(0)
        if include_distribution:
            result["distribution"] = score
        p, i = score.topk(2)
        result["nearest"] = [
            dict(subject=labels[int(k)], score=round(float(v), 4)) for v, k in zip(p, i)
        ]
        result["description"] += (
            f" The closest visual matches are {labels[int(i[0])]} and {labels[int(i[1])]}."
        )
    return result
