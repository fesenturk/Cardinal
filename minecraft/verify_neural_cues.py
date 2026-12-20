"""Compare identified subjects in actual full-circuit trajectories at identical starting states and noise."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from train_neural_denoising import data
from probe_visual_content import PhotoClassifier
from cardinal_connectome import Connectome
from cardinal_denoising import FOLDER, language_signal
from cardinal_neural_imagination import NeuralImagination


@torch.inference_mode()
def run():
    torch.manual_seed(71017)
    torch.set_num_threads(1)
    names, *photos = data()
    del photos
    brain = Connectome()
    brain.graph.accelerate()
    original = {k: v.clone() for k, v in brain.state_dict().items()}
    words = [language_signal(label) for label in names]
    drive = torch.zeros_like(brain.rates)
    judge = PhotoClassifier().eval()
    judge.load_state_dict(
        torch.load(
            FOLDER / "training/evaluation-only-classifier-8.pt", weights_only=True
        )
    )
    counts = {}
    ranks = {}
    visible = np.arange(0, 100, 17)
    panels = {}
    for name, path in (
        ("before", FOLDER / "denoising-candidate.pt"),
        ("after", FOLDER / "cue-refined.pt"),
    ):
        w = NeuralImagination(brain.graph, brain.visual.population, checkpoint=path)
        brain.open_imagination = w
        images = []
        try:
            for replicate in range(2):
                for label, word in enumerate(words):
                    brain.load_state_dict(original)
                    w.generator.manual_seed(187671 + 100 * replicate + label)
                    w.begin(names[label], "held-out full-circuit trial", "trial", "cue")
                    w.cue = w.model.association(word[None])[0].detach()
                    for t in range(len(w.sigmas) - 1):
                        w.tick = t
                        brain.advance(drive, 0.17)
                    images.append(w.history[-1].copy())
        finally:
            w.close()
        x = torch.tensor(np.stack(images)).permute(0, 3, 1, 2)
        preds = judge(F.interpolate(x, (16, 24), mode="area")).argsort(
            1, descending=True
        )
        rank = (preds == torch.arange(100).repeat(2)[:, None]).int().argmax(1) + 1
        ranks[name] = rank.tolist()
        counts[name] = dict(
            samples=len(rank), top1=int((rank <= 1).sum()), top5=int((rank <= 5).sum())
        )
        panels[name] = [(images[i], names[int(preds[i, 0])]) for i in visible]
    results = dict(
        counts=counts,
        ranks=ranks,
        method="final measured firing rates after nine whole-circuit updates, two new seeds per label",
        seen_labels=100,
        unseen_noise_seeds=200,
        source="evaluation-only frozen classifier",
        recurrence=brain.graph.recurrence_backend,
    )
    results["passes"] = (
        counts["after"]["top1"] > counts["before"]["top1"]
        and counts["after"]["top5"] >= counts["before"]["top5"]
    )
    (FOLDER / "cue-circuit-audit.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(counts), flush=True)
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new("RGB", (1330, 632), "white")
    ink = ImageDraw.Draw(sheet)

    def font(size, bold=False):
        try:
            return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
        except OSError:
            return ImageFont.load_default(size=size)

    ink.text(
        (35, 17),
        "What changed in Cardinal’s optic neurons after training?",
        font=font(32, True),
        fill="#162c40",
    )
    ink.text(
        (35, 65),
        "Six subjects from the full-circuit evaluation",
        font=font(21),
        fill="#4e6576",
    )
    for col, idx in enumerate(visible):
        for row, stage in enumerate(("before", "after")):
            rgb, reading = panels[stage][col]
            left = 115 + col * 198
            top = 148 + row * 213
            tile = Image.fromarray(
                np.rint(255 * rgb.clip(0, 1)).astype("uint8")
            ).resize((160, 160), Image.Resampling.NEAREST)
            sheet.paste(tile, (left, top))
            if row == 0:
                ink.text(
                    (left, 110),
                    names[idx].capitalize(),
                    font=font(21, True),
                    fill="#162c40",
                )
            if col == 0:
                ink.text(
                    (28, top + 66),
                    stage.capitalize(),
                    font=font(19, True),
                    fill="#243d50",
                )
            ink.text(
                (left, top + 165), "Read as " + reading, font=font(16), fill="#243d50"
            )
    ink.text(
        (35, 575),
        "Every 17th category, first evaluation seed. Native 32 × 32 firing-rate fields, enlarged to show cells.",
        font=font(17),
        fill="#4e6576",
    )
    ink.text(
        (35, 601),
        "Each exposure followed nine whole-circuit updates. Captions under the fields are predictions from a frozen image classifier.",
        font=font(17),
        fill="#4e6576",
    )
    output = Path(__file__).resolve().parents[1] / "output/cardinal-neural-release"
    output.mkdir(parents=True, exist_ok=True)
    sheet.save(output / "optic-learning.png")
    if not results["passes"]:
        raise RuntimeError("Whole-circuit release criterion failed")


if __name__ == "__main__":
    run()
