"""Fit a visual bottleneck and calibrate its image decoder with recorded fly/human circuit responses."""

import argparse
import base64
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageEnhance
import numpy as np
import torch
from torch.nn import functional as F

from local_server import ROOT, RELEASE

sys.path.insert(0, str(ROOT))
from cardinal_visual_imagination import (
    DIM,
    SIZE,
    WEIGHTS,
    VisualPopulation,
    decode_activity,
    enlarge_image,
)

SCENES = (
    "sky",
    "cloudy sky",
    "sunset",
    "night sky",
    "walking",
    "jogging",
    "fishing",
    "sleeping",
    "swimming",
    "resting",
    "exploring",
    "reading",
    "dancing",
    "companionship",
    "adult attraction",
)
PAPER = (29, 35, 44)
REFERENCE_DIR = Path(__file__).resolve().parent / "visual_references"
DETAIL_SIZE = 96


def scene(name, seed):
    """Vary viewpoint, terrain, weather and pose across training examples."""
    r = random.Random(seed)
    im = Image.new("RGB", (SIZE, SIZE))
    d = ImageDraw.Draw(im)
    palettes = {
        "night sky": ((15, 19, 50), (54, 60, 95)),
        "sunset": ((99, 79, 158), (246, 153, 90)),
        "cloudy sky": ((94, 116, 147), (183, 193, 201)),
        "sleeping": ((22, 27, 54), (60, 70, 102)),
    }
    hi, lo = palettes.get(name, ((54, 139, 198), (160, 212, 227)))
    for y in range(SIZE):
        f = y / (SIZE - 1)
        d.line(
            (0, y, SIZE, y),
            fill=tuple(int(a * (1 - f) + b * f) for a, b in zip(hi, lo)),
        )
    if name in ("night sky", "sleeping"):
        for _ in range(22):
            d.point((r.randrange(32), r.randrange(18)), fill=(225, 230, 220))
        x = r.randrange(20, 27)
        d.ellipse((x, 3, x + 4, 7), fill=(244, 231, 178))
    else:
        x = r.randrange(18, 25)
        y = r.randrange(3, 7) if name != "sunset" else r.randrange(13, 18)
        d.ellipse((x, y, x + 5, y + 5), fill=(255, 222, 127))
        for _ in range(4 if name == "cloudy sky" else 2):
            x = r.randrange(-4, 24)
            y = r.randrange(2, 10)
            d.ellipse((x, y, x + r.randrange(6, 13), y + 3), fill=(221, 228, 230))
    horizon = r.randrange(18, 23)
    water = name in ("swimming", "fishing")
    d.polygon(
        [
            (0, horizon),
            (8, horizon - 2),
            (18, horizon + 1),
            (24, horizon - 2),
            (32, horizon),
            (32, 32),
            (0, 32),
        ],
        fill=(47, 117, 154)
        if water
        else (68, 100, 77)
        if name not in ("night sky", "sleeping")
        else (40, 50, 62),
    )
    if name in SCENES[:4]:
        return im
    shade = (66, 45, 54)
    skin = (208, 155, 117)
    shirt = (179, 85, 75)
    x = r.randrange(13, 15)
    y = r.randrange(10, 12)

    def person(x, y, arms, legs, colour):
        d.ellipse((x - 2, y - 4, x + 2, y), fill=skin)
        d.line((x, y + 1, x, y + 7), fill=colour, width=4)
        for a, b in arms:
            d.line((x, y + 2, x + a, y + b), fill=colour, width=2)
        for a, b in legs:
            d.line((x, y + 7, x + a, y + b), fill=shade, width=2)

    if name == "sleeping":
        d.rectangle((4, 22, 28, 26), fill=(132, 74, 62))
        d.rectangle((5, 19, 10, 22), fill=(222, 212, 179))
        d.ellipse((7, 17, 12, 22), fill=skin)
        d.rounded_rectangle((11, 18, 27, 23), 2, fill=(144, 99, 150))
    elif name == "companionship":
        person(x - 5, y + 2, [(3, 4), (-3, 5)], [(2, 13), (-2, 13)], shirt)
        person(x + 5, y + 2, [(-4, 4), (3, 5)], [(2, 13), (-2, 13)], (102, 106, 156))
    elif name == "fishing":
        d.rectangle((0, 22, x + 2, 31), fill=(116, 93, 65))
        person(x - 3, y + 1, [(3, 4), (-2, 6)], [(2, 12), (-2, 12)], shirt)
        d.line((x, y + 5, 24, 7), fill=(101, 68, 43), width=2)
        d.line((24, 7, 27, 24), fill=(213, 216, 201))
        d.point((27, 24), fill=(226, 98, 74))
    elif name == "swimming":
        d.ellipse((x + 3, 18, x + 7, 22), fill=skin)
        d.line((x - 6, 22, x + 4, 21), fill=shirt, width=3)
        d.line((x, 20, x + 3, 16, x + 7, 19), fill=skin, width=2)
        for n in (4, 12, 18, 26):
            d.line((n, 25, n + 3, 24), fill=(156, 206, 214))
    elif name == "reading":
        person(x, y + 2, [(-4, 5), (4, 5)], [(-2, 12), (2, 12)], shirt)
        d.polygon(
            [
                (x - 5, y + 2),
                (x, y + 4),
                (x + 5, y + 2),
                (x + 5, y + 7),
                (x, y + 9),
                (x - 5, y + 7),
            ],
            fill=(225, 200, 141),
        )
    elif name == "resting":
        d.rectangle((4, 24, 25, 26), fill=(124, 86, 62))
        person(x, y + 4, [(-3, 5), (3, 5)], [(-5, 8), (4, 8)], shirt)
    elif name == "jogging":
        d.polygon([(14, 21), (17, 21), (28, 32), (4, 32)], fill=(155, 139, 100))
        d.ellipse((x + 2, y - 4, x + 6, y), fill=skin)
        d.line((x + 4, y + 1, x, y + 7), fill=shirt, width=4)
        d.line((x + 2, y + 3, x + 6, y + 4, x + 8, y + 1), fill=shirt, width=2)
        d.line((x + 1, y + 3, x - 3, y + 2, x - 5, y + 5), fill=shirt, width=2)
        d.line((x, y + 7, x + 5, y + 6, x + 6, y + 10), fill=shade, width=2)
        d.line((x, y + 7, x - 4, y + 11, x - 8, y + 10), fill=shade, width=2)
    else:
        stride = {"walking": 4, "jogging": 7, "exploring": 3, "dancing": 6}.get(name, 3)
        ph = 1
        arms = (
            [(-stride * ph, 4), (stride * ph, 2)]
            if name != "dancing"
            else [(-5, -2), (5, -3)]
        )
        d.polygon([(14, 21), (17, 21), (28, 32), (4, 32)], fill=(155, 139, 100))
        person(
            x, y, arms, [(-stride, 13), (stride, 9 if name == "jogging" else 13)], shirt
        )
    return im


def image_vector(image, size=SIZE):
    rgb = image.resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).float().flatten() / 255.0


def reference_views(path, count):
    with Image.open(path) as source:
        base = source.convert("RGB")
    rng = random.Random(784)
    yield base
    for _ in range(count - 1):
        # Small framing and lighting changes retain the pose across training views.
        margins = [rng.uniform(0.0, 0.025) for _ in range(4)]
        w, h = base.size
        crop = base.crop(
            (
                int(w * margins[0]),
                int(h * margins[1]),
                int(w * (1 - margins[2])),
                int(h * (1 - margins[3])),
            )
        )
        yield ImageEnhance.Brightness(crop).enhance(rng.uniform(0.94, 1.06))


def training_set():
    from cardinal_imagination import PRIOR

    client = (
        Path(os.environ["APPDATA"])
        / f".minecraft/versions/{RELEASE['game']}/{RELEASE['game']}.jar"
    )
    food = json.loads(PRIOR.with_name("food-imagery.json").read_text())["items"]
    rows = {}
    with ZipFile(client) as archive:
        names = sorted(
            n
            for n in archive.namelist()
            if n.startswith("assets/minecraft/textures/item/")
            and n.endswith(".png")
            and n.count("/") == 4
        )
        random.Random(783).shuffle(names)
        for name in names[:165]:
            leaf = Path(name).stem.replace("_", " ")
            with archive.open(name) as stream:
                im = Image.open(stream).convert("RGBA")
                im = im.crop((0, 0, im.width, min(im.height, im.width)))
            bg = Image.new("RGBA", im.size, (*PAPER, 255))
            bg.alpha_composite(im)
            rows[leaf] = [image_vector(bg.convert("RGB"))]
    for key, item in food.items():
        if "rgba16" in item:
            im = Image.frombytes("RGBA", (16, 16), base64.b64decode(item["rgba16"]))
            bg = Image.new("RGBA", im.size, (*PAPER, 255))
            bg.alpha_composite(im)
            rows[key.replace("_", " ")] = [image_vector(bg.convert("RGB"))]
    references = json.loads((REFERENCE_DIR / "scenes.json").read_text(encoding="utf8"))
    detail_targets = {}
    for name in dict.fromkeys((*SCENES, *references)):
        entry = references.get(name, {})
        if "image" in entry:
            views = list(reference_views(REFERENCE_DIR / entry["image"], 24))
            detail_targets[name] = torch.stack(
                [image_vector(im, DETAIL_SIZE) for im in views]
            )
            rows[name] = [image_vector(im) for im in views]
        else:
            rows[name] = [image_vector(scene(name, n)) for n in range(24)]
    return rows, detail_targets, references


def fit_detail(examples, names, targets, images, mean, basis, scale):
    # Regress the high-frequency residual on the same visual code as the 32px readout.
    # Native 32px scenes have zero residual and constrain cross-talk between subjects.
    z = ((images - mean) @ basis) / scale
    design = torch.cat((z, torch.ones(len(z), 1)), dim=1)
    rhs = torch.zeros(design.shape[1], DETAIL_SIZE * DETAIL_SIZE * 3)
    start = 0
    for name in names:
        end = start + len(examples[name])
        if name in targets:
            base = enlarge_image(
                images[start:end].reshape(-1, SIZE, SIZE, 3), DETAIL_SIZE
            )
            rhs += design[start:end].T @ (targets[name] - base.flatten(1))
        start = end
    ridge = torch.linalg.solve(
        design.T @ design + 0.025 * torch.eye(design.shape[1]), rhs
    )
    return dict(detail_size=DETAIL_SIZE, detail_paint=ridge[:-1], detail_bias=ridge[-1])


@torch.inference_mode()
def run(output=WEIGHTS, report_folder=None, optical_basis=False):
    from cardinal_connectome import Connectome
    from embodied_policy import features

    torch.set_num_threads(2)
    torch.manual_seed(783)
    examples, detail_targets, references = training_set()
    names = sorted(examples)
    index = {s: i for i, s in enumerate(names)}
    proto = torch.stack([torch.stack(examples[n]).mean(0) for n in names])
    images = torch.cat([torch.stack(examples[n]) for n in names])
    mean = images.mean(0)
    # Reserve optical colour and luminance gradients; learn shape from the residual.
    line = torch.linspace(-1, 1, SIZE)
    gy, gx = torch.meshgrid(line, line, indexing="ij")
    low = torch.stack(
        [
            (plane[:, :, None] * channel).flatten()
            for plane in (torch.ones_like(gx), gx, gy)
            for channel in torch.eye(3)
        ],
        1,
    )
    low = torch.linalg.qr(low).Q
    centered = images - mean
    residual = centered - (centered @ low) @ low.T
    _, _, extra = torch.pca_lowrank(
        residual, q=DIM - low.shape[1] + 6, center=False, niter=4
    )
    basis = torch.cat((low, extra[:, : DIM - low.shape[1]]), 1)
    if not optical_basis:
        torch.manual_seed(783)
        _, _, principal = torch.pca_lowrank(centered, q=DIM + 8, center=False, niter=4)
        basis = principal[:, :DIM]
    raw = (proto - mean) @ basis

    def optical_scene(generator):
        rgb = torch.rand(3, generator=generator)
        field = (
            rgb
            + gx[:, :, None] * torch.randn(3, generator=generator) * 0.12
            + gy[:, :, None] * torch.randn(3, generator=generator) * 0.12
        )
        if torch.rand((), generator=generator) > 0.5:
            cut = int(torch.randint(6, 26, (), generator=generator))
            field[:cut] += (torch.rand(3, generator=generator) - 0.5) * 0.45
        return field.clamp(0, 1).flatten()

    sensor_rng = torch.Generator().manual_seed(914)
    optical = torch.stack([optical_scene(sensor_rng) for _ in range(90)])
    corners = torch.cartesian_prod(*[torch.tensor([0.0, 1.0])] * 3)
    extremes = corners[:, None, :].expand(-1, SIZE * SIZE, -1).reshape(8, -1)
    calibration = (
        torch.cat((raw, (optical - mean) @ basis, (extremes - mean) @ basis))
        if optical_basis
        else raw
    )
    scale = calibration.abs().amax(0).clamp_min(0.01) * 1.03
    cues = raw / scale
    paint = scale[:, None] * basis.T
    semantic = F.normalize(
        torch.cat([features(names[i : i + 32]) for i in range(0, len(names), 32)]),
        dim=1,
    )
    print("Visual concepts", len(names), "training images", len(images), flush=True)
    brain = Connectome()
    pop = VisualPopulation(brain.graph)
    brain.visual.population = pop
    visual = brain.graph.inputs["vision"]
    rng = torch.Generator().manual_seed(8011)

    def episode(code):
        # An independently sampled physiological starting condition, visual background and spike phase.
        brain.rates.uniform_(0.015, 0.22, generator=rng)
        brain.spiking.membrane.uniform_(0.0, 1.0, generator=rng)
        brain.spiking.trace.uniform_(0.0, 0.25, generator=rng)
        pop.current = None
        pop.shadow_rates = None
        base = torch.zeros_like(brain.rates)
        background = float(torch.rand((), generator=rng)) * 0.55
        for ix in visual:
            base[ix] = background
        for _ in range(3):
            brain.advance(base, 0.2)
        drive = base.clone()
        pop.drive(drive, code)
        obs = []
        for step in range(9):
            brain.advance(drive, 0.2)
            if step in (2, 5, 8):
                obs.append(pop.response(brain.rates, brain.spiking.trace))
        return obs

    ids = torch.randperm(len(names), generator=rng).tolist()
    hold = ids[::6]
    train = [i for i in ids if i not in set(hold)]
    xs = []
    ys = []
    for i in train:
        samples = episode(cues[i])
        xs += samples
        ys.extend([cues[i]] * len(samples))
    # Mixtures train interpolation and reduce reliance on isolated familiar objects.
    for j in range(40):
        a, b = train[j % len(train)], train[-j - 1]
        code = 0.5 * (cues[a] + cues[b])
        xs += episode(code)
        ys.extend([code] * 3)
    for image in optical if optical_basis else ():
        code = ((image - mean) @ basis) / scale
        xs += episode(code)
        ys.extend([code] * 3)
    X, Y = torch.stack(xs), torch.stack(ys)
    xm, ym = X.mean(0), Y.mean(0)
    xc = X - xm
    W = torch.linalg.solve(xc.T @ xc + 0.012 * torch.eye(xc.shape[1]), xc.T @ (Y - ym))
    readout = dict(
        input_mean=xm, code_mean=ym, from_activity=W, paint=paint, canvas_mean=mean
    )
    data = dict(
        index=index,
        names=names,
        cues=cues,
        semantic=semantic,
        readout=readout,
        paired_reference=True,
    )
    captions = [
        (index[name], caption)
        for name, entry in references.items()
        for caption in entry["captions"]
    ]
    data["caption_ids"] = torch.tensor([idx for idx, _ in captions])
    data["caption_vectors"] = F.normalize(features([s for _, s in captions]), dim=1)
    data["descriptions"] = {
        n: cfg["description"] for n, cfg in references.items() if "description" in cfg
    }
    data["planner_subjects"] = [
        n for n, cfg in references.items() if cfg.get("planner_choice")
    ]
    if not optical_basis:
        readout.update(
            fit_detail(examples, names, detail_targets, images, mean, basis, scale)
        )
    d = (
        report_folder
        or ROOT / "artifacts/cardinal-world/connectomes/visual-imagination"
    )
    d.mkdir(exist_ok=True, parents=True)
    responses = torch.stack([episode(cues[i])[-1] for i in hold])
    actual = torch.stack([decode_activity(x, readout).reshape(-1) for x in responses])
    truth = proto[hold]
    baseline = mean.expand_as(truth)
    scrambled = actual.roll(1, 0)
    nearest = torch.cdist(actual, truth).argmin(1)
    metric = lambda a, b: round(float(F.mse_loss(a, b)), 6)
    checks = {}
    for n in ("sky", "jogging", "fishing", "sleeping", "bread", "adult attraction"):
        s = episode(cues[index[n]])[-1]
        out = decode_activity(s, readout)
        Image.fromarray((out.numpy() * 255).round().astype("uint8")).resize(
            (192, 192), Image.Resampling.NEAREST
        ).save(d / (n.replace(" ", "-") + ".png"))
        checks[n] = {
            "response_norm": round(float(s.norm()), 4),
            "mse": metric(out.reshape(-1), proto[index[n]]),
        }
        if n in detail_targets and "detail_size" in readout:
            detailed = decode_activity(s, readout, detail=True)
            target = detail_targets[n].mean(0).reshape(DETAIL_SIZE, DETAIL_SIZE, 3)
            checks[n].update(
                detail_mse=metric(detailed, target),
                upsampled_mse=metric(enlarge_image(out, DETAIL_SIZE), target),
                zero_signal_detail_mse=metric(
                    decode_activity(torch.zeros_like(s), readout, detail=True), target
                ),
            )
            if checks[n]["detail_mse"] >= min(
                checks[n]["upsampled_mse"], checks[n]["zero_signal_detail_mse"]
            ):
                raise RuntimeError(
                    "Detail readout failed its controls for "
                    + n
                    + ": "
                    + str(checks[n])
                )
            Image.fromarray((detailed.numpy() * 255).round().astype("uint8")).save(
                d / (n.replace(" ", "-") + "-detail.png")
            )
    masked = (
        decode_activity(torch.zeros_like(responses[0]), readout)
        .reshape(-1)
        .expand_as(truth)
    )
    extra_targets = torch.stack([optical_scene(sensor_rng) for _ in range(16)])
    optical_predictions = torch.stack(
        [
            decode_activity(
                episode(((s - mean) @ basis) / scale)[-1], readout
            ).flatten()
            for s in extra_targets
        ]
    )
    report = dict(
        image_size=SIZE,
        visual_code=DIM,
        concepts=len(names),
        training_images=len(images),
        distinct_circuit_training=len(train),
        withheld_circuit_concepts=len(hold),
        withheld_names=[names[i] for i in hold],
        matching=int((nearest == torch.arange(len(hold))).sum()),
        mse=metric(actual, truth),
        zero_signal_mse=metric(masked, truth),
        shuffled_mse=metric(scrambled, truth),
        mean_image_mse=metric(baseline, truth),
        optical_calibration=len(optical) if optical_basis else 0,
        optical_holdout=len(extra_targets),
        optical_mse=metric(optical_predictions, extra_targets),
        optical_shuffled_mse=metric(optical_predictions.roll(1, 0), extra_targets),
        fly_cells=pop.fly.numel(),
        human_parcels=pop.human.numel(),
        examples=checks,
        detail_size=readout.get("detail_size", SIZE),
        visual_reference_sha256={
            n: hashlib.sha256((REFERENCE_DIR / cfg["image"]).read_bytes()).hexdigest()
            for n, cfg in references.items()
            if "image" in cfg
        },
        calibration="held-out concepts excluded from neural readout calibration; visual concept encoder saw their appearances",
    )
    if (
        report["mse"] >= min(report["zero_signal_mse"], report["shuffled_mse"])
        or report["matching"] < len(hold) * 0.65
    ):
        raise RuntimeError(
            "Neural image reconstruction failed its calibration controls: "
            + str(report)
        )
    temp = output.with_suffix(".pending")
    torch.save(data, temp)
    temp.replace(output)
    report["weights_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    (d / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(
        {k: v for k, v in report.items() if k not in ("examples", "withheld_names")},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WEIGHTS)
    parser.add_argument("--report-folder", type=Path)
    parser.add_argument(
        "--optical-basis",
        action="store_true",
        help="Reserve optical colour channels and calibrate on first-person fields.",
    )
    args = parser.parse_args()
    run(args.output, args.report_folder, args.optical_basis)
