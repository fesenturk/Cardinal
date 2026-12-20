"""Build the local food prior from the installed game's item components and item artwork."""

import argparse
import base64
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image

from local_server import ROOT, RELEASE


def icon(archive, name):
    path = "assets/minecraft/textures/item/" + name + ".png"
    if path not in archive.NameToInfo:
        # Some variants refer to an existing texture via their item model.
        try:
            model = json.loads(archive.read(f"assets/minecraft/items/{name}.json"))[
                "model"
            ]["model"].split(":")[-1]
            for _ in range(5):
                spec = json.loads(archive.read(f"assets/minecraft/models/{model}.json"))
                if layer := spec.get("textures", {}).get("layer0"):
                    path = "assets/minecraft/textures/" + layer.split(":")[-1] + ".png"
                    break
                model = spec["parent"].split(":")[-1]
        except KeyError:
            pass
    try:
        with archive.open(path) as stream:
            source = Image.open(stream).convert("RGBA")
            source = source.crop((0, 0, source.width, min(source.width, source.height)))
            pixels = source.resize((16, 16), Image.Resampling.NEAREST).tobytes()
    except KeyError:
        return {}
    rgba = torch.tensor(list(pixels), dtype=torch.float32).reshape(-1, 4)
    opaque = rgba[rgba[:, 3] > 127, :3]
    if not opaque.numel():
        return {}
    # Cluster visible texels by their nearest ordinary colour. Transparent corners carry no colour.
    names = [
        "black",
        "grey",
        "white",
        "brown",
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "purple",
        "pink",
    ]
    reference = torch.tensor(
        [
            [26, 25, 26],
            [133, 133, 133],
            [232, 232, 227],
            [115, 69, 42],
            [189, 45, 45],
            [232, 138, 47],
            [229, 210, 63],
            [77, 140, 62],
            [65, 125, 187],
            [130, 70, 153],
            [222, 142, 166],
        ],
        dtype=torch.float32,
    )
    counts = torch.bincount(
        torch.cdist(opaque, reference).argmin(1), minlength=len(names)
    )
    colours = [
        names[i]
        for i in counts.argsort(descending=True)[:2]
        if counts[i] >= len(opaque) * 0.12
    ]
    return {"colours": colours, "rgba16": base64.b64encode(pixels).decode("ascii")}


def build(reports, client, output):
    blocks = json.loads((reports / "blocks.json").read_text())
    portions = {
        name.removeprefix("minecraft:")
        for name, block in blocks.items()
        if "bites" in block.get("properties", {})
    }
    catalog = {}
    with ZipFile(client) as archive:
        version = json.loads(archive.read("version.json"))["id"]
        if version != RELEASE["game"]:
            raise ValueError(
                f"Client version {version} differs from the server version {RELEASE['game']}"
            )
        for file in sorted((reports / "minecraft/components/item").glob("*.json")):
            components = json.loads(file.read_text())["components"]
            food = components.get("minecraft:food")
            if food is None and file.stem not in portions:
                continue
            catalog[file.stem] = {
                "nutrition": food["nutrition"] if food else None,
                **icon(archive, file.stem),
            }
    if not any(item["nutrition"] for item in catalog.values()):
        raise ValueError("No food components were found in the game report")
    output.write_text(
        json.dumps({"game": version, "items": catalog}, separators=(",", ":")),
        encoding="utf8",
    )
    print(
        version,
        len(catalog),
        "foods and portioned blocks,",
        sum("rgba16" in x for x in catalog.values()),
        "item images",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("client", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/embodied-action-policy/food-imagery.json",
    )
    args = parser.parse_args()
    build(args.reports, args.client, args.output)
