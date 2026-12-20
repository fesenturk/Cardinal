"""Install the block geometry of ArchtectCraft's Modern House 13 in Cardinal's private world."""

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import time
from zipfile import ZipFile
import zlib

import nbtlib as nbt
import numpy as np
from local_server import LAB, SERVER


SITE = LAB / "roleplay"
WORLD = SERVER / "cardinal-world"
PACK = WORLD / "datapacks" / "cardinal_house"
DATA = PACK / "data" / "cardinal_house"
ARCHIVE = SITE / "LA Mansion 13.zip"
SHA = "23e82b27cb53683d05538e7992df43c7d24302142011fa1d956f31fc4f6ca8f2"
SOURCE = "https://www.curseforge.com/minecraft/worlds/modern-house-13-java-edition/files/9174292"
REGION = WORLD / "dimensions/minecraft/overworld/region"
AIR = "minecraft:air"
NATURAL = {AIR, "minecraft:grass_block", "minecraft:bedrock", "minecraft:dirt"}
PLOT = (2304, 256)


def chunks(data):
    for offset in range(0, 4096, 4):
        sector = int.from_bytes(data[offset : offset + 3], "big") * 4096
        if not sector:
            continue
        size = struct.unpack_from(">I", data, sector)[0]
        if data[sector + 4] != 2:
            raise ValueError("Unexpected map chunk compression")
        yield nbt.File.parse(
            io.BytesIO(zlib.decompress(data[sector + 5 : sector + 4 + size]))
        )


def indices(states):
    palette = states["palette"]
    if len(palette) == 1:
        return np.zeros(4096, dtype=int)
    bits = max(4, (len(palette) - 1).bit_length())
    per = 64 // bits
    packed = np.asarray(states["data"], dtype=np.uint64)
    i = np.arange(4096, dtype=np.uint64)
    return ((packed[i // per] >> ((i % per) * bits)) & ((1 << bits) - 1)).astype(int)


def source_blocks():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected source archive")
    blocks = {}
    palette = {}
    floor_y = -61
    with ZipFile(ARCHIVE) as archive:
        for member in archive.namelist():
            if not member.startswith("LA Mansion 13/region/") or not member.endswith(
                ".mca"
            ):
                continue
            for chunk in chunks(archive.read(member)):
                for section in chunk["sections"]:
                    states = section.get("block_states")
                    if not states:
                        continue
                    raw = states["palette"]
                    names = [str(item["Name"]) for item in raw]
                    if set(names) <= NATURAL:
                        continue
                    lookup = []
                    use = []
                    for block, name in zip(raw, names):
                        if name in (
                            "minecraft:command_block",
                            "minecraft:chain_command_block",
                            "minecraft:repeating_command_block",
                            "minecraft:structure_block",
                            "minecraft:jigsaw",
                        ):
                            raise ValueError(
                                "Unexpected executable or structure block in source geometry"
                            )
                        props = tuple(
                            sorted(
                                (str(k), str(v))
                                for k, v in block.get("Properties", {}).items()
                            )
                        )
                        key = (name, props)
                        palette[key] = block
                        lookup.append(key)
                        use.append(name != AIR)
                    cells = indices(states)
                    cy = int(section["Y"]) * 16
                    selected = np.flatnonzero(np.asarray(use)[cells])
                    for idx in selected:
                        y = cy + int(idx // 256)
                        key = lookup[cells[idx]]
                        if y < floor_y or (y == floor_y and key[0] in NATURAL):
                            continue
                        x = int(chunk["xPos"]) * 16 + int(idx % 16)
                        z = int(chunk["zPos"]) * 16 + int((idx // 16) % 16)
                        blocks[x, y, z] = key
    # At ground level only the built landscaping is recorded. Default lawn and air are reconstructed.
    return blocks, palette, floor_y


def bounds(blocks):
    return [(min(axis), max(axis)) for axis in zip(*blocks)]


def foundations(blocks, palette, left, right, back, front, floor):
    """Restore the carved soil, pool lining and surfaces in the author's flat-world base."""
    with ZipFile(ARCHIVE) as z:
        for rx in range(left // 512, right // 512 + 1):
            for rz in range(back // 512, front // 512 + 1):
                for chunk in chunks(z.read(f"LA Mansion 13/region/r.{rx}.{rz}.mca")):
                    x0 = int(chunk["xPos"]) * 16
                    z0 = int(chunk["zPos"]) * 16
                    if x0 > right or x0 + 15 < left or z0 > front or z0 + 15 < back:
                        continue
                    states = next(
                        s["block_states"]
                        for s in chunk["sections"]
                        if int(s["Y"]) == floor // 16
                    )
                    decoded = indices(states)
                    raw = states["palette"]
                    for y in range(floor - 2, floor + 1):
                        expected = (
                            "minecraft:grass_block" if y == floor else "minecraft:dirt"
                        )
                        for x in range(max(left, x0), min(right, x0 + 15) + 1):
                            for zz in range(max(back, z0), min(front, z0 + 15) + 1):
                                value = raw[
                                    int(
                                        decoded[
                                            (y % 16) * 256 + (zz - z0) * 16 + x - x0
                                        ]
                                    )
                                ]
                                name = str(value["Name"])
                                if name == expected:
                                    continue
                                props = tuple(
                                    sorted(
                                        (str(k), str(v))
                                        for k, v in value.get("Properties", {}).items()
                                    )
                                )
                                key = name, props
                                palette[key] = value
                                blocks[x, y, zz] = key


def function(name, commands):
    path = DATA / "function" / (name + ".mcfunction")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(commands) + "\n", encoding="utf8")


def submit(action):
    path = SERVER / "admin.request.json"
    if path.exists():
        raise RuntimeError("Another operator command is pending")
    tmp = SERVER / "roleplay-map.request.tmp"
    tmp.write_text(json.dumps(dict(roleplay_map=action)), encoding="utf8")
    tmp.rename(path)
    deadline = time.monotonic() + 12
    while path.exists() and time.monotonic() < deadline:
        time.sleep(0.25)
    if path.exists():
        raise RuntimeError("World host did not acknowledge the command")


def prepare():
    x, z = PLOT
    target = REGION / f"r.{x // 512}.{z // 512}.mca"
    record = SITE / "plot.json"
    if not record.exists():
        if target.exists():
            raise RuntimeError("The proposed estate overlaps an existing region")
        record.write_text(
            json.dumps(
                dict(
                    plot=PLOT,
                    unused_region=target.name,
                    previously_generated=False,
                    source=SOURCE,
                ),
                indent=2,
            )
        )
    elif json.loads(record.read_text()).get("installed"):
        raise RuntimeError("The estate is already installed")
    PACK.mkdir(parents=True, exist_ok=True)
    (PACK / "pack.mcmeta").write_text(
        json.dumps(
            {
                "pack": {
                    "description": "Cardinal’s private roleplay estate",
                    "min_format": [121, 0],
                    "max_format": [121, 0],
                }
            }
        ),
        encoding="utf8",
    )
    # Load the candidate area, then release it to let Paper serialize its terrain.
    bounds = f"{x} {z} {x + 127} {z + 127}"
    function(
        "prepare",
        [
            "forceload add " + bounds,
            "schedule function cardinal_house:release_survey 100t replace",
        ],
    )
    function("release_survey", ["forceload remove " + bounds])
    submit("reload")
    time.sleep(4)
    submit("prepare")


def site_heights(width, depth):
    x0, z0 = (v - 32 for v in PLOT)
    region = REGION / f"r.{x0 // 512}.{z0 // 512}.mca"
    heights = np.full((192, 192), -999, dtype=int)
    water = heights.copy()
    for chunk in chunks(region.read_bytes()):
        x = int(chunk["xPos"]) * 16 - x0
        z = int(chunk["zPos"]) * 16 - z0
        if not (
            0 <= x < 192 and 0 <= z < 192 and str(chunk["Status"]) == "minecraft:full"
        ):
            continue
        i = np.arange(256, dtype=np.uint64)

        def surface(kind):
            words = np.asarray(chunk["Heightmaps"][kind], dtype=np.uint64)
            return (
                ((words[i // 7] >> (i % 7 * 9)) & 511).astype(int).reshape(16, 16)
                + int(chunk["yPos"]) * 16
                - 1
            )

        h = surface("MOTION_BLOCKING_NO_LEAVES")
        heights[z : z + 16, x : x + 16] = h
        water[z : z + 16, x : x + 16] = np.maximum(h - surface("OCEAN_FLOOR"), 0)
    choices = []
    for z in range(3, 190 - depth, 2):
        for x in range(3, 190 - width, 2):
            h = heights[z : z + depth, x : x + width]
            w = water[z : z + depth, x : x + width]
            if h.min() < -64:
                continue
            lo, mid, hi = np.percentile(h, [2, 50, 98])
            score = (hi - lo) + 0.32 * (h.max() - h.min()) + 17 * np.mean(w > 0)
            choices.append(
                (
                    float(score),
                    x + x0,
                    int(mid),
                    z + z0,
                    int(h.min()),
                    int(h.max()),
                    float(np.mean(w > 0)),
                )
            )
    if not choices:
        raise RuntimeError("The surveyed chunks have not been saved yet")
    return min(choices)


def stage_estate():
    record = SITE / "plot.json"
    data = json.loads(record.read_text())
    if data.get("installed"):
        raise RuntimeError("The imported estate is already live")
    blocks, pal, floor = source_blocks()
    (left, right), (_, top), (back, front) = bounds(blocks)
    left -= 3
    right += 3
    front += 3
    back -= 3
    width, depth = right - left + 1, front - back + 1
    foundations(blocks, pal, left, right, back, front, floor)
    base = floor - 2
    score, x, y, z, low, high, wet = site_heights(width, depth)
    dx, dy, dz = x - left, y - floor, z - back
    translation = lambda p: " ".join(map(str, (p[0] + dx, p[1] + dy, p[2] + dz)))
    destination = DATA / "structure"
    destination.mkdir(parents=True, exist_ok=True)
    # Place only author block states. No map player files, functions or entity NBT enter the live save.
    instructions = []
    samples = {}
    pieces = 0
    asset_blocks = 0
    for xoff in range(left, right + 1, 24):
        for zoff in range(back, front + 1, 24):
            sx = min(24, right - xoff + 1)
            sz = min(24, front - zoff + 1)
            palette = []
            indices_by_key = {}
            entries = []
            for (bx, by, bz), key in blocks.items():
                if not (xoff <= bx < xoff + sx and zoff <= bz < zoff + sz):
                    continue
                if key not in indices_by_key:
                    indices_by_key[key] = len(palette)
                    palette.append(pal[key])
                entries.append(
                    nbt.Compound(
                        {
                            "pos": nbt.List[nbt.Int]([bx - xoff, by - base, bz - zoff]),
                            "state": nbt.Int(indices_by_key[key]),
                        }
                    )
                )
                if key[0] in (
                    "minecraft:quartz_bricks",
                    "minecraft:black_stained_glass",
                    "minecraft:deepslate_tile_stairs",
                    "minecraft:water",
                    "minecraft:glowstone",
                ):
                    samples.setdefault(key[0], (bx, by, bz))
            if not entries:
                continue
            structure = nbt.File(
                {
                    "DataVersion": nbt.Int(4671),
                    "size": nbt.List[nbt.Int]([sx, top - base + 1, sz]),
                    "palette": nbt.List[nbt.Compound](palette),
                    "blocks": nbt.List[nbt.Compound](entries),
                    "entities": nbt.List[nbt.Compound]([]),
                }
            )
            structure.save(destination / f"wing_{pieces}.nbt", gzipped=True)
            instructions.append(
                f"place template cardinal_house:wing_{pieces} "
                + translation((xoff, base, zoff))
            )
            asset_blocks += len(entries)
            pieces += 1
    # The author's original lawn is flat. Grade only the dedicated new lot, in strips below the fill limit.
    grade = []
    for a in range(x, x + width, 12):
        end = min(x + width - 1, a + 11)
        if low - 2 <= y - 1:
            grade.append(
                f"fill {a} {low - 2} {z} {end} {y - 1} {z + depth - 1} minecraft:dirt"
            )
        grade.append(
            f"fill {a} {y} {z} {end} {y} {z + depth - 1} minecraft:grass_block"
        )
        for h in range(y + 1, max(high + 12, y + 19), 16):
            grade.append(
                f"fill {a} {h} {z} {end} {min(h + 15, max(high + 12, y + 19) - 1)} {z + depth - 1} minecraft:air"
            )
    entry = (-12 + dx, -60 + dy, 43 + dz)
    door = f"{entry[0] + 0.5:g} {entry[1]} {entry[2] + 0.5:g}"
    terrace = (entry[0] - 2, entry[1], entry[2] + 1)
    arrival = f"{terrace[0] + 0.5:g} {terrace[1]} {terrace[2] + 0.5:g}"
    # These are clear two-block columns from the original map's entrance.
    for bx, by, bz in ((-12, -60, 43), (-14, -60, 44)):
        if any(
            (bx, by + h, bz) in blocks
            and blocks[bx, by + h, bz][0] not in ("minecraft:short_grass",)
            for h in (0, 1)
        ):
            raise RuntimeError("Selected entrance is obstructed")
    load = f"{x} {z} {x + width - 1} {z + depth - 1}"
    function("prepare", ["forceload add " + load])
    function(
        "install",
        [
            "execute if data storage cardinal_house:state installed run return 0",
            *grade,
            *instructions,
            "function cardinal_house:verify",
        ],
    )
    check = " ".join(f"if block {translation(p)} {name}" for name, p in samples.items())
    function(
        "verify",
        [
            "execute "
            + check
            + " run data modify storage cardinal_house:state verified set value 1b",
            "execute "
            + check
            + " run say Cardinal estate verified: pool, glass, quartz, roof and lighting.",
        ],
    )
    function(
        "finish",
        [
            "execute unless data storage cardinal_house:state verified run return 0",
            "execute if data storage cardinal_house:state installed run return 0",
            f"tp @e[tag=cardinal_player_body,limit=1] {door} 90 0",
            f"tp @e[tag=cardinal_mara,limit=1] {arrival} 90 0",
            "data modify storage cardinal_house:state installed set value 1b",
            "forceload remove " + load,
            "say Cardinal and Mara are at Modern House 13. Use /cardinal visit to join Cardinal.",
        ],
    )
    function("home", [f"tp @s {door} 90 0"])
    data.update(
        source_files_sha256=SHA,
        origin=[x, y, z],
        dimensions=[width, top - base + 1, depth],
        entrance=list(entry),
        surveyed_min_y=low,
        surveyed_max_y=high,
        surveyed_water_fraction=round(wet, 4),
        pieces=pieces,
        author_blocks=asset_blocks,
        landmarks={k: translation(v) for k, v in samples.items()},
    )
    if len(samples) != 5:
        raise RuntimeError("Missing source verification landmarks")
    record.write_text(json.dumps(data, indent=2))
    print(json.dumps(data, indent=2), flush=True)
    submit("reload")
    time.sleep(4)
    submit("prepare")


def install_estate():
    record = SITE / "plot.json"
    data = json.loads(record.read_text())
    if data.get("installed") or "landmarks" not in data:
        raise RuntimeError(
            "The imported geometry is not staged or is already installed"
        )
    log = SERVER / "logs/latest.log"
    offset = log.stat().st_size

    def wait_log(fragment):
        until = time.monotonic() + 22
        while time.monotonic() < until:
            with log.open("rb") as fh:
                fh.seek(offset)
                if fragment.encode() in fh.read():
                    return
            time.sleep(0.3)
        raise RuntimeError("Server did not verify " + fragment)

    submit("install")
    wait_log("Cardinal estate verified: pool, glass, quartz, roof and lighting.")
    submit("finish")
    wait_log("Cardinal and Mara are at Modern House 13.")
    data["installed"] = True
    record.write_text(json.dumps(data, indent=2))
    print(
        "Server verified all five source landmarks. Estate installed at",
        data["entrance"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "prepare", "stage", "install"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
        raise SystemExit
    if action == "stage":
        stage_estate()
        raise SystemExit
    if action == "install":
        install_estate()
        raise SystemExit
    blocks, palette, floor = source_blocks()
    print("Source bounds", bounds(blocks), "floor", floor, "blocks", len(blocks))
    print(Counter(key[0] for key in blocks.values()).most_common(36))
