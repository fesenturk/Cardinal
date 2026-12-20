"""Convert and verify the furnished mansion for Cardinal's private Minecraft server."""

from collections import Counter, defaultdict
from collections import deque
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
import zlib
from zipfile import ZipFile
import nbtlib as nbt
import numpy as np
from palace_rooms import furnish, ROOMS

from local_server import LAB, SERVER, jdk
from roleplay_house import DATA, WORLD, REGION, chunks, indices, submit

ESTATE = LAB / "grand-estate"
INPUT = ESTATE / "BuiltmoreMansion_by_ChocAndRoll.mcworld"
JAVA = ESTATE / "java"
REPORT = ESTATE / "estate.json"
SOURCE = (
    "https://www.curseforge.com/minecraft-bedrock/maps/builtmore-mansion/files/9365394"
)
MAP_HASH = "17c8f00b2be8ffe359140f482366f4ab767f0469b9247d5322bbdf317ce703dc"
CLI_HASH = "63148e587f5ee5a2ca7ebae1079b235c82ae4d1eff8f7a8a8a3398332513dda6"
SHIFT = (16384, 64, 16384)
PASSABLE = {"air", "light", "cave_air", "torch", "wall_torch", "lantern", "nether_wart"}


def clear(name):
    return name in PASSABLE or name.endswith("_carpet")


def convert():
    tool = ESTATE / "chunker-cli-1.21.0.jar"
    for p, digest in ((INPUT, MAP_HASH), (tool, CLI_HASH)):
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch for " + p.name)
    unpacked = ESTATE / "bedrock"
    unpacked.mkdir(exist_ok=True)
    with ZipFile(INPUT) as z:
        for item in z.infolist():
            if not (
                item.filename in ("level.dat", "levelname.txt")
                or re.fullmatch(r"db/[a-zA-Z0-9_.-]+", item.filename)
            ):
                continue
            dest = unpacked / item.filename
            dest.parent.mkdir(exist_ok=True)
            with z.open(item) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
    subprocess.run(
        [
            str(jdk() / "java.exe"),
            "-Xmx1400m",
            "-jar",
            str(tool),
            "-i",
            str(unpacked),
            "-f",
            "JAVA_26_3",
            "-o",
            str(JAVA),
        ],
        check=True,
    )
    if not (JAVA / "level.dat").is_file():
        raise RuntimeError("Chunker did not produce a Java world")


def source_regions():
    return sorted(
        (JAVA / "dimensions/minecraft/overworld/region").glob("*.mca")
    ) or sorted((JAVA / "region").glob("*.mca"))


def state_name(block):
    if isinstance(block, str):
        return str(block).removeprefix("minecraft:")
    return str(block.get("id", block.get("Name", ""))).removeprefix("minecraft:")


def properties(block):
    return (
        {}
        if isinstance(block, str)
        else block.get("properties", block.get("Properties", {}))
    )


def inventory():
    total = Counter()
    bounds = []
    bed_y = Counter()
    for file in source_regions():
        for chunk in chunks(file.read_bytes()):
            touched = False
            for section in chunk.get("sections", []):
                states = section.get("block_states")
                if not states:
                    continue
                raw = states["palette"]
                labels = [state_name(i) for i in raw]
                amounts = np.bincount(indices(states), minlength=len(raw))
                for state, name, count in zip(raw, labels, amounts):
                    total[name] += int(count)
                    if (
                        name.endswith("_bed")
                        and properties(state).get("part") == "head"
                    ):
                        bed_y[int(section["Y"]) * 16] += int(count)
                touched |= bool(
                    set(labels) - {"air", "stone", "dirt", "grass_block", "bedrock"}
                )
            if touched:
                bounds.append((int(chunk["xPos"]), int(chunk["zPos"])))
    print(
        "Regions:",
        [p.name for p in source_regions()],
        "built chunks bounds:",
        [(min(x), max(x)) for x in zip(*bounds)],
        "bed heads by section:",
        bed_y,
    )
    print(total.most_common(100))


class Building:
    def __init__(self):
        self.blocks = {}
        self.beds = {}
        self.features = defaultdict(list)
        self.counts = Counter()
        for file in source_regions():
            for chunk in chunks(file.read_bytes()):
                cx, cz = int(chunk["xPos"]) * 16, int(chunk["zPos"]) * 16
                for section in chunk["sections"]:
                    cy = int(section["Y"]) * 16
                    states = section.get("block_states")
                    if not states or cy < 0:
                        continue
                    palette = states["palette"]
                    ids = indices(states)
                    for i, state in enumerate(palette):
                        name = state_name(state)
                        if name in (
                            "air",
                            "cave_air",
                            "light",
                            "stone",
                            "bedrock",
                            "dirt",
                        ):
                            continue
                        cells = np.flatnonzero(ids == i)
                        self.counts[name] += len(cells)
                        for index in cells:
                            p = (
                                cx + int(index % 16),
                                cy + int(index // 256),
                                cz + int(index // 16 % 16),
                            )
                            self.blocks[p] = name
                            self.features[name].append(p)
                            if name.endswith("_bed"):
                                self.beds[p] = dict(properties(state))
        self.floors = sorted(
            set(
                y
                for (x, y, z), props in self.beds.items()
                if props.get("part") == "head"
            )
        )
        self.directions = {
            "south": (0, 1),
            "north": (0, -1),
            "east": (1, 0),
            "west": (-1, 0),
        }
        for (x, y, z), properties_ in self.beds.items():
            dx, dz = self.directions[str(properties_["facing"])]
            if properties_["part"] == "head":
                dx, dz = -dx, -dz
            other = self.beds.get((x + dx, y, z + dz))
            if (
                not other
                or other["part"] == properties_["part"]
                or other["facing"] != properties_["facing"]
            ):
                raise RuntimeError("Unpaired bed in converted map")

    def free(self, x, y, z):
        below = self.blocks.get((x, y - 1, z), "grass_block" if y == 0 else "air")
        return (
            not clear(below)
            and below not in ("water", "lava", "oak_fence")
            and clear(self.blocks.get((x, y, z), "air"))
            and clear(self.blocks.get((x, y + 1, z), "air"))
        )

    def footprint(self):
        x = [p[0] for p in self.blocks]
        y = [p[1] for p in self.blocks]
        z = [p[2] for p in self.blocks]
        return [min(x), min(y), min(z)], [max(x), max(y), max(z)]

    def paths(self, entry):
        lo, hi = self.footprint()
        visited = {entry}
        queue = deque([entry])
        lo = [min(v, start) for v, start in zip(lo, entry)]
        hi = [max(v, start) for v, start in zip(hi, entry)]
        while queue:
            x, y, z = queue.popleft()
            for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                a, b = x + dx, z + dz
                if not lo[0] - 2 <= a <= hi[0] + 2 or not lo[2] - 2 <= b <= hi[2] + 2:
                    continue
                for h in (y, y + 1, y - 1):
                    p = (a, h, b)
                    if h < lo[1] or h > hi[1] or not self.free(*p):
                        continue
                    if p not in visited:
                        visited.add(p)
                        queue.append(p)
                    break
        return visited

    def summary(self):
        entry = (70, 0, -48)
        if not self.free(*entry):
            raise RuntimeError("Source gate is blocked")
        reachable = self.paths(entry)
        heads = [p for p, props in self.beds.items() if props["part"] == "head"]

        def approach(point):
            x, y, z = point
            choices = [
                (x + dx, y, z + dz)
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (x + dx, y, z + dz) in reachable
            ]
            return choices[0] if choices else None

        report = dict(
            map_source=SOURCE,
            source_sha256=MAP_HASH,
            origin_shift=SHIFT,
            footprint=self.footprint(),
            bed_pairs=len(heads),
            counts=dict(self.counts.most_common()),
            source_bed_elevations=self.floors,
            reachable_cells=len(reachable),
            beds_with_walkable_adjacent_head=sum(
                approach(p) is not None for p in heads
            ),
            waypoints={},
            landmarks={},
        )
        wanted = dict(
            bedroom="red_bed",
            library="bookshelf",
            kitchen="furnace",
            apothecary="brewing_stand",
            store="barrel",
        )
        for room, kind in wanted.items():
            points = heads if room == "bedroom" else self.features[kind]
            candidates = sorted(
                (p for p in points if approach(p)), key=lambda p: math.dist(p, entry)
            )
            if not candidates:
                raise RuntimeError("No reachable furnishing for " + room)
            p = candidates[0]
            report["waypoints"][room] = approach(p)
            report["landmarks"][room] = (kind, p)
        report["waypoints"]["gate"] = entry
        return report


def translated(p):
    return tuple(int(v + d) for v, d in zip(p, SHIFT))


def coordinates(p):
    return " ".join(map(str, translated(p)))


def blockstate(name, props=()):
    value = nbt.Compound({"id": nbt.String("minecraft:" + name)})
    if props:
        value["properties"] = nbt.Compound({k: nbt.String(v) for k, v in props})
    return value


def encode_states(palette, values):
    states = nbt.Compound({"palette": nbt.List[nbt.Compound](palette)})
    if len(palette) > 1:
        bits = max(4, (len(palette) - 1).bit_length())
        per = 64 // bits
        pos = np.arange(4096, dtype=np.uint64)
        words = np.zeros((4096 + per - 1) // per, dtype=np.uint64)
        np.bitwise_or.at(
            words,
            (pos // per).astype(int),
            values.astype(np.uint64) << ((pos % per) * bits),
        )
        states["data"] = nbt.LongArray(words.view(np.int64))
    return states


def translated_chunk(chunk, section_edits):
    cx, cz = int(chunk["xPos"]), int(chunk["zPos"])
    tags = []
    for e in chunk["block_entities"]:
        e["x"] = nbt.Int(int(e["x"]) + SHIFT[0])
        e["y"] = nbt.Int(int(e["y"]) + SHIFT[1])
        e["z"] = nbt.Int(int(e["z"]) + SHIFT[2])
        tags.append(e)
    support = {
        "barrel",
        "furnace",
        "smoker",
        "brewing_stand",
        "lectern",
        "jukebox",
        "chest",
    }
    for section in chunk["sections"]:
        y = int(section["Y"])
        section["Y"] = nbt.Byte(y + SHIFT[1] // 16)
        changes = section_edits.get((cx, y, cz), {})
        if not changes and y != -4:
            continue
        states = section["block_states"]
        palette = list(states["palette"])
        values = indices(states)
        if y == -4:
            palette = [
                blockstate("stone") if state_name(b) == "bedrock" else b
                for b in palette
            ]
        keys = {
            (
                state_name(b),
                tuple(sorted((str(k), str(v)) for k, v in properties(b).items())),
            ): i
            for i, b in enumerate(palette)
        }
        for (x, by, z), key in changes.items():
            if key not in keys:
                keys[key] = len(palette)
                palette.append(blockstate(*key))
            values[(by % 16) * 256 + (z % 16) * 16 + x % 16] = keys[key]
            name = key[0]
            if name in support:
                px, py, pz = translated((x, by, z))
                tags.append(
                    nbt.Compound(
                        dict(
                            id=nbt.String("minecraft:" + name),
                            x=nbt.Int(px),
                            y=nbt.Int(py),
                            z=nbt.Int(pz),
                        )
                    )
                )
        section["block_states"] = encode_states(palette, values)
    for sy in range(-4, 0):
        values = np.zeros(4096, dtype=int)
        palette = [blockstate("deepslate")]
        if sy == -4:
            values[:256] = 1
            palette.append(blockstate("bedrock"))
        chunk["sections"].append(
            nbt.Compound(
                {
                    "Y": nbt.Byte(sy),
                    "biomes": nbt.Compound(
                        {"palette": nbt.List[nbt.String](["minecraft:plains"])}
                    ),
                    "block_states": encode_states(palette, values),
                }
            )
        )
    chunk["xPos"] = nbt.Int(cx + SHIFT[0] // 16)
    chunk["zPos"] = nbt.Int(cz + SHIFT[2] // 16)
    chunk["block_entities"] = nbt.List[nbt.Compound](tags)
    chunk["isLightOn"] = nbt.Byte(0)
    return chunk


def make_region(file, changes):
    data = bytearray(8192)
    for chunk in chunks(file.read_bytes()):
        chunk = translated_chunk(chunk, changes)
        stream = io.BytesIO()
        chunk.write(stream)
        zipped = zlib.compress(stream.getvalue(), 4)
        record = struct.pack(">IB", len(zipped) + 1, 2) + zipped
        count = (len(record) + 4095) // 4096
        sector = len(data) // 4096
        slot = 4 * (int(chunk["xPos"]) % 32 + 32 * (int(chunk["zPos"]) % 32))
        data[slot : slot + 4] = (sector << 8 | count).to_bytes(4, "big")
        data[4096 + slot : 4100 + slot] = int(time.time()).to_bytes(4, "big")
        data.extend(record + b"\0" * (count * 4096 - len(record)))
    return data


def verify_rooms(b, walk):
    rooms = []
    furniture = {
        "red_bed",
        "bookshelf",
        "brewing_stand",
        "furnace",
        "smoker",
        "barrel",
        "chest",
        "gold_block",
        "cake",
        "enchanting_table",
    }
    walls = {
        "stone_bricks",
        "quartz_block",
        "quartz_pillar",
        "chiseled_stone_bricks",
        "glass",
    }
    for y in b.floors:
        for start, end in ((1, 25), (32, 56)):
            dividers = [
                x
                for x in range(141)
                if sum(b.blocks.get((x, y + 3, z)) in walls for z in range(start, end))
                >= 20
            ]
            for x0, x1 in zip(dividers, dividers[1:]):
                if x1 - x0 < 8:
                    continue
                items = [
                    (p, b.blocks[p])
                    for x in range(x0 + 1, x1)
                    for z in range(start, end)
                    for h in range(y, y + 4)
                    if (p := (x, h, z)) in b.blocks and b.blocks[p] in furniture
                ]
                accessible = any(
                    (x, y, z) in walk
                    for x in range(x0 + 2, x1 - 1)
                    for z in range(start + 1, end - 1)
                )
                if not items or not accessible:
                    counts = Counter(
                        b.blocks.get((x, h, z), "air")
                        for x in range(x0 + 1, x1)
                        for h in (y, y + 1, y + 2)
                        for z in range(start, end)
                    )
                    raise RuntimeError(
                        f"Upper room y={y}, x={x0}..{x1}, z={start}..{end}, reachable={accessible}, contents={counts.most_common(12)}"
                    )
                p, name = items[0]
                rooms.append((name, p))
    return rooms


def prepare_grand():
    if REPORT.exists() and json.loads(REPORT.read_text()).get("published"):
        raise RuntimeError("The estate has already been installed")
    b = Building()
    report = b.summary()
    edits, destinations, fixtures = furnish()
    upper = verify_rooms(b, b.paths(report["waypoints"]["gate"]))
    if len(upper) < 40:
        raise RuntimeError("Too few separate furnished rooms measured")
    for p, (name, _) in edits.items():
        b.blocks[p] = name
    walk = b.paths(report["waypoints"]["gate"])
    if any(p not in walk for p in destinations.values()):
        raise RuntimeError("A furnished lower room is unreachable from the front gate")
    report["source_enclosed_rooms"] = len(upper)
    report["new_rooms"] = list(ROOMS)
    report["verified_rooms"] = len(upper) + len(ROOMS)
    upper.extend((b.blocks[p], p) for p in fixtures.values())
    report["waypoints"].update(destinations)
    report["waypoints"]["foyer"] = (70, 0, 4)
    report["waypoints"]["suite"] = (12, -7, 44)
    for label, p in report["waypoints"].items():
        if p not in walk:
            near = [v for v in walk if v[1] == p[1] and math.dist(v, p) <= 3]
            if not near:
                raise RuntimeError("Obstructed estate destination: " + label)
            report["waypoints"][label] = min(near, key=lambda v: (math.dist(v, p), v))
    allheads = [
        (p, {"part": "head", "facing": str(s["facing"])})
        for p, s in b.beds.items()
        if s["part"] == "head"
    ]
    allheads.extend(
        (p, dict(props))
        for p, (name, props) in edits.items()
        if name.endswith("_bed") and dict(props)["part"] == "head"
    )
    if any(
        not any(
            (x + dx, y, z + dz) in walk for dx, dz in ((0, 1), (0, -1), (1, 0), (-1, 0))
        )
        for (x, y, z), _ in allheads
    ):
        raise RuntimeError("A bed is inaccessible")
    report["finished_beds"] = len(allheads)
    report["reachable_cells_after_furnishing"] = len(walk)
    changes = defaultdict(dict)
    for p, key in edits.items():
        changes[tuple(v // 16 for v in p)][p] = key
    staged = ESTATE / "regions"
    staged.mkdir(exist_ok=True)
    targets = []
    for file in source_regions():
        _, rx, rz, _ = file.name.split(".")
        name = f"r.{int(rx) + SHIFT[0] // 512}.{int(rz) + SHIFT[2] // 512}.mca"
        if any(
            (REGION.parent / k / name).exists() for k in ("region", "entities", "poi")
        ):
            raise RuntimeError("Destination region is already used: " + name)
        raw = make_region(file, changes)
        target = staged / name
        target.write_bytes(raw)
        if not all(
            int(c["xPos"]) // 32 == int(rx) + SHIFT[0] // 512
            and int(c["zPos"]) // 32 == int(rz) + SHIFT[2] // 512
            for c in chunks(raw)
        ):
            raise RuntimeError("Chunk relocation mismatch")
        targets.append(name)
    report["new_region_files"] = targets
    build_functions(report, upper, allheads)
    REPORT.write_text(json.dumps(report, indent=2))
    print(
        "Checked",
        len(upper),
        "furnished rooms and",
        len(allheads),
        "reachable bed pairs across five floors",
        flush=True,
    )


def build_functions(report, rooms, beds):
    out = DATA.parent / "cardinal_palace" / "function"
    out.mkdir(parents=True, exist_ok=True)

    def write(name, commands):
        (out / (name + ".mcfunction")).write_text(
            "\n".join(commands) + "\n", encoding="utf8"
        )

    for label, p in report["waypoints"].items():
        x, y, z = translated(p)
        write(label, [f"tp @s {x + 0.5} {y + 0.063} {z + 0.5} 150 0"])
    write("home", ["function cardinal_palace:suite"])
    shutil.copyfile(
        Path(__file__).with_name("estate_here.mcfunction"), out / "here.mcfunction"
    )
    write(
        "guide",
        [
            'tellraw @s {"text":"Builtmore Mansion • /function cardinal_palace:foyer, bedroom, suite, dining, lounge, cinema, music, billiards, library, kitchen, spa, studio or gate. Walk the east gallery stairs to the twelve lower rooms."}'
        ],
    )
    load = f"{SHIFT[0] - 24} {SHIFT[2] - 48} {SHIFT[0] + 164} {SHIFT[2] + 80}"
    write("prepare", ["forceload add " + load])
    commands = [
        "scoreboard objectives add cardinal_estate dummy",
        "scoreboard players set #rooms cardinal_estate 0",
        "scoreboard players set #beds cardinal_estate 0",
        "data remove storage cardinal_palace:state verified",
    ]
    for name, p in rooms:
        commands.append(
            f"execute if block {coordinates(p)} minecraft:{name} run scoreboard players add #rooms cardinal_estate 1"
        )
    for (x, y, z), properties_ in beds:
        dx, dz = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}[
            properties_["facing"]
        ]
        name = "blue_bed" if y < 0 else "red_bed"
        commands.append(
            f"execute if block {coordinates((x, y, z))} minecraft:{name}[part=head] if block {coordinates((x - dx, y, z - dz))} minecraft:{name}[part=foot] run scoreboard players add #beds cardinal_estate 1"
        )
    condition = f"execute if score #rooms cardinal_estate matches {len(rooms)} if score #beds cardinal_estate matches {len(beds)}"
    write(
        "verify",
        commands
        + [
            condition
            + " run data modify storage cardinal_palace:state verified set value 1b",
            condition
            + f" run say Builtmore verified on Paper: {len(rooms)} furnished rooms and {len(beds)} complete beds.",
        ],
    )
    x, y, z = translated(report["waypoints"]["suite"])
    write(
        "finish",
        [
            "execute unless data storage cardinal_palace:state verified run return 0",
            "execute if data storage cardinal_palace:state installed run forceload remove "
            + load,
            "execute if data storage cardinal_palace:state installed run return 0",
            f"tp @e[tag=cardinal_player_body,limit=1] {x + 0.5} {y + 0.063} {z + 0.5} 150 0",
            f"tp @e[tag=cardinal_mara,limit=1] {x + 1.5} {y + 0.063} {z + 0.5} 150 0",
            "data modify storage cardinal_palace:state installed set value 1b",
            "forceload remove " + load,
            "say Cardinal and Mara are in the furnished suite at Builtmore Mansion. Use /cardinal visit to join them.",
        ],
    )
    # Preserve the guesthouse destinations while directing the management commands at the new venue.
    for name in ("prepare", "verify", "finish", "home"):
        path = DATA / "function" / (name + ".mcfunction")
        old = (
            DATA
            / "function"
            / ("guesthouse" + ("" if name == "home" else "_" + name) + ".mcfunction")
        )
        if not old.exists():
            shutil.copy2(path, old)
        path.write_text("function cardinal_palace:" + name + "\n", encoding="utf8")


def publish():
    data = json.loads(REPORT.read_text())
    if data.get("published"):
        raise RuntimeError("These regions were previously published")
    for name in data["new_region_files"]:
        if any(
            (REGION.parent / k / name).exists() for k in ("region", "entities", "poi")
        ):
            raise RuntimeError("Destination region exists: " + name)
    for name in data["new_region_files"]:
        tmp = REGION / (name + ".cardinal-new")
        shutil.copy2(ESTATE / "regions" / name, tmp)
        tmp.rename(REGION / name)
    data["published"] = True
    REPORT.write_text(json.dumps(data, indent=2))
    submit("reload")
    time.sleep(4)
    submit("prepare")


def activate():
    data = json.loads(REPORT.read_text())
    if not data.get("published") or data.get("active"):
        raise RuntimeError("The new mansion is not awaiting activation")
    log = SERVER / "logs/latest.log"
    offset = log.stat().st_size

    def observed(s):
        with log.open("rb") as src:
            src.seek(offset)
            return s.encode() in src.read()

    for _ in range(5):
        submit("verify")
        time.sleep(2)
        if observed("Builtmore verified on Paper:"):
            break
    else:
        raise RuntimeError(
            "Native room and bed verification did not pass. Cardinal stays at the current house."
        )
    submit("finish")
    time.sleep(1)
    if not observed("Cardinal and Mara are in the furnished suite"):
        raise RuntimeError("No placement acknowledgement")
    data["active"] = True
    REPORT.write_text(json.dumps(data, indent=2))
    print(
        "Verified on Paper:",
        data["verified_rooms"],
        "rooms,",
        data["finished_beds"],
        "complete beds; suite",
        translated(data["waypoints"]["suite"]),
    )


def routes():
    b = Building()
    edits, _, _ = furnish()
    for p, (name, _) in edits.items():
        b.blocks[p] = name
    points = b.paths((70, 0, -48))
    np.savez_compressed(
        ESTATE / "walkable.npz", cells=np.array(sorted(points), dtype=np.int16)
    )
    print("Navigation cells validated from the front gate:", len(points))


if __name__ == "__main__":
    if sys.argv[1] == "survey":
        b = Building()
        r = b.summary()
        print(json.dumps(r, indent=2))
        (ESTATE / "survey.json").write_text(json.dumps(r, indent=2))
    else:
        {
            "convert": convert,
            "inventory": inventory,
            "prepare": prepare_grand,
            "publish": publish,
            "activate": activate,
            "routes": routes,
        }[sys.argv[1]]()
