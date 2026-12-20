"""Landmark navigation in Cardinal's furnished home, with local collision checks in Paper."""

from collections import deque
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import numpy as np


ESTATE = Path(__file__).resolve().parent / "artifacts/cardinal-minecraft/grand-estate"


@lru_cache(maxsize=1)
def floorplan():
    path = ESTATE / "walkable.npz"
    report = ESTATE / "estate.json"
    if not path.is_file() or not report.is_file():
        return None
    data = json.loads(report.read_text())
    if not data.get("active"):
        return None
    with np.load(path, allow_pickle=False) as f:
        cells = {tuple(row) for row in f["cells"].astype(int).tolist()}
    landmarks = {name: tuple(v) for name, v in data["waypoints"].items()}
    landmarks["stairs"] = (124, -7, 28)
    landmarks["hall"] = (123, 0, 28)
    return tuple(data["origin_shift"]), cells, landmarks


def estate_room(position):
    if not position or not (
        16360 <= position[0] <= 16548
        and 16348 <= position[2] <= 16464
        and 54 <= position[1] <= 119
    ):
        return ""
    model = floorplan()
    if not model:
        return ""
    shift, _, places = model
    x, y, z = (v - d for v, d in zip(position, shift))
    names = (
        "suite",
        "dining",
        "kitchen",
        "lounge",
        "cinema",
        "library",
        "spa",
        "music",
        "dressing",
        "studio",
        "billiards",
        "conservatory",
    )
    for name in names:
        if name not in places:
            continue
        a, b, c = places[name]
        if abs(y - b) < 2 and abs(x - a) < 9 and abs(z - c) < 4:
            return name + " in Builtmore Mansion"
    return "Builtmore Mansion"


def landmark(line, position):
    q = line.casefold()
    if not re.search(
        r"^(?:@?cardinal[, ]+)?(?:please |can you |could you |let's |lets )?(?:go|take me|lead me|head|find|walk|come|climb|enter|show me the way)\b",
        q.strip(),
    ):
        return ""
    if re.search(r"\b(to me|with me|up here|down here|follow me|what if)\b", q):
        return ""
    if re.search(r"\b(?:enter (?:the |this )?house|entrance|foyer)\b", q):
        name = "foyer"
    elif re.search(r"\b(?:stairs|staircase|steps)\b", q):
        name = "stairs"
    else:
        name = next(
            (
                k
                for k in (
                    "suite",
                    "bedroom",
                    "dining",
                    "kitchen",
                    "lounge",
                    "cinema",
                    "library",
                    "spa",
                    "studio",
                    "gate",
                    "hall",
                    "music",
                    "billiards",
                    "dressing",
                    "conservatory",
                    "apothecary",
                )
                if re.search(r"\b" + k + r"\b", q)
            ),
            "",
        )
    if not name or not position:
        return ""
    model = floorplan()
    if not model:
        return ""
    shift, _, landmarks = model
    x, y, z = (v - d for v, d in zip(position, shift))
    return (
        name
        if name in landmarks and -35 <= x <= 175 and -15 <= y <= 60 and -55 <= z <= 90
        else ""
    )


@lru_cache(maxsize=18)
def routes_to(name):
    _, cells, landmarks = floorplan()
    terminal = landmarks[name]
    parent = {terminal: terminal}
    queue = deque([terminal])
    while queue:
        x, y, z = point = queue.popleft()
        for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            for yy in (y, y + 1, y - 1):
                near = (x + dx, yy, z + dz)
                if near in cells and near not in parent:
                    parent[near] = point
                    queue.append(near)
    return parent


def waypoint(name, position):
    shift, _, places = floorplan()
    parent = routes_to(name)
    a, b, c = (v - d for v, d in zip(position, shift))
    x, y, z = math.floor(a), round(b), math.floor(c)
    point = (x, y, z)
    if point not in parent:
        candidates = [
            p
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for h in (-1, 0, 1)
            if (p := (x + i, y + h, z + j)) in parent
        ]
        if not candidates:
            return None
        point = min(
            candidates,
            key=lambda p: (
                (p[0] + 0.5 - a) ** 2 + (p[1] - b) ** 2 + (p[2] + 0.5 - c) ** 2
            ),
        )
    next_ = parent[point]
    direction = tuple(v - w for v, w in zip(next_, point))
    for _ in range(3):
        further = parent[next_]
        if tuple(v - w for v, w in zip(further, next_)) != direction:
            break
        next_ = further

    def world(p):
        return [p[0] + shift[0] + 0.5, p[1] + shift[1], p[2] + shift[2] + 0.5]

    return dict(name=name, goal=world(places[name]), step=world(next_))
