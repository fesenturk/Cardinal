"""Render one sampled window of transmitted recurrent synaptic current."""

from functools import lru_cache
from io import BytesIO
import json
import math
from pathlib import Path
import sys


SYNAPSE_FILENAME = "cardinal-synapses.png"


@lru_cache(maxsize=1)
def _drawing_tools():
    vendor = str(Path(__file__).resolve().parent / ".python-deps")
    if vendor not in sys.path:
        sys.path.append(vendor)
    from PIL import Image, ImageDraw, ImageFont

    return Image, ImageDraw, ImageFont


@lru_cache(maxsize=8)
def _font(size, bold=False):
    _, _, fonts = _drawing_tools()
    for name in (
        ("segoeuib.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "DejaVuSans.ttf")
    ):
        try:
            return fonts.truetype(name, size)
        except OSError:
            continue
    return fonts.load_default(size=size)


def _png(frame):
    buffer = BytesIO()
    frame.save(buffer, format="PNG", compress_level=3)
    return buffer.getvalue()


@lru_cache(maxsize=1)
def _face_mesh():
    """Share the desktop portrait's local MediaPipe geometry and landmark indices."""
    points, edges = [], set()
    for line in (
        Path(__file__)
        .with_name("cardinal_face_model.obj")
        .read_text(encoding="ascii")
        .splitlines()
    ):
        if line.startswith("v "):
            points.append(tuple(map(float, line.split()[1:])))
        elif line.startswith("f "):
            a, b, c = [int(vertex.split("/")[0]) - 1 for vertex in line.split()[1:]]
            edges.update(tuple(sorted(pair)) for pair in ((a, b), (b, c), (c, a)))
    return points, sorted(edges)


_LIDS = (
    (
        (33, 246, 161, 160, 159, 158, 157, 173, 133),
        (33, 7, 163, 144, 145, 153, 154, 155, 133),
    ),
    (
        (263, 466, 388, 387, 386, 385, 384, 398, 362),
        (263, 249, 390, 373, 374, 380, 381, 382, 362),
    ),
)
_UPPER_LIP = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308)
_LOWER_LIP = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308)


def _portrait(state, size=(246, 244)):
    """Frontal orthographic projection using the desktop rig's expression drives."""
    images, draws, _ = _drawing_tools()
    width, height = size
    frame = images.new("RGB", (2 * width, 2 * height), "#0d1822")
    draw = draws.Draw(frame)
    source = {**state["regulation"], **state["emotions"]}

    def strength(**weights):
        return max(
            0.0, *(source.get(name, 0.0) * weight for name, weight in weights.items())
        )

    def bell(value, spread):
        return math.exp(-((value / spread) ** 2))

    smile = strength(joy=1, happiness=1, warmth=0.6, affiliation=0.38, valence=0.52)
    sorrow = strength(sadness=1, loss=0.8, valence=-0.4)
    anger = strength(anger=1, irritability=1, frustration=1)
    fear = strength(fear=1, unease=0.67)
    wonder = strength(surprise=1, startle=1, curiosity=0.42, exploration=0.26)
    pain = strength(nociception=1, pain=1, soreness=0.68)
    disgust = strength(disgust=1, aversion=0.8)
    alert = strength(arousal=1, cortical_salience=0.45)
    gape = min(
        1.0, wonder * 0.88 + fear * 0.58 + pain * 0.26 + max(0.0, alert - 0.6) * 0.6
    )
    lid = {
        index: math.sin(i * math.pi / (len(row) - 1)) * side
        for upper, lower in _LIDS
        for row, side in ((upper, 1.0), (lower, -0.48))
        for i, index in enumerate(row)
    }
    scale = height / 13.0

    def project(x, y):
        return (width + x * scale, height * 1.04 - y * scale)

    base, edges = _face_mesh()
    projected = []
    for i, (x, y, z) in enumerate(base):
        ax = abs(x)
        brow = bell(y - 4.75, 0.85) * bell(ax - 3.35, 2.15)
        inner = max(0.0, min(1.0, (5.2 - ax) / 3.5))
        cheek = bell(y + 0.6, 1.8) * bell(ax - 4.2, 1.9)
        corner = bell(ax - 2.3, 1.02) * bell(y + 4.3, 0.96)
        jaw = max(0.0, min(1.0, (-y - 4.25) / 4.2))
        dx = math.copysign(1.0, x) * (
            corner * (smile * 0.35 - sorrow * 0.14)
            - brow * (anger * 0.32 + fear * 0.16) * inner
        )
        dy = brow * (
            wonder * 1.25
            + fear * 0.94
            + sorrow * (1.65 * inner - 0.48)
            - anger * (0.08 + 1.37 * inner)
            - pain * 0.36
        )
        dy += (
            cheek * (smile * 0.63 + disgust * 0.4)
            + corner * (smile * 0.96 - sorrow * 0.8 - disgust * 0.2)
            - jaw * gape * 1.14
        )
        if i in _UPPER_LIP:
            dy += gape * 0.24 + disgust * 0.45 - (1 - gape) * bell(x, 1.65) * 0.24
        if i in _LOWER_LIP:
            dy += -gape * 0.77 - sorrow * 0.19 + (1 - gape) * bell(x, 1.65) * 0.32
        dy += lid.get(i, 0.0) * (
            wonder * 0.4
            + fear * 0.34
            + alert * 0.055
            - anger * 0.2
            - smile * 0.15
            - pain * 0.26
        )
        projected.append(project(x + dx, y + dy))
    # Extend the cropped canonical forehead with the same ellipsoid as the desktop head.
    previous = []
    for j in range(11):
        polar = j * math.pi / 21.0
        row = [
            project(
                7.9 * math.cos(polar) * math.cos(i * math.pi / 24.0),
                3.0 + 9.85 * math.sin(polar) - 0.35 * math.sin(i * math.pi / 24.0),
            )
            for i in range(25)
        ]
        if previous:
            draw.line(row, fill="#164356", width=1)
            for i, p in enumerate(row):
                draw.line((previous[i], p), fill="#1c5469", width=1)
                if i:
                    draw.line((previous[i - 1], p), fill="#123341", width=1)
        previous = row
    last = []
    for yy, rx in (
        (-5.8, 3.8),
        (-7.5, 3.45),
        (-9.1, 3.2),
        (-10.6, 3.3),
        (-11.8, 4.1),
        (-13.1, 6.5),
    ):
        row = [
            project(
                rx * math.cos(i * math.pi / 18), yy - 0.6 * math.sin(i * math.pi / 18)
            )
            for i in range(19)
        ]
        if last:
            draw.line(row, fill="#193846", width=1)
            for i, p in enumerate(row):
                draw.line(
                    (last[i], p),
                    fill="#265a6d" if i in (2, 3, 15, 16) else "#173e50",
                    width=1,
                )
                if i:
                    draw.line((last[i - 1], p), fill="#183a46", width=1)
        last = row
    for a, b in edges:
        z = max(0.0, min(1.0, (base[a][2] + base[b][2] + 2) / 17))
        light = 0.30 + 0.65 * z
        color = (int(38 * light), int(145 * light), int(174 * light))
        draw.line((projected[a], projected[b]), fill=color, width=1 if z < 0.7 else 2)
    for upper, lower in _LIDS:
        rim = [projected[i] for i in (*upper, *reversed(lower))]
        draw.polygon(rim, fill="#53d8ea")
        l, r = projected[upper[0]], projected[upper[-1]]
        cx, cy = (
            (l[0] + r[0]) / 2,
            (projected[upper[4]][1] + projected[lower[4]][1]) / 2,
        )
        radius = min(
            abs(l[0] - r[0]) * 0.20,
            abs(projected[upper[4]][1] - projected[lower[4]][1]) * 0.48,
        )
        draw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius), fill="#0b364b"
        )
        draw.line(rim, fill="#a2faff", width=2)
    for row in (
        (70, 63, 105, 66, 107),
        (336, 296, 334, 293, 300),
        _UPPER_LIP,
        _LOWER_LIP,
    ):
        draw.line([projected[i] for i in row], fill="#62cddb", width=2)
    return frame.resize(size, images.Resampling.LANCZOS)


def _anatomical(sample, positioned):
    image_lib, draw_lib, _ = _drawing_tools()
    width, height = 930, 496
    background, title, quiet = "#101925", "#f0f4f7", "#adbfce"
    positive, negative = "#70d6b6", "#f2aa78"
    frame = image_lib.new("RGB", (width, height), background)
    draw = draw_lib.Draw(frame)

    def write(x, y, text, size, color=quiet, bold=False):
        draw.text((x, y), text, fill=color, font=_font(size, bold), anchor="lm")

    write(28, 34, "Transmitting synapses", 29, title, True)
    write(
        28,
        74,
        f"Step {sample['step']:,}   ·   {sample['window_ms']:g} ms window   ·   "
        f"{len(positioned)} shown   ·   {sample['eligible_in_sample']:,} active among {sample['candidate_count']:,} checked",
        17,
    )
    positions = {}
    for edge in positioned:
        for side in ("source", "target"):
            positions[edge[side]] = edge[side + "_xyz"]
    groups = {
        group: [n for n in positions if (n < sample["fly_nodes"]) == (group == "fly")]
        for group in ("fly", "human")
    }
    groups = {name: nodes for name, nodes in groups.items() if nodes}
    points = {}
    for index, (group, nodes) in enumerate(groups.items()):
        left = 26 + index * 453
        right = (width - 26) if len(groups) == 1 else left + 425
        top, bottom = 147, 401
        draw.rounded_rectangle(
            (left, 103, right, bottom + 4), radius=8, fill="#152232", outline="#314457"
        )
        write(
            left + 16,
            126,
            "Fly · XY (µm)" if group == "fly" else "Human atlas · XY (mm)",
            17,
            title,
            True,
        )
        bounds = sample.get("coordinate_bounds", {}).get(group, {})
        coords = [positions[node] for node in nodes]
        low = bounds.get("min") or [min(row[j] for row in coords) for j in (0, 1)]
        high = bounds.get("max") or [max(row[j] for row in coords) for j in (0, 1)]
        scale = min(
            (right - left - 40) / max(1, high[0] - low[0]),
            (bottom - top - 16) / max(1, high[1] - low[1]),
        )
        for node in nodes:
            x, y, _ = positions[node]
            points[node] = (
                (left + right) / 2 + (x - (low[0] + high[0]) / 2) * scale,
                (top + bottom) / 2 - (y - (low[1] + high[1]) / 2) * scale,
            )
    peak = max(abs(edge["current"]) for edge in positioned)
    # Draw strong events last. Coordinates determine endpoints; thickness encodes absolute current.
    for edge in sorted(positioned, key=lambda item: abs(item["current"])):
        x1, y1 = points[edge["source"]]
        x2, y2 = points[edge["target"]]
        color = positive if edge["current"] > 0 else negative
        stroke = 1 + round(3 * abs(edge["current"]) / peak)
        length = math.hypot(x2 - x1, y2 - y1)
        draw.line((x1, y1, x2, y2), fill=color, width=stroke)
        if length >= 4:
            ux, uy = (x2 - x1) / length, (y2 - y1) / length
            tip = min(length * 0.52, 6 + stroke)
            base_x, base_y = x2 - tip * ux, y2 - tip * uy
            draw.polygon(
                [
                    (x2, y2),
                    (base_x - tip * 0.47 * uy, base_y + tip * 0.47 * ux),
                    (base_x + tip * 0.47 * uy, base_y - tip * 0.47 * ux),
                ],
                fill=color,
            )
        draw.ellipse((x1 - 2, y1 - 2, x1 + 2, y1 + 2), fill=color)
    write(28, 432, "Positive current", 16, positive, True)
    write(180, 432, "Negative current", 16, negative, True)
    write(
        350, 432, "Arrow points to target   ·   Width scales with current magnitude", 16
    )
    note = (
        "Fly and atlas panels have independent coordinates and scales."
        if len(groups) == 2
        else "Endpoints use native node coordinates. Color indicates simulated current sign."
    )
    write(28, 467, note, 16)
    return _png(frame)


def _percent(value):
    percent = value * 100
    if percent == 0:
        return "0%"
    return f"{percent:.3g}%"


def _wrap_label(draw, text, width, font):
    lines = []
    for word in str(text).replace("_", " ").split():
        if lines and draw.textlength(lines[-1] + " " + word, font=font) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    if any(draw.textlength(line, font=font) > width for line in lines):
        # Atlas codes can contain long uninterrupted identifiers.
        split = []
        for line in lines:
            part = ""
            for char in line:
                if part and draw.textlength(part + char, font=font) > width:
                    split.append(part)
                    part = ""
                part += char
            if part:
                split.append(part)
        return split
    return lines


@lru_cache(maxsize=1)
def _reply_geometry():
    path = Path(__file__).with_name("cardinal_reply_anatomy.json")
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["groups"] if data.get("version") == 1 else {}


_HOT = ((255, 186, 108), (94, 221, 224), (194, 165, 255))
_SPACE = "#09131d"


def _view_axes(key, point):
    x, y, z = point[:3]
    if key == "human":
        # Right-anterior-superior atlas, viewed obliquely from the side.
        radial = 0.9135 * x + 0.4067 * y
        return (
            0.4067 * x - 0.9135 * y,
            -0.9703 * z + 0.2419 * radial,
            0.9703 * radial + 0.2419 * z,
        )
    # Fly and H01 have depth along native Z. Preserve the shape of the thin H01 section.
    yaw, pitch = (0.19, 0.38) if key == "fly" else (-0.30, 0.61)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    radial = -sy * x + cy * z
    return cy * x + sy * z, cp * y - sp * radial, sp * y + cp * radial


@lru_cache(maxsize=6)
def _scene(key, width, height):
    group = _reply_geometry().get(key, {})
    points = group.get("points")
    if not points:
        return None
    images, draws, _ = _drawing_tools()
    xyz = [_view_axes(key, row) for row in points]
    bounds = [(min(axis), max(axis)) for axis in zip(*xyz)]
    (lo_x, hi_x), (lo_y, hi_y), (lo_z, hi_z) = bounds
    scale = min(
        (width - 32) / max(1e-6, hi_x - lo_x), (height - 52) / max(1e-6, hi_y - lo_y)
    )
    offset = (
        (width - scale * (lo_x + hi_x)) * 0.5,
        (height - 14 - scale * (lo_y + hi_y)) * 0.5,
    )
    screen = [
        (
            scale * x + offset[0],
            scale * y + offset[1],
            (z - lo_z) / max(1e-6, hi_z - lo_z),
        )
        for x, y, z in xyz
    ]
    frame = images.new("RGB", (width, height), _SPACE)
    draw = draws.Draw(frame)
    by_region = {}
    order = sorted(range(len(points)), key=lambda i: screen[i][2])
    for i in order:
        x, y, d = screen[i]
        radius = 0.63 + d * 0.91
        color = (int(21 + 52 * d), int(39 + 62 * d), int(53 + 68 * d))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        by_region.setdefault(points[i][3], []).append(i)
    triangles = group.get("triangles", [])
    faces = []
    # Blend incident-facet light into the decimated surface normals to retain smooth anatomical contours.
    vertex_light = [0.0] * len(points)
    vertex_count = [0] * len(points)
    for i, j, k in triangles:
        a, b, c = screen[i], screen[j], screen[k]
        # Use a fixed light in the viewing frame. Back-facing geometry remains visible in the silhouettes.
        ab = [xyz[j][n] - xyz[i][n] for n in range(3)]
        ac = [xyz[k][n] - xyz[i][n] for n in range(3)]
        nx, ny, nz = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        facing = 1 if nz >= 0 else -1
        light = (
            max(0.0, (-0.48 * nx - 0.66 * ny + 0.58 * nz) * facing / norm)
            if norm
            else 0.25
        )
        depth = (a[2] + b[2] + c[2]) / 3
        faces.append((depth, (i, j, k), light))
        for v in (i, j, k):
            vertex_light[v] += light
            vertex_count[v] += 1
    faces.sort(key=lambda item: item[0])
    region_faces = {}
    for d, triangle, light in faces:
        polygon = tuple(screen[i][:2] for i in triangle)
        idx = points[triangle[0]][3]
        light = (
            0.28 * light
            + 0.72 * sum(vertex_light[i] / vertex_count[i] for i in triangle) / 3
        )
        strength = 0.17 + 0.54 * light + 0.29 * d
        draw.polygon(polygon, fill=tuple(int(v * strength) for v in (106, 140, 157)))
        region_faces.setdefault(idx, []).append((polygon, light, d))
    return frame, group, screen, by_region, region_faces, scale, offset


def _activity_volume(key, rows, sample, width, height):
    images, draws, _ = _drawing_tools()
    scene = _scene(key, width, height)
    if scene is None:
        image = images.new("RGB", (width, height), _SPACE)
        draws.Draw(image).text(
            (width / 2, height / 2),
            "3D coordinates unavailable",
            font=_font(16),
            fill="#a3b7c7",
            anchor="mm",
        )
        return image
    base, group, screen, by_region, region_faces, scale, offset = scene
    image = base.copy()
    draw = draws.Draw(image)
    centers = []
    for rank, row in enumerate(rows):
        try:
            idx = group["names"].index(row["name"])
        except ValueError:
            continue
        ids = by_region.get(idx, [])
        if not ids:
            continue
        color = _HOT[rank]
        # Draw highlights over the context to expose even deep structures from this viewpoint.
        for poly, light, d in region_faces.get(idx, []):
            draw.polygon(
                poly,
                fill=tuple(int(v * (0.38 + 0.44 * light + 0.18 * d)) for v in color),
            )
        for i in () if idx in region_faces else ids:
            x, y, d = screen[i]
            radius = 1.15 + 0.96 * d if len(ids) > 1 else 3.3
            tone = 0.46 + 0.49 * d
            if len(ids) == 1:
                draw.ellipse(
                    (x - 6.5, y - 6.5, x + 6.5, y + 6.5), outline=color, width=1
                )
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=tuple(int(v * tone) for v in color),
            )
        # A label leader ends on an actual point near the region's projected center.
        cx = sum(screen[i][0] for i in ids) / len(ids)
        cy = sum(screen[i][1] for i in ids) / len(ids)
        closest = min(
            ids, key=lambda i: (screen[i][0] - cx) ** 2 + (screen[i][1] - cy) ** 2
        )
        centers.append((rank, screen[closest][:2]))
    if key != "h01" and sample.get("fly_nodes"):

        def endpoint(edge, end):
            if (edge[end] < sample["fly_nodes"]) != (key == "fly"):
                return None
            if end + "_xyz" not in edge:
                return None
            x, y, _ = _view_axes(key, edge[end + "_xyz"])
            return offset[0] + scale * x, offset[1] + scale * y

        for edge in sample["edges"]:
            a, b = endpoint(edge, "source"), endpoint(edge, "target")
            color = "#83b9a7" if edge["current"] > 0 else "#ca9273"
            if a and b:
                draw.line((a, b), fill=color)
            for pt in (a, b):
                if pt:
                    x, y = pt
                    draw.ellipse((x - 1.6, y - 1.6, x + 1.6, y + 1.6), fill=color)
    labels = []
    for rank, (x, y) in centers:

        def candidate(angle):
            return (
                min(width - 11, max(11, x + 29 * math.cos(angle))),
                min(height - 32, max(12, y + 26 * math.sin(angle))),
            )

        candidates = [candidate(-1.55 + rank * 2.0 + i * 0.75) for i in range(8)]
        cx, cy = next(
            (
                c
                for c in candidates
                if all(math.dist(c, other) > 23 for other in labels)
            ),
            candidates[0],
        )
        labels.append((cx, cy))
        draw.line(((x, y), (cx, cy)), fill=_HOT[rank], width=1)
        draw.ellipse(
            (cx - 8, cy - 8, cx + 8, cy + 8), fill=_SPACE, outline=_HOT[rank], width=1
        )
        draw.text(
            (cx, cy - 0.5),
            str(rank + 1),
            font=_font(11, True),
            fill=_HOT[rank],
            anchor="mm",
        )
    # Physical scale bars use native specimen units and the same isotropic projection as the anatomy.
    unit = group["unit"]
    length = 10 ** math.floor(math.log10(65 / scale))
    for factor in (5, 2):
        if length * factor * scale <= 72:
            length *= factor
            break
    right, y = width - 9, height - 17
    left = right - scale * length
    draw.line((left, y, right, y), fill="#9fb5c4")
    for x in (left, right):
        draw.line((x, y - 3, x, y + 2), fill="#9fb5c4")
    draw.text(
        (left - 5, y), f"{length:g} {unit}", font=_font(12), fill="#a3b7c7", anchor="rm"
    )
    view = {
        "fly": "Oblique frontal",
        "human": "Oblique lateral",
        "h01": "Oblique section",
    }[key]
    draw.text((10, y), view, font=_font(12), fill="#a3b7c7", anchor="lm")
    return image


def _movement_panel(frame, top, motor, measured):
    from cardinal_motor_output import AXES, direction

    _, draws, _ = _drawing_tools()
    draw = draws.Draw(frame)
    ox, oy = 135, top + 100
    bases = ((82, 32), (0, -66), (-70, 39))
    colors = ("#ffab91", "#8bdeb6", "#95c4fc")
    for name, (dx, dy), color in zip(AXES, bases, colors):
        draw.line((ox - dx, oy - dy, ox, oy), fill="#40505d", width=2)
        draw.line((ox, oy, ox + dx, oy + dy), fill=color, width=2)
        draw.text(
            (ox + 1.18 * dx, oy + 1.18 * dy),
            name.upper(),
            font=_font(16, True),
            fill=color,
            anchor="mm",
        )
    values = [motor[axis] for axis in AXES]
    tip_x = ox + sum(v * d[0] for v, d in zip(values, bases))
    tip_y = oy + sum(v * d[1] for v, d in zip(values, bases))
    draw.line((ox, oy, tip_x, tip_y), fill="#ffffff", width=4)
    draw.ellipse(
        (tip_x - 4, tip_y - 4, tip_x + 4, tip_y + 4), fill="#ffffff", outline="#152330"
    )
    draw.text((270, top + 21), "Movement intent", font=_font(27, True), fill="#ecf5f7")
    draw.text(
        (270, top + 59),
        "Body-relative drive   ·   " + direction(motor).capitalize(),
        font=_font(18),
        fill="#a7bdc9",
    )
    for i, (axis, label, color) in enumerate(
        zip(AXES, ("right", "up", "forward"), colors)
    ):
        x = 270 + 229 * i
        draw.text(
            (x, top + 95), axis.upper() + "   +" + label, font=_font(17), fill=color
        )
        draw.text(
            (x, top + 118), f"{motor[axis]:+.3f}", font=_font(23, True), fill="#ecf5f7"
        )
    note = "Minecraft velocity unavailable for this sample"
    if measured:
        note = "Minecraft world velocity (blocks/tick)   " + "    ".join(
            f"{k.upper()} {measured[k]:+.3f}" for k in AXES
        )
    draw.text((270, top + 158), note, font=_font(16), fill="#a7bdc9")


def render_reply_activity(trace):
    """Render observations captured with one message. Older receipts retain their synapse image."""
    from cardinal_discord_model import _motion, clean_fired_synapses
    from cardinal_motor_output import checked_output

    trace = trace or {}
    step = trace.get("neuro_step")
    sample = clean_fired_synapses(trace.get("fired_synapses"), expected_step=step)
    regions = trace.get("region_activity") or {}
    if regions.get("step") != step:
        regions = {}
    face = trace.get("face_state") or {}
    if face.get("step") != step:
        face = {}
    effect = trace.get("reply_effect") or {}
    motor = checked_output(trace.get("motor_output"), step)
    measured = (
        _motion(trace.get("motor")).get("movement")
        if trace.get("body_connected") is True
        else None
    )
    if not any((regions, face, effect, motor)):
        return render_synapses(sample)
    images, draws, _ = _drawing_tools()
    width = 1040
    panel_bg, ink, muted = "#0d1822", "#ecf5f7", "#a7bdc9"
    columns = [
        ("fly", "Fly neuropils", "Registered boundaries"),
        ("human", "Human atlas", "Parcel centers"),
        ("h01", "H01 cortex", "Sampled cell positions"),
    ]
    pad, gap = 32, 22
    col_width = (width - 2 * pad - 2 * gap) // 3
    # Each name keys the same color and numeral on the specimen projection.
    measure = draws.Draw(images.new("RGB", (1, 1)))
    font = _font(17)
    entries = {}
    for key, _, _ in columns:
        rows = regions.get(key, {}).get("regions", [])[:3]
        entries[key] = [
            (_wrap_label(measure, row["name"], col_width - 76, font), row["mean_rate"])
            for row in rows
        ]
    heights = [
        max([len(rows[i][0]) for rows in entries.values() if i < len(rows)] or [1]) * 24
        + 8
        for i in range(max([len(rows) for rows in entries.values()] or [0]))
    ]
    volume_y, volume_h = 331, 239
    footer = volume_y + volume_h + 39 + sum(heights)
    frame = images.new("RGB", (width, footer + 77 + (190 if motor else 0)), panel_bg)
    draw = draws.Draw(frame)

    def text(x, y, word, size, fill=ink, bold=False, anchor="lm"):
        draw.text((x, y), word, font=_font(size, bold), fill=fill, anchor=anchor)

    draw.rectangle((0, 0, width, 171), fill="#101f2c")
    if face and face.get("emotions"):
        frame.paste(
            _portrait(face).resize((165, 164), images.Resampling.LANCZOS), (8, 4)
        )
    else:
        text(89, 90, "Face unavailable", 16, muted, anchor="mm")
    text(188, 47, "Cardinal’s reply", 36, bold=True)
    text(
        190,
        92,
        f"Brain step {step:,}" if isinstance(step, int) else "Brain step unavailable",
        19,
        muted,
    )
    if face.get("emotions"):
        top = sorted(face["emotions"].items(), key=lambda r: -r[1])[:2]
        text(
            190,
            125,
            "   ·   ".join(f"{k.capitalize()} {v:.2f}" for k, v in top),
            18,
            "#82d6df",
        )
    text(530, 38, "Next-token probability shift", 26, bold=True)
    if effect.get("method") == "readout_ablation_tv_v1" and effect.get("positions"):
        for i, (key, label, color) in enumerate(
            (
                ("without_fly", "Fly readout muted", "#71d9c4"),
                ("without_human", "Human readout muted", "#f4b28b"),
            )
        ):
            x = 530 + i * 245
            text(x, 80, label, 18, muted)
            text(x, 110, _percent(effect[key]), 26, color, True)
        sampled = ", ".join(map(str, effect["positions"]))
        text(530, 149, "Mean mass moved at token positions " + sampled, 16, muted)
    else:
        text(530, 93, "No decoder comparison recorded.", 20, muted)
    text(pad, 208, "Regional activity in 3D", 30, bold=True)
    window = regions.get("window_ms")
    scale = f"{window:g} ms window   ·   " if isinstance(window, (int, float)) else ""
    text(pad, 242, scale + "Top regions by mean activation (0–1)", 20, muted)
    for j, (key, label, description) in enumerate(columns):
        left = pad + j * (col_width + gap)
        text(left, 282, label, 25, ink, True)
        text(left, 309, description, 18, muted)
        side = regions.get(key)
        rows = side.get("regions", [])[:3] if side else []
        frame.paste(
            _activity_volume(key, rows, sample, col_width, volume_h), (left, volume_y)
        )
        count = (
            f"{side['firing']:,} / {side['units']:,} fired"
            if side
            else "No same-step measurements"
        )
        text(left, volume_y + volume_h + 16, count, 16, muted)
        y = volume_y + volume_h + 42
        for rank, (height, (lines, rate)) in enumerate(zip(heights, entries[key])):
            color = _HOT[rank]
            draw.ellipse((left, y - 8, left + 16, y + 8), outline=color, width=1)
            text(left + 8, y - 0.5, str(rank + 1), 11, color, True, "mm")
            for k, line in enumerate(lines):
                text(left + 23, y + k * 24, line, 17)
            text(left + col_width, y, format(rate, ".3f"), 16, color, anchor="rm")
            y += height
    draw.line((pad, footer + 8, width - pad, footer + 8), fill="#2b414e")
    if sample.get("edges"):
        text(
            pad,
            footer + 33,
            f"{len(sample['edges'])} transmitting connections sampled",
            18,
            ink,
            True,
        )
        text(
            width - pad,
            footer + 33,
            "Green  + current     Amber  − current",
            17,
            muted,
            anchor="rm",
        )
    else:
        text(pad, footer + 33, "No transmitting connections sampled.", 17, muted)
    text(
        pad,
        footer + 58,
        "Independent specimen coordinates and scales. Open Brain in Cardinal Manager to rotate each view.",
        16,
        muted,
    )
    if motor:
        draw.line((pad, footer + 78, width - pad, footer + 78), fill="#2b414e")
        _movement_panel(frame, footer + 78, motor, measured)
    return _png(frame)


def render_synapses(fired_synapses):
    """Return a PNG of recorded presynaptic transmissions, or None without a fresh sample."""
    from cardinal_discord_model import clean_fired_synapses

    sample = clean_fired_synapses(fired_synapses)
    if (
        not sample
        or not sample.get("available")
        or sample.get("stale")
        or not sample.get("edges")
    ):
        return None
    rows = sorted(sample["edges"], key=lambda row: abs(row["current"]), reverse=True)
    positioned = [row for row in rows if "source_xyz" in row and "target_xyz" in row]
    if positioned:
        return _anatomical(sample, positioned)
    image_lib, draw_lib, _ = _drawing_tools()
    background, line = "#101925", "#344555"
    title_color, body_color, quiet = "#f0f4f7", "#cbd6e0", "#9aaec0"
    positive, negative = "#70d6b6", "#f2aa78"
    width, spacing, first_y = 930, 27, 150
    frame = image_lib.new(
        "RGB", (width, first_y + len(rows) * spacing + 62), background
    )
    draw = draw_lib.Draw(frame)

    def write(x, y, text, size, color=body_color, bold=False, anchor="lm"):
        draw.text((x, y), text, font=_font(size, bold), fill=color, anchor=anchor)

    write(30, 35, "Active synaptic projections", 29, title_color, True)
    duration = f"{sample['window_ms']:g} ms window"
    write(
        30,
        76,
        f"Step {sample['step']:,}   ·   {duration}   ·   {len(rows)} recorded edges",
        18,
    )
    write(30, 115, "Presynaptic → postsynaptic node", 16, quiet)
    write(380, 115, "Spikes", 16, quiet, anchor="mm")
    write(584, 115, "Signed current", 16, quiet, anchor="mm")
    write(894, 115, "Current", 16, quiet, anchor="rm")
    draw.line((30, 133, 898, 133), fill=line)
    zero, span = 584, 148
    draw.line((zero, 139, zero, first_y + (len(rows) - 1) * spacing + 12), fill=line)
    peak = max(abs(row["current"]) for row in rows)

    def node(n):
        return ("F" if n < sample["fly_nodes"] else "H") + str(n)

    for index, row in enumerate(rows):
        y = first_y + index * spacing
        current = row["current"]
        color = positive if current > 0 else negative
        end = zero + (1 if current > 0 else -1) * max(
            1, round(span * abs(current) / peak)
        )
        draw.line((zero, y, end, y), fill=color, width=5)
        draw.ellipse((end - 3, y - 3, end + 3, y + 3), fill=color)
        write(30, y, f"{node(row['source'])}  →  {node(row['target'])}", 16)
        write(380, y, str(row["source_spikes"]), 15, anchor="mm")
        write(894, y, f"{current:+.4g}", 16, color, anchor="rm")
    foot = first_y + len(rows) * spacing + 8
    draw.line((30, foot - 10, 898, foot - 10), fill=line)
    write(
        30,
        foot + 12,
        "F = fly cell   ·   H = human parcel   ·   Spikes counted at the source",
        16,
        quiet,
    )
    return _png(frame)
