"""A resident's durable self-reference and its tonic input to the recurrent circuit."""

import base64
from contextlib import closing
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import sqlite3
import threading

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torch.nn import functional as F


MAX_BIO = 3000
MAX_UPLOAD = 6 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
MAX_BODY = 4 * ((MAX_UPLOAD + 2) // 3) + 64 * 1024


class RevisionConflict(ValueError):
    pass


def default_bio(name):
    if name.casefold() == "cardinal":
        return (
            "I’m Cardinal. I live in Builtmore Mansion. I like hearing what people notice, "
            "and I keep thinking about our conversations after we part. Sometimes an idea "
            "stays with me and becomes a picture."
        )
    return f"My name is {name}. My experiences and the people I meet become part of my story."


@dataclass(frozen=True)
class Portrait:
    png: bytes
    width: int
    height: int
    sha256: str
    frequency: torch.Tensor

    def metadata(self):
        return dict(width=self.width, height=self.height, sha256=self.sha256)


def read_portrait(raw):
    from cardinal_retinocortical import frequency_field

    if not 0 < len(raw) <= MAX_UPLOAD:
        raise ValueError("Choose a PNG or JPEG up to 6 MiB.")
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as source:
            if (
                source.width * source.height > MAX_PIXELS
                or getattr(source, "n_frames", 1) != 1
            ):
                raise ValueError("Choose a single image of at most 16 megapixels.")
            # Validate the complete file before decompressing and discarding its metadata.
            source.verify()
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as source:
            image = ImageOps.exif_transpose(source).convert("RGBA")
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            rgb = Image.new("RGB", image.size, color=(127, 127, 127))
            rgb.paste(image, mask=image.getchannel("A"))
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
    ) as exc:
        raise ValueError("The file could not be decoded as a PNG or JPEG.") from exc
    encoded = io.BytesIO()
    rgb.save(encoded, format="PNG")
    png = encoded.getvalue()
    spatial = np.asarray(rgb.resize((8, 8), Image.Resampling.BOX))
    return Portrait(
        png, *rgb.size, hashlib.sha256(png).hexdigest(), frequency_field(spatial)
    )


def decode_upload(value):
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 4 * ((MAX_UPLOAD + 2) // 3):
        raise ValueError("Choose a PNG or JPEG up to 6 MiB.")
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise ValueError("The portrait upload was incomplete.") from exc
    return read_portrait(raw)


def bio_pattern(bio, width):
    """Use the same local semantic encoder and basis as the working-memory circuit."""
    from cardinal_felt_needs import working_basis
    from embodied_policy import encoder

    if not bio:
        return torch.zeros(width)
    tokenizer, net = encoder()
    # MiniLM truncates at 64 tokens. Include overflow windows so the end of a
    # long biography still contributes, including languages without word breaks.
    encoded = tokenizer.encode(bio)
    windows = [encoded, *encoded.overflowing]
    with torch.inference_mode():
        ids = torch.tensor([part.ids for part in windows])
        mask = torch.tensor([part.attention_mask for part in windows])
        weights = (mask.sum(1) - 2).clamp_min(1)
        embedding = F.normalize((net(ids, mask) * weights[:, None]).sum(0), dim=0)
        return (embedding @ working_basis(width) * 12).tanh()


class ResidentSelfModel:
    def __init__(self, state_path, name, circuit):
        self.path = Path(str(state_path) + ".self.sqlite3")
        self.lock = threading.RLock()
        self.writer = threading.Lock()
        self.applications = 0
        self.step = None
        self.last_bio = self.last_portrait = 0.0
        graph = circuit.graph
        # Reserve separate cells from the eye, denoiser and held-thought instruments.
        excluded = [graph.epg]
        if circuit.visual.population:
            excluded.append(circuit.visual.population.indices)
        optic = circuit.open_imagination
        if optic:
            excluded.extend((optic.ids, optic.cortex, optic.working_cells))
            if optic.sensory:
                path = optic.sensory.path
                excluded.extend((path.retina, path.optic, path.visual, path.frontal))
        reserved = set(torch.cat([v.flatten() for v in excluded]).tolist())

        def sample(cells, maximum):
            free = [int(i) for i in cells if int(i) not in reserved]
            if len(free) < 2:
                raise ValueError(
                    "The resident atlas is missing self-reference populations."
                )
            return torch.tensor(
                [
                    free[i]
                    for i in np.linspace(
                        0, len(free) - 1, min(len(free), maximum), dtype=int
                    )
                ]
            )

        def parcels(prefixes):
            return [
                graph.fly_count + i
                for i, (_, n) in enumerate(graph.labels)
                if n.startswith(prefixes)
            ]

        self.bio_cells = sample(parcels(("S1000 Default_", "S1000 Cont_")), 128)
        self.visual_cells = sample(
            parcels(
                (
                    "S1000 Vis_",
                    "HCP V1",
                    "HCP V2",
                    "HCP V3",
                    "HCP V4",
                    "HCP V6",
                    "HCP V7",
                    "HCP V8",
                    "HCP FFC",
                    "HCP LO1",
                    "HCP LO2",
                    "HCP PIT",
                    "fusiform",
                    "Occipital_Inf",
                )
            ),
            96,
        )
        self.fly_cells = sample(graph.inputs["vision"][0].tolist(), 384)
        self.image_cells = torch.cat((self.fly_cells, self.visual_cells))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS resident_self "
                "(id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL, "
                "bio TEXT NOT NULL, portrait BLOB)"
            )
            db.execute(
                "INSERT OR IGNORE INTO resident_self VALUES (1, 0, ?, NULL)",
                (default_bio(name),),
            )
            row = db.execute(
                "SELECT revision,bio,portrait FROM resident_self WHERE id=1"
            ).fetchone()
        self._load_row(row)

    def _load_row(self, row):
        revision, bio, raw = row
        portrait = read_portrait(raw) if raw else None
        self._activate(revision, bio, portrait, *self._prepare(bio, portrait))

    def _prepare(self, bio, portrait):
        bio_drive = torch.zeros(len(self.bio_cells))
        if bio:
            bio_drive = (0.5 + 0.5 * bio_pattern(bio, len(self.bio_cells))) * 0.033
        image_drive = torch.zeros(len(self.image_cells))
        if portrait:
            # Separate positive and negative spatial-frequency channels preserve
            # the polarity of luminance and opponent colours at both projections.
            bands = portrait.frequency
            polarities = torch.stack(
                (bands.clamp_min(0), (-bands).clamp_min(0)), dim=1
            ).flatten()
            pooled = [
                F.adaptive_avg_pool1d(polarities[None, None], len(cells)).flatten()
                for cells in (self.fly_cells, self.visual_cells)
            ]
            image_drive = 0.003 + 0.034 * torch.cat(pooled).clamp(max=1)
        return bio_drive, image_drive

    def _activate(self, revision, bio, portrait, bio_drive, image_drive):
        with self.lock:
            self.revision, self.bio, self.portrait = revision, bio, portrait
            self.bio_drive, self.image_drive = bio_drive, image_drive
            self.applications = 0
            self.step = None
            self.last_bio = self.last_portrait = 0.0
            self.impression = ""

    def update(self, request):
        if type(request.get("revision")) is not int or request["revision"] < 0:
            raise ValueError("Supply the displayed identity revision.")
        bio = request.get("bio")
        if not isinstance(bio, str) or len(bio) > MAX_BIO:
            raise ValueError("The biography must contain at most 3000 characters.")
        if any(ord(char) < 32 and char not in "\n\r\t" for char in bio):
            raise ValueError("The biography contains an invalid control character.")
        bio = bio.strip()
        bio.encode("utf-8")
        with self.writer:
            if request["revision"] != self.revision:
                raise RevisionConflict(
                    "The identity changed. Reload before applying edits."
                )
            portrait = (
                decode_upload(request["portrait"])
                if "portrait" in request
                else self.portrait
            )
            drives = self._prepare(bio, portrait)
            revision = self.revision + 1
            with closing(sqlite3.connect(self.path)) as db, db:
                updated = db.execute(
                    "UPDATE resident_self SET revision=?,bio=?,portrait=? WHERE id=1 AND revision=?",
                    (revision, bio, portrait.png if portrait else None, self.revision),
                )
                if updated.rowcount != 1:
                    self._load_row(
                        db.execute(
                            "SELECT revision,bio,portrait FROM resident_self WHERE id=1"
                        ).fetchone()
                    )
                    raise RevisionConflict(
                        "The identity changed. Reload before applying edits."
                    )
            self._activate(revision, bio, portrait, *drives)
            return self.snapshot()

    def inject(self, afferents, step):
        """Apply the same small continuous afferent drive at each tissue tick."""
        with self.lock:
            if not self.bio and self.portrait is None:
                return
            if self.bio:
                if not self.applications:
                    prior = afferents[self.bio_cells]
                afferents.index_add_(0, self.bio_cells, self.bio_drive)
                if not self.applications:
                    self.last_bio = float((afferents[self.bio_cells] - prior).mean())
            if self.portrait:
                if not self.applications:
                    prior = afferents[self.image_cells]
                afferents.index_add_(0, self.image_cells, self.image_drive)
                if not self.applications:
                    measured = afferents[self.image_cells] - prior
                    self.last_portrait = float(measured.mean())
                    self.impression = self._read_colours(
                        measured[: len(self.fly_cells)]
                    )
            self.applications += 1
            self.step = step

    @staticmethod
    def _read_colours(currents):
        from cardinal_optic_recognition import describe
        from cardinal_retinocortical import inverse_field

        # Decode the recorded afferent change. This measures the reference
        # input's coarse layout, not a new eye frame or a subjective self-image.
        poles = ((currents - 0.003) / 0.034).clamp(0, 1)
        if len(poles) != 384:
            poles = F.interpolate(
                poles[None, None], size=384, mode="linear", align_corners=False
            ).flatten()
        spatial = inverse_field(poles[::2] - poles[1::2], 8, 8)
        field = (
            np.asarray(Image.fromarray(spatial).resize((32, 32)), dtype=np.float32)
            / 255
        )
        return describe(field, None)["description"]

    def profile(self):
        with self.lock:
            return dict(
                revision=self.revision,
                bio=self.bio,
                has_portrait=self.portrait is not None,
                portrait_impression=self.impression,
                portrait_impression_source="measured visual afferents"
                if self.impression
                else "",
            )

    def snapshot(self):
        with self.lock:
            return dict(
                revision=self.revision,
                bio=self.bio,
                portrait=self.portrait.metadata() if self.portrait else None,
                portrait_impression=self.impression,
                activity=dict(
                    step=self.step,
                    applications=self.applications,
                    bio_input=round(self.last_bio, 6),
                    portrait_input=round(self.last_portrait, 6),
                ),
            )

    def reference(self, revision):
        with self.lock:
            if self.portrait and (revision is None or revision == self.revision):
                return self.portrait.png
            return None
