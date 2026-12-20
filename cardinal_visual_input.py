"""Asynchronous external stimulus production, followed by measured sensory acquisition."""

import hashlib
import io
import threading
import time
from collections import deque
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from cardinal_retinocortical import RetinocorticalPath, decode
from cardinal_visual_circuit import png_bytes


# These describe visible interactions. Feelings about a particular partner are
# measured independently by the affect circuit.
SOCIAL_SCENES = (
    "two adults holding hands",
    "two adults kissing",
    "two adults embracing",
    "two people sitting close together",
    "two people talking across a table",
    "two people standing far apart",
    "a person alone",
    "a group of friends",
)


class PictureUnderstanding:
    """Frozen independent observer. Its only scene input is the recovered optical field."""

    def __init__(self, folder):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.vision = ort.InferenceSession(
            str(folder / "vision_model_quantized.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.text = ort.InferenceSession(
            str(folder / "text_model_quantized.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=77)
        self.tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
        self.features = {}

    def scores(self, rgb, names, *, fixation=False):
        unseen = [n for n in names if n not in self.features]
        for start in range(0, len(unseen), 16):
            batch = unseen[start : start + 16]
            enc = self.tokenizer.encode_batch(["a picture of " + n for n in batch])
            arrays = {
                "input_ids": np.asarray([v.ids for v in enc], np.int64),
                "attention_mask": np.asarray([v.attention_mask for v in enc], np.int64),
            }
            vectors = self.text.run(
                ["text_embeds"],
                {v.name: arrays[v.name] for v in self.text.get_inputs()},
            )[0]
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-8)
            self.features.update(zip(batch, vectors))
        # Read an undistorted whole scene. A second native crop resolves what the
        # resident is looking straight at, without changing the pixels on the desktop.
        view = Image.fromarray(rgb)
        views = [view]
        if fixation:
            side = min(448, view.width, view.height)
            left, top = (view.width - side) // 2, (view.height - side) // 2
            views.append(view.crop((left, top, left + side, top + side)))
        fields = []
        for view in views:
            view.thumbnail((224, 224), Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (224, 224), (123, 117, 104))
            canvas.paste(view, ((224 - view.width) // 2, (224 - view.height) // 2))
            fields.append(np.asarray(canvas, dtype=np.float32))
        field = np.stack(fields) / 255
        field = (
            field - np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
        ) / np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
        vectors = self.vision.run(
            ["image_embeds"], {"pixel_values": field.transpose(0, 3, 1, 2)}
        )[0]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-8)
        scores = torch.from_numpy(
            vectors @ np.stack([self.features[n] for n in names]).T
        )
        return scores if fixation else scores[0]


@lru_cache(maxsize=1)
def semantic_observer():
    from minecraft.fetch_visual_observer import FOLDER

    if (
        (FOLDER / "vision_model_quantized.onnx").is_file()
        and (FOLDER / "text_model_quantized.onnx").is_file()
        and (FOLDER / "tokenizer.json").is_file()
    ):
        return PictureUnderstanding(FOLDER)
    return None


def interpret(rgb, small_observer, *, eyesight=False):
    from cardinal_optic_recognition import describe

    small = (
        np.asarray(
            Image.fromarray(rgb).resize((32, 32), Image.Resampling.BOX),
            dtype=np.float32,
        )
        / 255
    )
    model = semantic_observer()
    if model is None:
        info = describe(small, small_observer, include_distribution=True)
        info["observer"] = "32-pixel optic classifier"
        return (
            info,
            info.pop("distribution", None),
            small_observer[1] if small_observer else (),
        )
    info = describe(small, None)
    objects = (
        "a furnished room",
        "a stone hallway",
        "a wooden staircase",
        "a lantern",
        "a window",
        "a table",
        "a cake",
        "a bedroom",
        "a kitchen",
        "a library",
        "a bookshelf",
        "a snowy hillside",
        "a stone wall",
        "a wooden floor",
        "a doorway",
        "a garden",
        "a river",
        "a paper boat",
        "a sailboat",
        "a bridge",
        "a player character",
        "a villager",
        "a bed",
        "an empty sky",
        "a courtyard",
        "a chest",
        "a fireplace",
    )
    labels = tuple(
        dict.fromkeys(
            (*(small_observer[1] if small_observer else ()), *objects, *SOCIAL_SCENES)
        )
    )
    if eyesight and min(rgb.shape[:2]) >= 448:
        values, central = model.scores(rgb, labels, fixation=True)
        center = (central * 60).softmax(0)
        score, index = center.max(0)
        info["fixation"] = dict(
            subject=labels[int(index)], score=round(float(score), 4), source_size=448
        )
    else:
        values = model.scores(rgb, labels)
    posterior = (values * 60).softmax(0)
    scores, idx = posterior.topk(3)
    info["observer"] = "CLIP ViT-B/32 on neural reconstruction"
    info["nearest"] = [
        dict(subject=labels[int(i)], score=round(float(s), 4))
        for i, s in zip(idx, scores)
    ]
    info["description"] += (
        " The closest visual matches are "
        + ", ".join(labels[int(i)] for i in idx[:2])
        + "."
    )
    if (
        (focus := info.get("fixation"))
        and focus["score"] >= 0.25
        and focus["subject"] != labels[int(idx[0])]
    ):
        info["description"] += (
            " The center of my view resembles " + focus["subject"] + "."
        )
    return info, posterior, labels


class VisualInput:
    # Keep a worker for back-to-back images, then return its CUDA allocations to speech.
    idle_worker_seconds = 1.5

    def __init__(self, graph, excluded, worker_factory=None, awaiting_speech=None):
        from cardinal_visual_worker import VisualWorker

        self.path = RetinocorticalPath(graph, excluded)
        self.condition = threading.Condition()
        self.factory = worker_factory or VisualWorker
        self.awaiting_speech = awaiting_speech
        self.worker = None
        self.closed = False
        self.job = self.pending = self.stimulus = None
        self.error = None
        self.retry_at = 0.0
        self.failures = 0
        self.outputs = {}
        self.recent_eyes = deque(maxlen=4)
        self.eye_frame = None
        self.thread = threading.Thread(
            target=self.generate, name="Cardinal visual stimulus", daemon=True
        )
        self.thread.start()

    def reset(self):
        with self.condition:
            self.job = self.pending = self.stimulus = self.error = None
            self.outputs.pop("imagination", None)
            self.condition.notify_all()

    def request(self, episode, thought, seed):
        with self.condition:
            self.job = episode
            self.pending = (episode, thought, seed)
            self.error = None
            self.failures = 0
            self.retry_at = 0.0
            self.condition.notify()

    def clear_eye(self):
        self.outputs.pop("eye", None)
        self.recent_eyes.clear()
        self.eye_frame = None

    def recording(self, kind, stamp=None):
        latest = self.outputs.get(kind)
        if stamp is None or (latest and str(latest[0]) == stamp):
            return latest
        if kind == "eye":
            return next(
                (row for row in reversed(self.recent_eyes) if str(row[0]) == stamp),
                None,
            )

    def generate(self):
        while True:
            retired = None
            with self.condition:
                self.condition.wait_for(
                    lambda: self.closed or self.pending,
                    timeout=self.idle_worker_seconds
                    if self.worker is not None
                    else None,
                )
                if self.closed:
                    return
                if self.pending is None:
                    retired, self.worker = self.worker, None
                else:
                    delay = self.retry_at - time.monotonic()
                    if delay > 0:
                        self.condition.wait(delay)
                        continue
                    job, text, seed = self.pending
                    self.pending = None
            if retired is not None:
                retired.close()
                continue
            try:
                # Give a newly addressed resident a chance to finish language prefill
                # before launching a second GPU workload. A busy chat cannot starve vision.
                deadline = time.monotonic() + 12.0
                while (
                    self.awaiting_speech
                    and time.monotonic() < deadline
                    and self.awaiting_speech()
                ):
                    with self.condition:
                        if self.closed or self.job != job:
                            break
                        self.condition.wait(0.18)
                with self.condition:
                    if self.closed:
                        return
                    if self.job != job:
                        continue
                    if self.worker is None:
                        self.worker = self.factory()
                    worker = self.worker
                source = worker.generate_input(text, seed)
                with Image.open(io.BytesIO(source)) as im:
                    rgb = np.array(im.convert("RGB"))
                with self.condition:
                    if self.job == job and not self.closed:
                        self.error = None
                        self.stimulus = (job, rgb)
                        self.condition.notify_all()
            except Exception as exc:
                with self.condition:
                    failed, self.worker = self.worker, None
                    if self.job == job and not self.closed:
                        self.error = str(exc)[:240]
                        self.failures += 1
                        self.retry_at = time.monotonic() + min(
                            90, 4 * 2 ** min(self.failures - 1, 5)
                        )
                        self.pending = (job, text, seed)
                if failed is not None:
                    failed.close()

    def close(self):
        with self.condition:
            self.closed = True
            worker, self.worker = self.worker, None
            self.condition.notify_all()
        if worker is not None:
            worker.close()

    def expose(self, kind, stamp, rgb, rates, provenance):
        start = time.perf_counter()
        signal = self.path.expose(rgb, rates)
        recovered = decode(signal)
        differing = np.count_nonzero(recovered != rgb)
        input_digest = hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()
        if differing:
            error = recovered.astype(np.float32) - rgb.astype(np.float32)
            mse = float(np.square(error).mean())
            max_error = int(np.abs(error).max())
            decoded_digest = hashlib.sha256(np.ascontiguousarray(recovered)).hexdigest()
        else:
            mse = max_error = 0
            decoded_digest = input_digest
        detail = dict(
            kind=kind,
            stamp=stamp,
            width=rgb.shape[1],
            height=rgb.shape[0],
            source=provenance,
            measured_cells=len(signal["optic_nodes"]),
            sample_count=signal["firing"].shape[0],
            retinal_cells=len(signal["retina_nodes"]),
            visual_parcels=len(signal["visual_nodes"]),
            frontal_parcels=len(signal["frontal_nodes"]),
            native_contacts=len(signal["weight"]),
            input_pixel_sha256=input_digest,
            decoded_pixel_sha256=decoded_digest,
            psnr_db=round(10 * np.log10(255**2 / mse), 2) if mse else None,
            max_channel_error=max_error,
            matching_fraction=round(float((rgb.size - differing) / rgb.size), 6),
            visual_change=round(
                float(np.max(np.abs(signal["visual_after"] - signal["visual_before"]))),
                7,
            ),
            frontal_change=round(
                float(
                    np.max(np.abs(signal["frontal_after"] - signal["frontal_before"]))
                ),
                7,
            ),
            acquisition_ms=round(1000 * (time.perf_counter() - start), 1),
        )
        if kind == "eye" and kind in self.outputs:
            self.recent_eyes.append(self.outputs[kind])
        self.outputs[kind] = (
            stamp,
            signal,
            png_bytes(recovered, compression=1),
            detail,
        )
        return recovered, detail
