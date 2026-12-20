"""Private visual imagery driven and read out through the resident's recurrent visual circuit."""

import base64
import math
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

WEIGHTS = Path(
    os.environ.get(
        "CARDINAL_VISUAL_WEIGHTS",
        Path(__file__).resolve().parent
        / "artifacts/embodied-action-policy/visual-imagination.pt",
    )
)
DIM = 40
SIZE = 32


@lru_cache(maxsize=1)
def weights():
    return (
        torch.load(WEIGHTS, weights_only=True, map_location="cpu")
        if WEIGHTS.exists()
        else None
    )


@lru_cache(maxsize=1)
def optical_readout():
    path = WEIGHTS.with_name("visual-imagination-optics.pt")
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=True)["readout"]


class VisualPopulation:
    """Opponent ensembles drawn from mapped fly visual cells and human visual parcels."""

    def __init__(self, graph):
        fly = graph.inputs["vision"][0]
        human = torch.tensor(
            [
                graph.fly_count + i
                for i, (_, label) in enumerate(graph.labels)
                if label.startswith("S1000 Vis_")
            ]
        )
        rng = torch.Generator().manual_seed(783)

        def select(nodes, n):
            return nodes[
                torch.randperm(len(nodes), generator=rng)[: 2 * DIM * n]
            ].reshape(DIM, 2, n)

        self.fly = select(fly, 16)
        self.human = select(human, min(2, len(human) // (2 * DIM)))
        if not self.human.shape[-1]:
            raise ValueError("Visual calibration requires paired human visual parcels")
        self.indices = torch.cat((self.fly.flatten(), self.human.flatten()))
        self.current = None
        self.shadow_rates = None
        from cardinal_spiking import PopulationSpikes

        self.shadow = PopulationSpikes(self.indices.numel(), self.fly.numel())

    def drive(self, drive, code):
        # Top-down currents are bounded and opponent-balanced across the two ensembles.
        signals = torch.stack((1 + code, 1 - code), 1).unsqueeze(-1)
        drive[self.fly] += 0.17 * signals
        drive[self.human] += 0.14 * signals
        self.current = torch.cat(
            (
                (0.17 * signals).expand_as(self.fly).flatten(),
                (0.14 * signals).expand_as(self.human).flatten(),
            )
        )

    def start_reference(self, brain):
        if self.current is None:
            return
        ix = self.indices
        if self.shadow_rates is None:
            self.shadow_rates = brain.rates[ix].clone()
            self.shadow.membrane.copy_(brain.spiking.membrane[ix])
            self.shadow.trace.copy_(brain.spiking.trace[ix])

    def baseline_step(self, brain, target, seconds):
        """Match other incoming currents while withholding the local visual projection."""
        if self.current is None:
            return
        ix = self.indices
        self.shadow.advance(self.shadow_rates, seconds)
        predicted = target[ix] - self.current
        fly = self.fly.numel()
        predicted[fly:] *= brain.molecular_gain[ix[fly:] - brain.graph.fly_count]
        self.shadow_rates.lerp_(predicted.clamp(0, 1), -math.expm1(-seconds / 0.52))

    def measure(self, rates, spikes):
        def contrast(x, indices):
            activity = x[indices].mean(-1)
            return activity[:, 0] - activity[:, 1]

        return torch.cat(
            [
                contrast(x, idx)
                for x in (rates, spikes)
                for idx in (self.fly, self.human)
            ]
        )

    def response(self, rates, spikes):
        observed = self.measure(rates, spikes)
        if self.shadow_rates is None:
            return torch.zeros_like(observed)
        fly = self.fly.numel()
        controls = []
        for arr in (self.shadow_rates, self.shadow.trace):
            for part, shape in (
                (arr[:fly], self.fly.shape),
                (arr[fly:], self.human.shape),
            ):
                x = part.reshape(shape).mean(-1)
                controls.append(x[:, 0] - x[:, 1])
        return observed - torch.cat(controls)


def enlarge_image(image, size):
    batch = image.reshape(-1, SIZE, SIZE, 3).permute(0, 3, 1, 2)
    result = F.interpolate(
        batch, (size, size), mode="bilinear", align_corners=False
    ).permute(0, 2, 3, 1)
    return result.reshape(*image.shape[:-3], size, size, 3)


def neural_code(response, readout):
    centered = response - readout["input_mean"]
    return centered @ readout["from_activity"] + readout["code_mean"]


def paint_code(latent, readout, detail=False):
    pixels = (latent @ readout["paint"] + readout["canvas_mean"]).clamp(0, 1)
    image = pixels.reshape(SIZE, SIZE, 3)
    if detail and "detail_size" in readout:
        size = readout["detail_size"]
        residual = latent @ readout["detail_paint"] + readout["detail_bias"]
        image = (enlarge_image(image, size) + residual.reshape(size, size, 3)).clamp(
            0, 1
        )
    return image


def decode_activity(response, readout, *, detail=False):
    """Accept only measured neural differences. There is no label, text or artwork argument."""
    return paint_code(neural_code(response, readout), readout, detail)


@lru_cache(maxsize=192)
def concept(text):
    from embodied_policy import vector

    data = weights()
    if data is None or not text:
        return None
    clean = text.casefold().replace("_", " ").strip(" .,?!")
    exact = data["index"].get(clean)
    if exact is not None:
        return exact
    q = F.normalize(vector(clean), dim=0)
    scores = data["semantic"] @ q
    if "caption_vectors" in data:
        similarities = data["caption_vectors"] @ q
        scores.scatter_reduce_(0, data["caption_ids"], similarities, reduce="amax")
    best = int(scores.argmax())
    return best if scores[best] > 0.43 else None


@lru_cache(maxsize=160)
def picture_request_text(line):
    """Listen for a request for a private picture, independently from motor permission."""
    from embodied_policy import speech_features, DIRECTORY

    path = DIRECTORY / "visual-request.safetensors"
    if not path.is_file():
        return None
    head = visual_request_head(path)
    x = speech_features([line])[0]
    if float((head["weight"] @ x + head["bias"]).softmax(0)[1]) < 0.65:
        return None
    import re

    subject = re.sub(
        r"^.*?\b(?:imagine|picture|visuali[sz]e|image of|think of)\b\s*(?:yourself\s+)?",
        "",
        line,
        flags=re.I,
    )
    subject = re.sub(r"^(?:the|a|an)\s+", "", subject, flags=re.I).strip(" .,?!")
    return subject[:512] or None


@lru_cache(maxsize=160)
def requested_picture(line):
    subject = picture_request_text(line)
    return concept(subject) if subject else None


@lru_cache(maxsize=1)
def visual_request_head(path):
    from safetensors.torch import load_file

    return load_file(str(path))


@lru_cache(maxsize=256)
def asks_about_imagery(line):
    """Route introspection differently from questions about the visible room or another person."""
    from embodied_policy import vector

    questions = (
        "What are you picturing in your mind?",
        "Describe your daydream to me.",
        "What image are you imagining?",
        "What's on your mind right now?",
    )
    elsewhere = (
        "What do you see here?",
        "What am I wearing?",
        "I was imagining a kiss.",
        "What are you doing?",
        "What food would you like?",
        "How do you feel?",
        "I'm wearing a dress.",
        "What do you think of me?",
    )
    query = F.normalize(vector(line), dim=0)

    def similarity(lines):
        return max(float(query @ F.normalize(vector(x), dim=0)) for x in lines)

    thought = similarity(questions)
    return thought > 0.48 and thought > similarity(elsewhere) + 0.06


def describes_picture(words, picture):
    from embodied_policy import vector

    if not words.strip():
        return False
    subject = concept(picture["subject"])
    if subject is not None and concept(words) == subject:
        return True
    utterance = F.normalize(vector(words), dim=0)
    return (
        max(
            float(utterance @ F.normalize(vector(text), dim=0))
            for text in (picture["subject"], picture["scene"])
        )
        > 0.44
    )


class VisualImagination:
    def __init__(self, graph, data=None):
        self.data = weights() if data is None else data
        self.population = VisualPopulation(graph) if self.data is not None else None
        self.focus = None
        self.baseline = None
        self.code = None
        self.ticks = 0
        self.suggestion = None
        self.plan_activity = None
        self.report = {}
        self.pixels = None
        self.session = None
        self.history = {}
        self.desires = []
        self.activity_estimates = []
        self.ranked_at = -10000
        self.ranked_scene = None
        self.detail_pixels = None
        self.private_choices = {}
        self.private_memory = []
        self.preference_context = None
        self.scan = None
        self.scan_code = None
        self.optical_code = None
        self.scan_session = None
        self.recalled = None
        self.optics = optical_readout() if self.data else None
        self.retinal_mix = 0.0
        self.colour_energy = (
            self.data["readout"]["paint"].square().sum(1) if self.data else None
        )

    def receive_scan(self, session, frame_tick, scan, *, calibrate=True):
        w, h, tick = scan.get("width"), scan.get("height"), scan.get("tick")
        if (
            w != 24
            or h != 16
            or type(tick) is not int
            or not 0 <= frame_tick - tick <= 24
        ):
            raise ValueError("Invalid resident-eye frame dimensions or timestamp")
        if self.scan_session == session and self.scan and tick <= self.scan["tick"]:
            return
        raw = base64.b64decode(scan["rgb"], validate=True)
        if len(raw) != w * h * 3:
            raise ValueError("Incomplete resident-eye image")
        self.scan = dict(tick=tick, width=w, height=h, rgb=raw)
        for key in ("yaw", "pitch"):
            angle = scan.get(key)
            if isinstance(angle, (int, float)) and math.isfinite(angle):
                self.scan[key] = float(angle)
        self.scan_session = session
        if not calibrate or not self.data:
            return
        image = (
            torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            .reshape(h, w, 3)
            .permute(2, 0, 1)
            .float()
            / 255.0
        )
        resampled = (
            F.interpolate(
                image[None], (SIZE, SIZE), mode="bilinear", align_corners=False
            )[0]
            .permute(1, 2, 0)
            .flatten()
        )

        def encode(readout):
            basis = readout["paint"]
            return (
                (basis @ (resampled - readout["canvas_mean"]))
                / basis.square().sum(1).clamp_min(1.0e-7)
            ).clamp(-1, 1)

        self.scan_code = encode(self.data["readout"])
        self.optical_code = encode(self.optics) if self.optics else self.scan_code

    def recall_scan(self, session, tick, origin):
        if (
            self.scan_code is None
            or self.scan_session != session
            or tick - self.scan["tick"] > 60
        ):
            return False
        self.recalled = (self.optical_code.clone(), self.scan["tick"])
        self.suggest(-1, session, tick, origin)
        self.focus = None
        return True

    def suggest(self, index, session, tick, origin="visitor suggestion"):
        if index is not None:
            self.suggestion = (index, session, tick + 1200, origin)

    def intention(self, choice, session, tick):
        if not self.data:
            return
        from cardinal_desire import ACTIVITIES

        aliases = {
            "approach": "walking",
            "explore": "exploring",
            "rest": "resting",
            "observe": "sky",
        }
        name = choice.removeprefix("imagine ").strip()
        if choice == "observe":
            return
        name = aliases.get(name, name)
        private = choice.startswith("imagine ")
        if not private and name not in ACTIVITIES:
            return
        idx = concept(name)
        if private:
            if self.private_memory and (
                self.private_memory[-1].get("session"),
                self.private_memory[-1].get("tick"),
            ) == (session, tick):
                return
            category = self.data["names"][idx] if idx is not None else None
            if category:
                previous = self.private_choices.get(category, {})
                if (previous.get("session"), previous.get("tick")) == (session, tick):
                    return
                self.private_choices[category] = dict(
                    count=previous.get("count", 0) + 1, session=session, tick=tick
                )
            if self.session == session and self.preference_context is not None:
                self.private_memory.append(
                    dict(
                        subject=name,
                        session=session,
                        tick=tick,
                        context=self.preference_context.tolist(),
                    )
                )
                self.private_memory = self.private_memory[-48:]
        if idx is not None:
            self.plan_activity = (idx, session, tick + 900)
            for k in self.history:
                self.history[k] *= 0.95
            category = self.data["names"][idx]
            self.history[category] = self.history.get(category, 0.0) + 1.0

    def choose(self, session, frame, food):
        tick = frame["tick"]
        if (
            self.suggestion
            and self.suggestion[1] == session
            and self.suggestion[2] >= tick
        ):
            return self.suggestion[0], self.suggestion[3]
        if food and food.get("goal"):
            idx = concept(food["goal"]["item"])
            if idx is not None:
                return idx, "anticipated meal"
        if (
            self.plan_activity
            and self.plan_activity[1] == session
            and self.plan_activity[2] >= tick
        ):
            return self.plan_activity[0], "resident's chosen activity"
        # A sky cue requires a genuine outdoor observation. An indoor fallback would invent a view.
        if (
            not frame.get("sheltered", True)
            and frame.get("ahead")
            and frame.get("day") is not None
        ):
            scene = (
                "night sky"
                if not frame["day"]
                else "cloudy sky"
                if frame.get("precipitation", "none") != "none"
                else "sky"
            )
            return concept(scene), "sky anticipated from outdoor conditions"
        return None

    def prepare(self, session, frame, food, rates, spikes, regulation, emotions):
        if not self.data:
            return
        if session != self.session:
            self.population.current = None
            self.population.shadow_rates = None
        if self.scan_session != session or (
            self.scan and frame["tick"] - self.scan["tick"] > 60
        ):
            self.scan_code = None
            self.optical_code = None
            self.scan = None
        self.update_desires(session, frame, regulation, emotions)
        current = self.choose(session, frame, food)
        if session != self.session or current != self.focus:
            if current and (
                session != self.session or self.baseline is None or self.code is None
            ):
                self.baseline = self.population.measure(rates, spikes)
            self.session = session
            self.focus = current
            self.ticks = 0
            self.pixels = None
            self.detail_pixels = None
            self.report = {}
            if not current:
                self.baseline = None
            self.code = (
                (
                    self.recalled[0]
                    if current[0] == -1
                    else self.data["cues"][current[0]]
                )
                if current
                else None
            )

    def update_desires(self, session, frame, regulation, emotions, imagery=None):
        scene = (
            (imagery.attention.episode, imagery.attention.phase)
            if imagery and imagery.attention.episode is not None
            else None
        )
        if (
            session != self.session
            or scene != self.ranked_scene
            or frame["tick"] - self.ranked_at >= 20
        ):
            from cardinal_desire import preferences, signals

            self.preference_context = signals(frame, regulation, emotions)
            self.activity_estimates = preferences(
                frame,
                regulation,
                emotions,
                self.history,
                self.private_memory,
                limit=None,
            )
            if imagery and scene is not None:
                self.activity_estimates = imagery.rank_activities(
                    self.activity_estimates
                )
            self.desires = self.activity_estimates[:3]
            self.ranked_at = frame["tick"]
            self.ranked_scene = scene

    def stimulate(self, drive):
        self.retinal_mix = 0.0
        if self.code is not None:
            combined = self.code
            if self.scan_code is not None and self.focus[0] != -1:
                self.retinal_mix = 0.12
                combined = torch.lerp(self.code, self.scan_code, self.retinal_mix)
            self.population.drive(drive, combined)
        elif self.scan_code is not None:
            self.retinal_mix = 1.0
            self.population.drive(drive, self.scan_code)
        elif self.population:
            self.population.current = None
            self.population.shadow_rates = None

    def observe(self, rates, spikes, tick):
        if self.code is None:
            return
        self.ticks += 1
        if self.data.get("paired_reference"):
            response = self.population.response(rates, spikes)
        else:
            response = self.population.measure(rates, spikes) - self.baseline
        recalled = self.focus[0] == -1
        readout = self.optics if recalled and self.optics else self.data["readout"]
        latent = neural_code(response, readout)
        pixels = paint_code(latent, readout)
        self.pixels = (
            (pixels * 255).round().to(torch.uint8).contiguous().numpy().tobytes()
        )
        size = readout.get("detail_size", SIZE)
        if size != SIZE:
            detail = paint_code(latent, readout, detail=True)
            self.detail_pixels = (
                detail.mul(255).round().to(torch.uint8).contiguous().numpy().tobytes()
            )
        subject = "remembered view" if recalled else self.data["names"][self.focus[0]]
        self.report = dict(
            concept=subject,
            origin=self.focus[1],
            tick=tick,
            frames=self.ticks,
            width=SIZE,
            height=SIZE,
            detail_size=size,
            private_selections=self.private_choices.get(subject, {}).get("count", 0),
            current_scan_tick=self.scan["tick"] if self.scan else None,
            retinal_mix=self.retinal_mix,
            recalled_scan_tick=self.recalled[1] if recalled else None,
            fly_cells=self.population.fly.numel(),
            human_parcels=self.population.human.numel(),
            rate_rms=round(float(response[: 2 * DIM].square().mean().sqrt()), 5),
            spike_rms=round(float(response[2 * DIM :].square().mean().sqrt()), 5),
        )
        if not recalled and self.ticks >= 8 and self.report["rate_rms"] > 0.008:
            # Nearest appearance in the decoded colour space, independently of the intended subject.
            distances = (self.data["cues"] - latent).square() @ self.colour_energy
            closest, ids = distances.topk(2, largest=False)
            if closest[0] < 0.85 * closest[1]:
                recovered = self.data["names"][int(ids[0])]
                self.report["decoded_subject"] = recovered
                self.report["description"] = self.data.get("descriptions", {}).get(
                    recovered, recovered
                )
