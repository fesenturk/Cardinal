"""Measured fly synapse counts and human cortical tractography for the game controller."""

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from embodied_motivation import MotorExperience
from cardinal_imagination import MotorImagination
from cardinal_motor_output import motor_output


SOURCE = (
    Path(__file__).resolve().parent / "artifacts/cardinal-world/connectomes/sources"
)
HASHES = {
    "fly-matrix.npy": "428981abc8fc8bc6a162104e0c9e147276fd7910fd1e4574ad2e88d6a7bf9b7b",
    "human-sc.npy": "8708cde7d99292892bfb571a895f95c092df51836816a4659d7d1a408391f8d5",
    "human-labels.xlsx": "a44d8403dd802dc9010653a11b6207be47bc4d507cd766e89f4c14c70314ff89",
}
GROUPS = (slice(0, 42), slice(42, 60), slice(60, 110), slice(110, 152))
EPG = GROUPS[2]


def cortical_labels():
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(SOURCE / "human-labels.xlsx") as z:
        strings = [
            "".join(n.itertext()) for n in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//s:row", ns):
        cells = {}
        for cell in row:
            value = cell.findtext("s:v", "", ns)
            cells[re.sub(r"\d", "", cell.get("r", ""))] = (
                strings[int(value)] if cell.get("t") == "s" else value
            )
        if cells.get("E") == "cortex":
            rows.append((cells["D"], cells["C"]))
    if len(rows) != 68 or len(set(rows)) != 68:
        raise ValueError("The human parcel table changed")
    return rows


@lru_cache(maxsize=1)
def anatomy():
    for name, digest in HASHES.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Connectome checksum mismatch: " + name)
    raw = np.load(SOURCE / "fly-matrix.npy", allow_pickle=False)
    human = np.load(SOURCE / "human-sc.npy", allow_pickle=False)
    if (
        raw.shape != (152, 152)
        or raw.sum() != 129473
        or human.shape != (68, 68)
        or not np.allclose(human, human.T)
    ):
        raise ValueError("Unexpected anatomical arrays")
    # Source rows are presynaptic, source columns postsynaptic. The neuronal signs and
    # gains are modeling assumptions; the support and relative within-class counts are measured.
    w = raw.copy()
    for sl, gain in ((slice(0, 110), 1.33), (slice(110, 152), -0.38)):
        w[sl] = gain * w[sl] / np.maximum(1, w[sl].sum(0))
    # Extract the circular coordinate from direct and two-step EPG connectivity.
    outgoing = raw / np.maximum(1, raw.sum(1, keepdims=True))
    ring = outgoing[EPG, EPG] + outgoing[EPG, :110] @ outgoing[:110, EPG]
    ring = (ring + ring.T) * 0.5
    d = np.maximum(ring.sum(1), 1e-9) ** -0.5
    _, vec = np.linalg.eigh(d[:, None] * ring * d)
    angle = np.arctan2(vec[:, -3], vec[:, -2])
    angle = angle - angle[0]
    if np.sin(angle[4]) < 0:
        angle = -angle  # L1 defines zero and L3 fixes handedness.
    vector = np.exp(1j * angle)
    phase = np.angle(raw[EPG].T @ vector)
    phase[EPG] = angle
    labels = cortical_labels()

    def region(*names):
        return torch.tensor(
            [i for i, (_, v) in enumerate(labels) if v in names], dtype=torch.long
        )

    sensory = torch.zeros(3, 68)
    for row, names in enumerate(
        (("pericalcarine", "lingual"), ("transversetemporal",), ("postcentral",))
    ):
        sensory[row, region(*names)] = 1.0
    human = human / np.maximum(human.sum(0), 1e-8)
    return (
        torch.tensor(w.T.copy(), dtype=torch.float32),
        torch.tensor(np.mod(phase, 2 * np.pi), dtype=torch.float32),
        torch.tensor(human.T.copy(), dtype=torch.float32),
        sensory,
        region("superiorparietal", "supramarginal"),
        region("precentral"),
        region("insula"),
    )


class LegSense(nn.Module):
    """Estimate bilateral support, effort and landing from authoritative game motion."""

    def __init__(self):
        super().__init__()
        self.register_buffer("rates", torch.zeros(4))

    @torch.no_grad()
    def sample(self, body, speed, seconds):
        grounded = body["grounded"]
        striding = body["striding"] and grounded
        # Minecraft has one collision hull. Left/right support is an estimated gait
        # phase. Its clock advances only on measured, self-propelled ground travel.
        swing = 0.47 * math.sin(body["phase"]) if striding else 0.0
        support = (0.5 + swing, 0.5 - swing) if grounded else (0.0, 0.0)
        effort = min(1.0, speed / 0.16) if striding else 0.0
        signal = self.rates.new_tensor((*support, effort, body["landing"]))
        tau = self.rates.new_tensor((0.12, 0.12, 0.35, 0.22))
        self.rates.lerp_(signal, -torch.expm1(-seconds / tau))
        left, right, effort, landing = self.rates.tolist()
        posture = (
            "walking"
            if striding
            else "standing"
            if grounded
            else "falling"
            if body["vertical"] < -0.02
            else "airborne"
        )
        return dict(
            posture=posture,
            grounded=grounded,
            footfalls=body["footfalls"],
            left_support=round(left, 4),
            right_support=round(right, 4),
            effort=round(effort, 4),
            landing=round(landing, 4),
        )


class HeadingReference(nn.Module):
    """Two empirical anatomical graphs, with separately defined game encoders and dynamics."""

    def __init__(self, control="measured"):
        super().__init__()
        fly, phase, human, sensory, attention, motor, insula = anatomy()
        if control == "shuffled":
            rng = torch.Generator().manual_seed(841)
            # Preserve each cell class and the actual weight distribution, scramble anatomical identity.
            permutation = torch.cat(
                [
                    torch.randperm(sl.stop - sl.start, generator=rng) + sl.start
                    for sl in GROUPS
                ]
            )
            fly = fly[permutation][:, permutation]
            p = torch.randperm(68, generator=rng)
            human = human[p][:, p]
        elif control == "disconnected":
            fly = torch.zeros_like(fly)
            human = torch.zeros_like(human)
        elif control != "measured":
            raise ValueError("Unknown anatomical control")
        for key, value in (
            ("fly", fly),
            ("human", human),
            ("phase", phase),
            ("sensory", sensory),
            ("attention", attention),
            ("motor", motor),
            ("insula", insula),
        ):
            self.register_buffer(key, value, persistent=False)
        self.register_buffer("fly_rates", torch.zeros(152))
        self.register_buffer("human_rates", torch.zeros(68))
        self.legs = LegSense()
        self.register_buffer("skin_rates", torch.zeros(3))
        self.somatosensory = [
            cortical_labels().index((side, "postcentral")) for side in ("R", "L")
        ]
        self.orders = [torch.argsort(phase[sl]) for sl in GROUPS]
        self.axes = torch.stack((torch.cos(phase[EPG]), torch.sin(phase[EPG])))
        self.session = None
        self.tick = None
        self.yaw = None
        self.last_cue = None
        self.touch = 0.0

    def save_dynamic(self):
        return dict(
            state={k: v.clone() for k, v in self.state_dict().items()},
            session=self.session,
            tick=self.tick,
            yaw=self.yaw,
            last_cue=self.last_cue,
            touch=self.touch,
        )

    def restore(self, saved):
        if not saved:
            return
        state = dict(saved["state"])
        state.setdefault("legs.rates", torch.zeros_like(self.legs.rates))
        state.setdefault("skin_rates", torch.zeros_like(self.skin_rates))
        self.load_state_dict(state)
        self.session, self.tick, self.yaw = (
            saved["session"],
            saved["tick"],
            saved["yaw"],
        )
        self.last_cue = saved.get("last_cue")
        self.touch = saved.get("touch", 0.0)

    @torch.no_grad()
    def shift(self, delta):
        if abs(delta) < 0.001:
            return
        for sl, order in zip(GROUPS, self.orders):
            phase = self.phase[sl][order]
            rates = self.fly_rates[sl][order]
            desired = (phase + math.radians(delta)) % (2 * math.pi)
            hi = torch.searchsorted(phase, desired) % len(phase)
            lo = (hi - 1) % len(phase)
            width = (phase[hi] - phase[lo]) % (2 * math.pi)
            frac = ((desired - phase[lo]) % (2 * math.pi)) / width.clamp_min(1e-6)
            self.fly_rates[sl][order] = torch.lerp(
                rates[lo], rates[hi], frac.clamp(0, 1)
            )

    @torch.no_grad()
    def step(
        self,
        dt,
        turn=0.0,
        bearing=None,
        strength=0.0,
        sensory=(0.0, 0.0, 0.0),
        legs=None,
    ):
        self.shift(turn)
        if bearing is not None and strength > 0:
            cue = torch.exp(
                3.2 * (torch.cos(self.phase[EPG] - math.radians(bearing)) - 1)
            )
            epg = self.fly_rates[EPG]
            epg.add_((1 - epg) * cue * min(1.0, strength))
        drive = self.sensory.T @ torch.as_tensor(sensory, dtype=torch.float32).clamp(
            0, 1
        )
        if legs is not None:
            # Contralateral support and movement feed the two postcentral parcels.
            feedback = (
                torch.stack((legs[0], legs[1])) * 0.4 + legs[2] * 0.25 + legs[3] * 0.28
            )
            drive[self.somatosensory] = (drive[self.somatosensory] + feedback).clamp(
                0, 1
            )
        # Stable substeps also make replay independent of Paper's frame delivery interval.
        n = max(1, math.ceil(min(dt, 5.0) / 0.10))
        seconds = min(dt, 5.0) / n
        for _ in range(n):
            fly = (
                self.fly @ self.fly_rates - 0.035 * self.fly_rates[EPG].mean()
            ).clamp(0, 1)
            self.fly_rates.lerp_(fly, -math.expm1(-seconds / 0.65))
            cortical = (self.human @ self.human_rates * 0.91 + drive).clamp(0, 1)
            self.human_rates.lerp_(cortical, -math.expm1(-seconds / 0.52))
        return self.readout()

    def readout(self):
        epg = self.fly_rates[EPG]
        cx, cy = (self.axes @ epg).tolist()
        concentration = math.hypot(cx, cy) / max(1e-8, float(epg.sum()))
        confidence = min(1.0, float(epg.max()) * concentration * 1.65)
        bearing = math.degrees(math.atan2(cy, cx)) if confidence >= 0.018 else None
        att = float(self.human_rates[self.attention].mean())
        motor = float(self.human_rates[self.motor].mean())
        insula = float(self.human_rates[self.insula].mean())
        return dict(
            fly_cells=152,
            human_regions=68,
            bearing_degrees=round(bearing, 2) if bearing is not None else None,
            directional_confidence=round(confidence, 5),
            parietal=round(att, 5),
            precentral=round(motor, 5),
            insula=round(insula, 5),
            course_bias=round(
                max(-45.0, min(45.0, bearing or 0.0)) * confidence * 0.72, 3
            ),
            gaze_gain=round(min(0.25, att * 1.8), 4),
        )

    def reset_frame_inputs(self):
        self.fly_rates.zero_()
        self.legs.rates.zero_()
        self.skin_rates.zero_()
        self.last_cue = None
        self.touch = 0.0

    def frame(self, session, frame):
        tick = frame["tick"]
        yaw = frame["pose"]["head_yaw"]
        if session == self.session and self.tick is not None and tick <= self.tick:
            return self.readout()
        continuous = (
            session == self.session
            and self.tick is not None
            and tick - self.tick <= 100
        )
        dt = (tick - self.tick) / 20 if continuous else 0.2
        if not continuous:
            self.reset_frame_inputs()
        delta = (
            math.remainder(yaw - self.yaw, 360.0)
            if continuous and self.yaw is not None
            else 0.0
        )
        self.session, self.tick, self.yaw = session, tick, yaw
        sound = frame.get("sound", {})
        age = tick - sound.get("tick", -100000)
        loud = (
            sound.get("strength", 0) * 2 ** (-min(200, max(0, age)) / 14)
            if 0 <= age < 100
            else 0.0
        )
        ident = (sound.get("tick"), sound.get("kind"))
        bearing = None
        if loud > 0.12 and ident != self.last_cue:
            bearing = {
                "ahead": 0.0,
                "to the right": 90.0,
                "behind": 180.0,
                "to the left": -90.0,
            }.get(sound.get("direction"))
            self.last_cue = ident
        self.touch *= 2 ** (-dt / 2.0)
        visual = min(
            1.0,
            0.12 * len(frame.get("surroundings", []))
            + 0.62 * bool(frame.get("avatars"))
            + 0.17 * bool(frame.get("ahead")),
        )
        visual *= frame.get("light", 0) / 15
        cold = max(0.0, min(1.0, (0.45 - frame.get("biome_heat", 0.8)) / 0.85))
        life = frame.get("life", {})
        temperature = life.get("temperature_c")
        if temperature is not None:
            cold = max(0.0, min(1.0, (14.0 - temperature) / 24.0))
        heat = (
            max(0.0, min(1.0, (temperature - 28.0) / 18.0))
            if temperature is not None
            else 0.0
        )
        support = {
            "sitting": 0.16,
            "lying": 0.30,
            "sleeping": 0.30,
            "crawling": 0.23,
        }.get(life.get("posture"), 0.0)
        scene_touch = frame.get("scene_proximity", {}).get("simulated_contact", 0.0)
        cutaneous = self.skin_rates.new_tensor(
            (
                cold,
                float(frame.get("wet", False)),
                min(1.0, self.touch + support + scene_touch),
            )
        )
        self.skin_rates.lerp_(
            cutaneous, -torch.expm1(-dt / self.skin_rates.new_tensor((2.2, 1.4, 0.18)))
        )
        legs = frame.get("legs")
        leg_state = (
            self.legs.sample(legs, frame["pose"].get("speed", 0.0), dt)
            if legs
            else None
        )
        skin_drive = min(
            1.0,
            float(self.skin_rates @ self.skin_rates.new_tensor((0.12, 0.16, 0.85)))
            + 0.13 * heat,
        )
        result = self.step(
            dt,
            delta,
            bearing,
            loud,
            (visual, loud, skin_drive),
            self.legs.rates if legs else None,
        )
        result["skin"] = {
            k: round(v, 4)
            for k, v in zip(("cold", "wet", "contact"), self.skin_rates.tolist())
        }
        if leg_state:
            if life.get("posture") in (
                "sitting",
                "lying",
                "sleeping",
                "crawling",
                "crouching",
            ):
                leg_state["posture"] = life["posture"]
            leg_state["postcentral"] = round(
                float(self.human_rates[self.somatosensory].mean()), 5
            )
            result["legs"] = leg_state
        cue_age = (tick - self.last_cue[0]) / 20 if self.last_cue else None
        result["cue_age_seconds"] = cue_age
        if cue_age is None or cue_age > 8:
            result["course_bias"] = 0.0
        return result


class Connectome(HeadingReference):
    """One recurrent state and one sparse operator for the fly, cortex and deep nuclei."""

    def __init__(self, *, spike_feedback=True):
        nn.Module.__init__(self)
        from cardinal_whole_brain import whole_graph
        from cardinal_spiking import PopulationSpikes

        self.graph = whole_graph()
        from cardinal_human_circuit import HumanCorticalCircuit

        self.h01 = HumanCorticalCircuit(self.graph)
        self.register_buffer("rates", torch.zeros(self.graph.size))
        self.spiking = PopulationSpikes(self.graph.size, self.graph.fly_count)
        self.spiking.projection_enabled = spike_feedback
        self.register_buffer("happiness", torch.zeros(()))
        self.register_buffer("skin_rates", torch.zeros(3))
        self.legs = LegSense()
        self.attention = self.graph.region("superiorparietal", "supramarginal")
        self.motor = self.graph.region("precentral")
        self.precentral_lr = [
            self.graph.labels.index((side, "precentral")) for side in ("L", "R")
        ]
        self.motor_output = None
        self.insula = self.graph.region("insula")
        self.somatosensory = [
            self.graph.labels.index((side, "postcentral")) for side in ("R", "L")
        ]
        self.session = None
        self.tick = None
        self.yaw = None
        self.last_cue = None
        self.touch = 0.0
        self.steps = 0
        self.last_ms = 0.0
        self.body_inputs = {}
        self.last_channels = {}
        self._spike_window = None
        self.regional_sample_at = None
        self.language_counts = {}
        self.last_language = {}
        self.last_heard = {}
        self.speaker_context = {}
        self.motor_experience = MotorExperience()
        self.imagination = MotorImagination()
        from cardinal_visual_imagination import VisualImagination

        self.visual = VisualImagination(self.graph)
        self.open_imagination = None
        self.self_model = None
        self.saved_visual_learning = None
        self.molecular_gain = torch.ones(len(self.graph.labels))
        self.pathways = {}
        self.emotions = {}
        self.regulation = {}
        self.activity_proposals = []
        self.resident_plans = []
        self.update_regulation(0.0)

    @property
    def fly_rates(self):
        return self.rates[: self.graph.fly_count]

    @property
    def human_rates(self):
        return self.rates[self.graph.fly_count :]

    def save_dynamic(self):
        saved = super().save_dynamic()
        learning = (
            self.open_imagination.save()
            if self.direct_imagery
            else self.saved_visual_learning
        )
        if learning is not None:
            saved["visual_learning"] = learning
        saved.update(
            atlas=self.graph.meta["version"],
            steps=self.steps,
            pathway_feedback=self.readout()["pathways"],
            language_counts=dict(self.language_counts),
            last_language=dict(self.last_language),
            last_heard=dict(self.last_heard),
            motor_experience={
                k: v.clone() for k, v in self.motor_experience.counts.items()
            },
            imagination=self.imagination.save(),
            activity_habits=dict(self.visual.history),
            private_visual_choices={
                k: dict(v) for k, v in self.visual.private_choices.items()
            },
            private_visual_memory=list(self.visual.private_memory),
            activity_proposals=list(self.activity_proposals),
            resident_plans=list(self.resident_plans),
            speaker_context={k: dict(v) for k, v in self.speaker_context.items()},
        )
        return saved

    def reset_frame_inputs(self):
        # A discontinuous head pose invalidates bearings and contact, while the resident persists.
        epg = self.graph.epg
        self._spike_window = None
        self.regional_sample_at = None
        self.motor_output = None
        self.rates[epg] = 0.0
        self.spiking.trace[epg] = 0.0
        self.spiking.membrane[epg] = 0.0
        self.spiking.events[epg] = 0
        self.legs.rates.zero_()
        self.skin_rates.zero_()
        self.last_cue = None
        self.touch = 0.0

    def restore(self, saved):
        self._spike_window = None
        self.regional_sample_at = None
        self.motor_output = None
        if not saved:
            return
        self.saved_visual_learning = saved.get("visual_learning")
        if self.direct_imagery:
            self.open_imagination.restore(self.saved_visual_learning)
        state = dict(saved["state"])
        if "rates" not in state and "fly_rates" in state:
            # The previous specimen has no FlyWire root IDs. Transfer its decoded
            # functional bearing and the 68 matching cortical rates, never cell indices.
            prior = HeadingReference()
            prior.restore(saved)
            old = prior.readout()
            migrated = torch.zeros_like(self.rates)
            migrated[self.graph.fly_count : self.graph.fly_count + 68] = (
                prior.human_rates
            )
            if old["bearing_degrees"] is not None:
                shape = torch.exp(
                    3.2
                    * (
                        (self.graph.phase - math.radians(old["bearing_degrees"])).cos()
                        - 1
                    )
                )
                migrated[self.graph.epg] = prior.fly_rates[EPG].max() * shape
            state = dict(
                rates=migrated,
                skin_rates=prior.skin_rates,
                **{"legs.rates": prior.legs.rates},
            )
        elif saved.get("atlas") == "fafb-v783-human-multiscale-v1" and state[
            "rates"
        ].shape == (self.graph.fly_count + 214,):
            expanded = torch.zeros_like(self.rates)
            expanded[: len(state["rates"])] = state["rates"]
            state["rates"] = expanded
        elif saved.get("atlas") != self.graph.meta["version"]:
            raise ValueError("Checkpoint belongs to a different brain atlas")
        state.setdefault("legs.rates", torch.zeros_like(self.legs.rates))
        state.setdefault("skin_rates", torch.zeros_like(self.skin_rates))
        state.setdefault("happiness", torch.zeros_like(self.happiness))
        if not any(k.startswith("spiking.") for k in state):
            # Earlier snapshots contain population rates but no spike history.
            for key, value in self.spiking.state_dict().items():
                state["spiking." + key] = (
                    value if key.startswith("cell.") else torch.zeros_like(value)
                )
            state["spiking.trace"] = state["rates"].sqrt()
            state["spiking.membrane"] = self.spiking.initial_phase(
                state["rates"].numel()
            )
        if not any(k.startswith("h01.") for k in state):
            state.update({"h01." + k: v for k, v in self.h01.state_dict().items()})
        self.load_state_dict(state)
        self.session, self.tick, self.yaw = (
            saved.get("session"),
            saved.get("tick"),
            saved.get("yaw"),
        )
        self.last_cue = saved.get("last_cue")
        self.touch = saved.get("touch", 0.0)
        self.steps = saved.get("steps", 0)
        self.language_counts = dict(saved.get("language_counts", {}))
        self.last_language = dict(saved.get("last_language", {}))
        self.last_heard = dict(saved.get("last_heard", {}))
        self.speaker_context = {
            k: dict(v) for k, v in saved.get("speaker_context", {}).items()
        }
        self.motor_experience.restore(saved.get("motor_experience", {}))
        if saved.get("imagination"):
            self.imagination.restore(saved["imagination"])
        else:
            self.imagination = MotorImagination()
        self.visual.history = dict(saved.get("activity_habits", {}))
        self.visual.private_choices = {
            k: dict(v) for k, v in saved.get("private_visual_choices", {}).items()
        }
        self.visual.private_memory = list(saved.get("private_visual_memory", []))[-48:]
        self.activity_proposals = [
            dict(row)
            for row in saved.get("activity_proposals", [])
            if isinstance(row, dict) and row.get("activity")
        ][-8:]
        self.resident_plans = [
            dict(row)
            for row in saved.get("resident_plans", ())
            if isinstance(row, dict)
            and row.get("activity")
            and type(row.get("revision")) is int
        ][-12:]
        self.update_regulation(0.0)

    @torch.no_grad()
    def shift(self, delta):
        if abs(delta) < 0.001:
            return
        order = self.graph.order
        phase = self.graph.phase[order]
        indices = self.graph.epg[order]
        samples = self.rates[indices]
        desired = (phase + math.radians(delta)) % (2 * math.pi)
        hi = torch.searchsorted(phase, desired) % len(phase)
        lo = (hi - 1) % len(phase)
        width = (phase[hi] - phase[lo]) % (2 * math.pi)
        frac = ((desired - phase[lo]) % (2 * math.pi)) / width.clamp_min(1.0e-6)
        self.rates[indices] = torch.lerp(samples[lo], samples[hi], frac.clamp(0, 1))

    @torch.no_grad()
    def write_rate_jump(self, indices, previous, following, source):
        self.rates[indices] = following
        if self.direct_imagery:
            self.open_imagination.record_impulse(indices, following - previous, source)

    @torch.no_grad()
    def apply_impulse(self, indices, strength, *, source="operator"):
        """Perturb local rate variables in place. The input strength is dimensionless."""
        if not math.isfinite(strength) or not -1 <= strength <= 1:
            raise ValueError("Impulse strength must be finite and in [-1, 1]")
        indices = torch.as_tensor(indices, device=self.rates.device)
        if (
            indices.ndim != 1
            or indices.dtype not in (torch.int32, torch.int64)
            or indices.numel() == 0
        ):
            raise ValueError("Select at least one integer graph index")
        indices = indices.unique()
        if int(indices[0]) < 0 or int(indices[-1]) >= self.rates.numel():
            raise ValueError("Impulse target is outside the graph")
        current = self.rates[indices]
        following = (
            current + (1 - current) * strength
            if strength >= 0
            else current * (1 + strength)
        )
        self.write_rate_jump(indices, current, following, source)
        self.update_regulation(0.0)

    def previous_heard(self, speaker, session, tick):
        entry = self.speaker_context.get(speaker.casefold(), {})
        if (
            entry.get("session") == session
            and 0 <= tick - entry.get("tick", -10000) <= 2400
        ):
            return entry.get("text", "")
        return ""

    def remember_heard(self, speaker, session, tick, text):
        key = speaker.casefold()
        self.speaker_context.pop(key, None)
        self.speaker_context[key] = dict(session=session, tick=tick, text=text[:500])
        if len(self.speaker_context) > 32:
            self.speaker_context.pop(next(iter(self.speaker_context)))

    @torch.no_grad()
    def language_event(self, appraisal, source="heard"):
        """Write heard or self-generated semantics to the same recurrent tissue."""
        if source not in ("heard", "speech", "intention"):
            raise ValueError("Unknown language feedback source")
        appraisal = torch.as_tensor(appraisal, dtype=torch.float32)
        if appraisal.shape != (3,) or not torch.isfinite(appraisal).all():
            raise ValueError("Invalid language appraisal")
        before = dict(self.regulation)
        peak = 0.0
        for name, strength in zip(
            ("hearing", "reward", "loss", "aversion"), (0.09, *appraisal.clamp(0, 1))
        ):
            fly, human = self.graph.inputs[name]
            for indices in (fly, human):
                current = self.rates[indices]
                delta = (
                    (1 - current)
                    * float(strength)
                    * (0.24 if source == "heard" else 0.12)
                )
                self.write_rate_jump(indices, current, current + delta, source)
                if delta.numel():
                    peak = max(peak, float(delta.max()))
        if source != "heard":
            current = self.human_rates[self.motor]
            self.human_rates[self.motor] = torch.lerp(
                current, torch.ones_like(current), 0.025
            )
        self.update_regulation(0.0)
        self.language_counts[source] = self.language_counts.get(source, 0) + 1
        self.last_language = dict(
            source=source,
            count=self.language_counts[source],
            appraisal=appraisal.tolist(),
            peak_input=round(peak, 6),
            peak_readout_change=round(
                max(abs(self.regulation[k] - v) for k, v in before.items()), 6
            ),
        )
        if source == "heard":
            self.last_heard = dict(
                input=dict(zip(("reward", "loss", "aversion"), appraisal.tolist())),
                anger_before=before.get("irritability", 0.0),
                anger_after=self.emotions["anger"],
            )
        return dict(self.last_language)

    @torch.no_grad()
    def mental_feedback(self, route, appraisal, confidence):
        before = dict(self.regulation)
        peak = 0.0
        for name, strength in zip(
            ("curiosity", "reward", "loss", "aversion"), (0.10 * confidence, *appraisal)
        ):
            for indices in self.graph.inputs[name]:
                previous = self.rates[indices]
                delta = (1 - previous) * float(strength) * 0.16
                self.write_rate_jump(indices, previous, previous + delta, route)
                peak = max(peak, float(delta.max()))
        self.update_regulation(0.0)
        return dict(
            step=self.steps,
            peak_rate_change=round(peak, 6),
            peak_regulation_change=round(
                max(abs(v - before[k]) for k, v in self.regulation.items()), 6
            ),
        )

    @torch.no_grad()
    def injury_event(self, intensity):
        # Phasic impact enters immediately; subsequent frames also carry decaying body afferents.
        for indices in self.graph.inputs["fast_injury"]:
            current = self.rates[indices]
            self.write_rate_jump(
                indices, current, current + (1 - current) * 0.36 * intensity, "impact"
            )
        self.last_channels["fast_injury"] = intensity
        self.update_regulation(0.0)

    @torch.no_grad()
    def action_result(self, confirmed, outcome=None, key=None):
        """Reafference from a server-confirmed act, or attention to a prediction error."""
        region = self.somatosensory if confirmed else self.attention
        current = self.human_rates[region]
        self.human_rates[region] = torch.lerp(current, torch.ones_like(current), 0.045)
        self.update_regulation(0.0)
        learned = self.motor_experience.observe(key, outcome)
        return dict(
            confirmed=bool(confirmed),
            peak_input=round(float((self.human_rates[region] - current).max()), 6),
            learned=learned,
        )

    @torch.no_grad()
    def predict_motion(self, session, frame, action):
        blocked = frame.get("navigation", {}).get("state") == "blocked"
        speed = max(0.0, min(float(frame.get("pose", {}).get("speed", 0.0)) * 20, 6.0))
        spike = self.imagination.step(
            session, frame["tick"], frame["position"], action, blocked, speed
        )
        self.imagination.report["food"] = self.imagination.food.forecast(frame)
        if spike:
            # A prediction error, measured after movement, drives orienting in both parts of the graph.
            targets = torch.cat(self.graph.inputs["startle"])
            self.apply_impulse(targets, 0.055, source="motion prediction error")
        return self.imagination.report

    @torch.no_grad()
    def advance(self, drive, seconds):
        """Advance every registered state from the same previous time level."""
        self._spike_window = None
        self.regional_sample_at = None
        self.motor_output = None
        if self.visual.population and not self.direct_imagery:
            self.visual.population.start_reference(self)
        self.spiking.advance(self.rates, seconds)
        release = self.spiking.transmission(self.rates)
        synaptic = self.graph.recurrent_current(release)
        # Preserve cortical return currents alongside sensory afferents. The
        # independent optic replay reads these presynaptic inputs at the same time level.
        afferents = drive.clone()
        self.h01.advance(release, afferents, seconds)
        if self.self_model is not None and seconds > 0:
            self.self_model.inject(afferents, self.steps + 1)
        target = synaptic + afferents
        if self.open_imagination:
            self.open_imagination.inject(
                target, self.rates, self.spiking.trace, seconds
            )
        if self.visual.population and not self.direct_imagery:
            self.visual.population.baseline_step(self, target, seconds)
        target[self.graph.fly_count :] *= self.molecular_gain
        target.clamp_(0, 1)
        if self.direct_imagery:
            self.open_imagination.measure_currents(
                self.rates,
                target,
                synaptic,
                afferents,
                release,
                -math.expm1(-seconds / 0.52),
            )
        # Slower EPG adaptation keeps a directional cue available between head turns.
        epg = self.graph.epg
        heading = torch.lerp(self.rates[epg], target[epg], -math.expm1(-seconds / 3.2))
        self.rates.lerp_(target, -math.expm1(-seconds / 0.52))
        self.rates[epg] = heading
        if self.open_imagination:
            self.open_imagination.observe(
                self.rates, self.spiking.trace, self.molecular_gain
            )
        if self.direct_imagery and hasattr(self.open_imagination, "apply_feedback"):
            self.open_imagination.apply_feedback(self)
        self.steps += 1
        if seconds > 0:
            self.regional_sample_at = time.time()
            self.motor_output = self.read_motor_output()
        if (
            seconds > 0
            and self.spiking.projection_enabled
            and self.spiking.feedback > 0
        ):
            # These are the inputs used by the sparse multiply above. The release
            # tensor is new each step. Events belong to a reused snnTorch buffer.
            self._spike_window = (
                self.steps,
                seconds,
                self.regional_sample_at,
                time.monotonic(),
                self.graph.matrix,
                release,
                self.spiking.events.clone(),
            )

    def read_motor_output(self):
        """One prospective body-relative command; the game separately confirms displacement."""
        from cardinal_human_circuit import CHANNELS
        from cardinal_regulation import ACTIONS, executive_scores

        cortical = dict(zip(CHANNELS, self.h01.output.tolist()))
        # Reuse the game executive's unmasked preferences. The last integrated
        # affect state is an input to this step, alongside fresh H01 output.
        scores = dict(
            zip(ACTIONS, executive_scores(self.regulation, cortical).tolist())
        )
        forward = max(scores["explore"], scores["approach"]) - scores["retreat"]
        brake = max(
            0.0,
            scores["rest"]
            - max(scores["explore"], scores["approach"], scores["retreat"]),
        )
        travel = math.tanh(forward) / (1 + brake)
        heading = self.rates[self.graph.epg]
        ahead, right = (
            self.graph.axes @ (heading - heading.mean()) / len(heading)
        ).tolist()
        left_motor, right_motor = self.human_rates[self.precentral_lr].tolist()
        # Engineered controller axes. Bilateral precentral recruitment and the
        # fly heading ring steer laterally. A startle/lowering pair supplies Y.
        x = math.tanh(left_motor - right_motor + 2 * right)
        y = math.tanh(cortical["startle"] - cortical["soreness"])
        z = travel + 2 * ahead
        attention = getattr(self.open_imagination, "attention", None)
        if attention is not None:
            with self.open_imagination.condition:
                if attention.episode == self.open_imagination.serial:
                    for bias in attention.motor_bias.values():
                        x += bias[0]
                        y += bias[1]
                        z += bias[2]
        return motor_output(self.steps, x, y, z)

    def fired_synapses(self):
        """Sample projected edges from the last completed positive-time recurrent step."""
        result = dict(
            available=False,
            step=self.steps,
            edges=[],
            sample_limit=32,
            sampled_count=0,
            candidate_count=0,
            eligible_in_sample=0,
            node_count=self.graph.size,
            fly_nodes=self.graph.fly_count,
            scope="sampled recurrent graph",
            sampling="stratified CSR",
            source="snntorch.Leaky",
            stale=True,
        )
        window = self._spike_window
        if window is None:
            return result
        step, seconds, captured_at, captured_mono, matrix, release, events = window
        stale = time.monotonic() - captured_mono >= 12
        result.update(
            step=step, captured_at=captured_at, window_ms=seconds * 1000, stale=stale
        )
        if stale:
            return result
        columns = matrix.col_indices().numpy()
        weights = matrix.values().numpy()
        count = min(len(columns), 65536)
        result.update(
            available=True,
            candidate_count=count,
            coordinate_bounds=self.graph.coordinate_bounds,
        )
        if not count:
            return result
        # Sample without replacement along the CSR edge list. A local generator
        # makes the readout replayable without touching the resident's RNG.
        boundaries = np.arange(count + 1, dtype=np.int64) * len(columns) // count
        rng = np.random.default_rng(step)
        offsets = rng.integers(boundaries[:-1], boundaries[1:])
        sources = columns[offsets]
        releases = release.numpy()[sources]
        spikes = events.numpy()[sources]
        currents = weights[offsets] * releases
        eligible = np.flatnonzero(
            (spikes > 0) & (currents != 0) & np.isfinite(currents)
        )
        result["eligible_in_sample"] = len(eligible)
        limit = result["sample_limit"]
        if len(eligible) > limit:
            eligible = eligible[
                (2 * np.arange(limit) + 1) * len(eligible) // (2 * limit)
            ]
        targets = (
            np.searchsorted(
                matrix.crow_indices().numpy(), offsets[eligible], side="right"
            )
            - 1
        )
        result["edges"] = [
            dict(
                source=int(sources[i]),
                target=int(target),
                weight=float(weights[offsets[i]]),
                source_xyz=self.graph.position[sources[i]].tolist(),
                target_xyz=self.graph.position[target].tolist(),
                source_spikes=int(spikes[i]),
                release=float(releases[i]),
                current=float(currents[i]),
            )
            for i, target in zip(eligible, targets)
        ]
        result["sampled_count"] = len(eligible)
        return result

    @torch.no_grad()
    def step(
        self,
        dt,
        turn=0.0,
        bearing=None,
        strength=0.0,
        sensory=(0.0, 0.0, 0.0),
        legs=None,
    ):
        start = time.perf_counter()
        self.shift(turn)
        if bearing is not None and strength > 0:
            epg = self.graph.epg
            cue = torch.exp(
                3.2 * ((self.graph.phase - math.radians(bearing)).cos() - 1)
            )
            old = self.rates[epg]
            self.rates[epg] = old + (1 - old) * cue * min(1.0, strength)
        from cardinal_brain import AffectCircuit

        injury = self.body_inputs.get("injury", {})
        emotion = self.body_inputs.get("affect", {})
        channels = dict(
            vision=sensory[0],
            hearing=sensory[1],
            touch=sensory[2],
            stride=float(legs[2]) if legs is not None else 0.0,
            fast_injury=injury.get("fast", 0.0),
            soreness=injury.get("soreness", 0.0),
        )
        for name, rest in zip(AffectCircuit.names, AffectCircuit.resting):
            channels[name] = emotion.get(name, rest) - rest
        channels.update(
            zip(
                ("reward", "loss", "aversion"),
                self.body_inputs.get("appraisal", (0.0, 0.0, 0.0)),
            )
        )
        channels["reward"] = max(
            channels["reward"], self.body_inputs.get("meal_relief", 0.0)
        )
        # Measured cortical density patterns modulate regional gain. The allocation
        # of a game signal to a receptor family and its amplitude are engineered.
        reward = channels["reward"]
        pain = channels["fast_injury"] + channels["soreness"]
        vigilance = max(0.0, channels["startle"]) + max(0.0, channels["curiosity"])
        families = {
            "reward": reward,
            "injury": pain,
            "vigilance": vigilance,
            "affect": reward - channels["loss"],
        }

        def family(name):
            if name.startswith("5HT"):
                return "affect"
            if name in ("D1", "D2", "DAT"):
                return "reward"
            if name in ("MOR", "CB1"):
                return "injury"
            return "vigilance"

        molecular = self.rates.new_tensor(
            [families[family(name)] for name in self.graph.receptor_names]
        )
        self.molecular_gain = 1 + 0.08 * torch.tanh(
            self.graph.receptors @ molecular / 5.0
        )
        drive = torch.zeros_like(self.rates)
        if self.direct_imagery:
            needs = (
                self.open_imagination.info.get("felt_needs", {})
                if hasattr(self.open_imagination, "info")
                else {}
            )
            if needs:
                desire = needs.get("sexual_desire", 0.0)
                thirst = needs.get("thirst", 0.0)
                drive[self.graph.fly_count + torch.as_tensor(self.insula)] += (
                    0.45 * max(thirst, desire)
                )
                for indices in self.graph.inputs["reward"]:
                    drive[indices] += 0.30 * desire
                for indices in self.graph.inputs["curiosity"]:
                    drive[indices] += 0.23 * thirst
        for name, value in channels.items():
            if value:
                fly, human = self.graph.inputs[name]
                drive[fly] += float(value) * 0.72
                drive[human] += float(value) * 0.70
        if legs is not None:
            feedback = legs[:2] * 0.4 + legs[2] * 0.25 + legs[3] * 0.28
            drive[self.graph.fly_count + torch.tensor(self.somatosensory)] += feedback
        if not self.direct_imagery:
            self.visual.stimulate(drive)
        seconds = min(max(dt, 0.0), 5.0)
        # During imagery let the recurrent synapses follow the existing snnTorch
        # clock. Each substep spends actual elapsed game time and sees fresh spikes.
        # Return to the normal recurrence interval as soon as the exposure finishes.
        pending = self.open_imagination.pending_updates() if self.direct_imagery else 0
        fast_seconds = min(seconds, pending * self.spiking.microstep)
        if fast_seconds:
            count = max(1, math.ceil(fast_seconds / self.spiking.microstep - 1.0e-7))
            for _ in range(count):
                self.advance(drive, fast_seconds / count)
        remaining = seconds - fast_seconds
        if remaining > 1.0e-8 or not fast_seconds:
            count = max(1, math.ceil(remaining / 0.20 - 1.0e-7))
            for _ in range(count):
                self.advance(drive, remaining / count)
        self.last_channels = channels
        self.update_regulation(seconds)
        self.last_ms = (time.perf_counter() - start) * 1000
        return self.readout()

    def update_regulation(self, dt, *, reply_probes=False):
        from cardinal_regulation import regulate

        # Read postsynaptic population activity. Spike transmission is already in
        # these rates after each recurrent step. Direct afferents retain their onset.
        release = self.rates
        from cardinal_human_circuit import CHANNELS

        for name in (
            "fast_injury",
            "soreness",
            "warmth",
            "unease",
            "curiosity",
            "startle",
            "reward",
            "loss",
            "aversion",
        ):
            fly, human = self.graph.inputs[name]
            self.pathways[name] = dict(
                input=round(self.last_channels.get(name, 0.0), 5),
                fly=round(float(release[fly].mean()), 5),
                human=round(float(release[human].mean()), 5),
                h01=round(float(self.h01.output[CHANNELS.index(name)]), 6),
            )
        # Common tonic firing is not a preference. Relative recruitment across
        # cortical populations modulates how strongly the current state reaches speech.
        affective = self.h01.output[CHANNELS.index("fast_injury") :]
        salience = round(math.tanh(3.0 * float(affective.max() - affective.min())), 6)

        def readout(pathways, gain):
            emotions, control = regulate(pathways, self.happiness)
            next_happiness = torch.lerp(
                self.happiness,
                self.happiness.new_tensor(emotions["joy"]),
                -math.expm1(-dt / 22.0),
            )
            emotions["happiness"] = control["happiness"] = round(
                float(next_happiness), 5
            )
            control["cortical_salience"] = gain
            return emotions, control, next_happiness

        alternatives = {}
        if reply_probes:
            # All three readouts observe the same recurrent state and incoming happiness.
            # Remove only the specified side's current readout, including H01's speech gain.
            for key, fields, gain in (
                ("without_fly", ("fly",), salience),
                ("without_human", ("human", "h01"), 0.0),
            ):
                pathways = {
                    name: {**values, **dict.fromkeys(fields, 0.0)}
                    for name, values in self.pathways.items()
                }
                alternatives[key] = readout(pathways, gain)[1]
        self.emotions, self.regulation, next_happiness = readout(
            self.pathways, salience
        )
        self.happiness.copy_(next_happiness)
        return alternatives

    def readout(self):
        epg = self.rates[self.graph.epg]
        cx, cy = (self.graph.axes @ epg).tolist()
        confidence = min(
            1.0,
            float(epg.max())
            * math.hypot(cx, cy)
            / max(1.0e-8, float(epg.sum()))
            * 1.65,
        )
        bearing = math.degrees(math.atan2(cy, cx)) if confidence >= 0.018 else None
        att = float(self.human_rates[self.attention].mean())
        motor = float(self.human_rates[self.motor].mean())
        insula = float(self.human_rates[self.insula].mean())
        return dict(
            language_counts=dict(self.language_counts),
            last_language=dict(self.last_language),
            last_heard=dict(self.last_heard),
            spiking=self.spiking.report(),
            human_microcircuit=self.h01.report(),
            learned_affordances=len(self.motor_experience.counts),
            imagination=dict(self.imagination.report),
            visual_imagination=dict(self.visual.report),
            activity_desires=list(self.visual.desires),
            activity_proposals=list(self.activity_proposals),
            motor_output=self.motor_output,
            voluntary_imagery=dict(
                adult_attraction=self.visual.private_choices.get(
                    "adult attraction", {}
                ).get("count", 0),
                total=sum(
                    v.get("count", 0) for v in self.visual.private_choices.values()
                ),
            ),
            open_imagination=self.open_imagination.snapshot()
            if self.open_imagination
            else {},
            fly_cells=self.graph.fly_count,
            human_regions=len(self.graph.labels),
            cortical_regions=68,
            subcortical_regions=14,
            atlas=self.graph.meta["version"],
            steps=self.steps,
            recurrence_backend=self.graph.recurrence_backend,
            update_ms=round(self.last_ms, 2),
            pathways=dict(self.pathways),
            emotions=dict(self.emotions),
            regulation=dict(self.regulation),
            bearing_degrees=round(bearing, 2) if bearing is not None else None,
            directional_confidence=round(confidence, 5),
            parietal=round(att, 5),
            precentral=round(motor, 5),
            insula=round(insula, 5),
            course_bias=round(
                max(-45.0, min(45.0, bearing or 0.0)) * confidence * 0.72, 3
            ),
            gaze_gain=round(min(0.25, att * 1.8), 4),
        )

    @property
    def direct_imagery(self):
        return getattr(self.open_imagination, "direct_activity", False)

    def frame(self, session, frame):
        self.body_inputs = {
            **frame.get("interoception", {}),
            "meal_relief": frame.get("meal_relief", 0.0),
        }
        food = self.imagination.food.forecast(frame)
        if self.direct_imagery:
            scan = self.visual.scan if self.visual.scan_session == session else None
            if frame.get("world_id"):
                self.open_imagination.prepare(
                    session, frame["tick"], scan, world_id=frame["world_id"]
                )
            else:
                self.open_imagination.prepare(session, frame["tick"], scan)
        else:
            self.visual.prepare(
                session,
                frame,
                food,
                self.rates,
                self.spiking.trace,
                self.regulation,
                self.emotions,
            )
        result = super().frame(session, frame)
        if self.direct_imagery:
            self.visual.update_desires(
                session,
                frame,
                self.regulation,
                self.emotions,
                self.open_imagination
                if hasattr(self.open_imagination, "rank_activities")
                else None,
            )
            self.visual.session = session
            result["activity_desires"] = list(self.visual.desires)
        else:
            self.visual.observe(self.rates, self.spiking.trace, frame["tick"])
        self.imagination.report["food"] = food
        result["imagination"] = dict(self.imagination.report)
        result["visual_imagination"] = dict(self.visual.report)
        if self.open_imagination:
            if not self.direct_imagery:
                self.open_imagination.frame(
                    session, frame["tick"], self.visual.report, self.emotions, frame
                )
            result["open_imagination"] = self.open_imagination.snapshot()
        return result
