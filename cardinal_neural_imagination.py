"""Denoising steps are integrated into the resident's own optic cells, with replayable synaptic input."""

import hashlib
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F

from cardinal_denoising import (
    CHANNELS,
    CHECKPOINT,
    CORTEX,
    LATENT,
    ROOM_CHECKPOINT,
    SIDE,
    SIGMAS,
    VisualNeurons,
    compact_rates,
    language_signal,
    unpack_rates,
)
from cardinal_next_view import ProspectiveEye
from cardinal_scene_attention import SceneAttention
from cardinal_visual_circuit import pixels, png_bytes


def recurrent_input(graph, ids):
    indices = ids.flatten()
    start = graph.crow[indices].long()
    count = graph.crow[indices + 1].long() - start
    ptr = F.pad(count.cumsum(0), (1, 0))
    edges = torch.arange(int(ptr[-1])) + (start - ptr[:-1]).repeat_interleave(count)
    nodes, col = torch.unique(graph.columns[edges].long(), return_inverse=True)
    return nodes, torch.sparse_csr_tensor(
        ptr.int(), col.int(), graph.weights[edges], size=(len(indices), len(nodes))
    )


def frame(model, state):
    return (
        model.code.decode(unpack_rates(state[:LATENT])[None])[0]
        .permute(1, 2, 0)
        .contiguous()
        .numpy()
        .copy()
    )


@torch.inference_mode()
def neural_update(
    model, prior, noise, optical, external, cortical, sigmas, index, guidance
):
    if index == 0:
        # Each scene starts with independent thermal noise plus the resident's pre-existing state.
        z = noise * sigmas[0] + 0.15 * unpack_rates(prior[:LATENT]).tanh()
        if optical is not None:
            z = z + optical
    else:
        z = unpack_rates(prior[:LATENT])
    sigma = z.new_tensor([sigmas[index]])
    z, h = model.advance(
        z[None],
        sigma,
        sigmas[index + 1],
        cortical[None],
        external[None],
        guidance=guidance,
    )
    return compact_rates(torch.cat((z[0], h[0, LATENT:])))


@torch.inference_mode()
def replay(data):
    """No terminal rates, pixels, postsynaptic sums, class identifiers or file-system checkpoint required."""

    def tensor(key):
        return torch.from_numpy(np.array(data[key], copy=True))

    params = {k[2:]: tensor(k) for k in data if k.startswith("p_")}
    model = VisualNeurons(params["contacts"]).eval()
    model.load_state_dict(params)
    state = tensor("initial_local")
    released = tensor("released_activity")
    edges = torch.sparse_csr_tensor(
        tensor("edge_indptr"),
        tensor("edge_pre"),
        tensor("edge_weight"),
        size=(state.numel(), released.shape[1]),
    )
    jumps = tensor("phasic_input")
    drive = tensor("sensory_drive")
    cortex = tensor("cortical_release")
    optical = tensor("optical_cue") if np.size(data["optical_cue"]) else None
    noise = tensor("initial_noise")
    sigmas = data["sigmas"].tolist()
    guidance = float(data["guidance"])
    result = []
    for i, release in enumerate(released):
        ext = (torch.mv(edges, release).reshape_as(state) + drive[i]).tanh()
        state = neural_update(
            model, state + jumps[i], noise, optical, ext, cortex[i], sigmas, i, guidance
        )
        result.append(frame(model, state))
    return np.stack(result)


class NeuralImagination:
    direct_activity = True

    def __init__(self, graph, reserved=None, saved=None, *, checkpoint=CHECKPOINT):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["schema"] != 2 or data["atlas_version"] != graph.meta["version"]:
            raise ValueError("Visual synapses were fitted to a different atlas")
        self.ids, self.cortex = data["ids"], data["cortex"]
        if (
            reserved is not None
            and torch.isin(self.ids.flatten(), reserved.indices).any()
        ):
            raise ValueError("Visual registration overlaps another instrument")
        self.model = VisualNeurons(data["model"]["contacts"]).eval()
        self.model.load_state_dict(data["model"])
        from cardinal_optic_recognition import load_observer

        self.read_image = load_observer(checkpoint.parent / "optic-observer.pt")
        parcels = torch.tensor(
            [
                graph.fly_count + i
                for i, (_, name) in enumerate(graph.labels)
                if name.startswith(
                    (
                        "S1000 Default",
                        "S1000 Cont",
                        "S1000 SalVentAttn",
                        "S1000 DorsAttn",
                        "S1000 Temp",
                        "S1000 Limbic",
                    )
                )
            ]
        )
        excluded = (
            torch.cat((self.cortex, reserved.indices))
            if reserved is not None
            else self.cortex
        )
        parcels = parcels[~torch.isin(parcels, excluded)]
        width = min(192, len(parcels) // 2)
        if width < 64:
            raise ValueError(
                "Too few distinct association parcels for semantic working memory"
            )
        self.working_cells = parcels[
            torch.linspace(0, len(parcels) - 1, 2 * width).long()
        ].reshape(width, 2)
        from cardinal_felt_needs import working_basis

        self.working_basis = working_basis(width)
        self.attention = SceneAttention(self.working_pattern)
        from cardinal_desire import ACTIVITIES

        self.concepts = tuple(
            dict.fromkeys(
                (*ACTIVITIES, *(self.read_image[1] if self.read_image else ()))
            )
        )
        self.induced = data["individual_edges"]
        self.partners, self.edges = recurrent_input(graph, self.ids)
        self.condition = threading.Condition()
        self.thought_memory = {}
        self.serial = time.time_ns() // 1_000_000
        self.tick = 0
        self.session = None
        self.body_absent = False
        self.closed = False
        self.pending = None
        self.manual = False
        self.eye = None
        self.eye_stamp = None
        self.native_eye_sample = None
        self.unread = False
        self.pinned = None
        self.restore_focus = None
        self.world_id = None
        self.forecast = ProspectiveEye(ROOM_CHECKPOINT)
        self.next_auto = 0.0
        self.own_thought = None
        self.restore_thought = None
        self.generator = torch.Generator()
        self.generator.seed()
        self.sensory = None
        self.restore(saved)
        self.clear()
        self.worker = threading.Thread(
            target=self.encode, name="Cardinal cortical cue", daemon=True
        )
        self.worker.start()

    def clear(self):
        if self.sensory:
            self.sensory.reset()
        self.retry_at = None
        self.attention.clear()
        self.info = {}
        self.history = []
        self.ticks = []
        self.recordings = []
        self.signal = self.png = self.spike_image = self.replayed = None
        self.mode = "perception"
        self.cue = None
        self.optical = None
        self.last_state = None
        self.working_input = self.working_before = self.working_read = None
        self.step = 0
        self.inputs = None

    def save(self):
        with self.condition:
            own = (
                dict(world_id=self.world_id, subject=self.own_thought[1])
                if self.own_thought and self.world_id
                else self.restore_thought
            )
            return dict(
                version=2,
                rng=self.generator.get_state().clone(),
                controller_focus=self.pinned or self.restore_focus,
                own_thought=own,
            )

    def restore(self, saved):
        if saved and saved.get("version") == 2 and "rng" in saved:
            self.generator.set_state(saved["rng"])
            self.restore_focus = saved.get("controller_focus")
            self.restore_thought = saved.get("own_thought")

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.sensory:
            self.sensory.close()

    def enable_visual_input(self, graph, reserved=None, *, awaiting_speech=None):
        from cardinal_visual_input import VisualInput

        excluded = [
            self.ids.flatten(),
            self.cortex,
            self.working_cells.flatten(),
            graph.epg,
        ]
        if reserved is not None:
            excluded.append(reserved.indices)
        self.sensory = VisualInput(
            graph, torch.cat(excluded), awaiting_speech=awaiting_speech
        )

    def submit_eye(self, session, tick, rgb, meta):
        with self.condition:
            if self.sensory:
                self.sensory.eye_frame = (session, tick, rgb, meta)

    def begin(self, subject, origin, session, mode):
        self.clear()
        self.serial += 1
        self.session = session
        self.started_at = time.perf_counter()
        self.mode = mode
        self.sigmas = SIGMAS[4:] if mode == "recall" else SIGMAS
        self.guidance = 2.3 if mode == "cue" else 1.0
        self.noise = torch.randn((LATENT, SIDE, SIDE), generator=self.generator)
        self.next_auto = time.monotonic() + 65.0
        self.info = dict(
            id=self.serial,
            subject=subject,
            origin=origin,
            mode=mode,
            engine="optic-denoising-v2",
            status="Associating the cue"
            if mode == "cue"
            else "Evolving in visual neurons",
            width=32,
            height=32,
            signal_cells=self.ids.numel(),
            fly_cells=self.ids.numel(),
            human_parcels=CORTEX,
            total_updates=len(self.sigmas) - 1,
            measured_updates=0,
            working_memory_parcels=self.working_cells.numel(),
            free_updates=0,
            cue_updates=0,
            eye_updates=0,
            signal_tick=self.tick,
            measured_optic_connections=self.induced,
        )

    def request(self, subject, origin, session, emotions=None, *, manual=True):
        with self.condition:
            controller = manual and origin == "controller suggestion"
            if self.pinned and self.pinned["session"] == session and not controller:
                return
            if (
                controller
                and self.pinned
                and self.pinned.get("session") == session
                and self.pinned.get("subject") == subject
                and self.info.get("status") != "Unavailable"
                and self.info.get("sensory_status") != "Unavailable"
            ):
                return dict(self.info)
            if not manual and (
                self.manual
                or self.mode != "perception"
                or self.pending
                or self.info.get("sensory_status") == "Generating input"
            ):
                return
            self.pinned = (
                dict(
                    session=session,
                    subject=subject,
                    world_id=self.world_id,
                    resident_scope=self.body_absent,
                )
                if controller
                else None
            )
            self.restore_focus = None
            return self.begin_cue(subject, origin, session, manual, controller)

    def begin_cue(self, subject, origin, session, manual, controller):
        self.begin(subject, origin, session, "cue")
        self.manual = manual
        self.info.update(manual=manual, controller_focus=controller)
        if self.sensory:
            self.info.update(
                sensory_status="Reading working memory", sensory_source="local SD-Turbo"
            )
        self.pending = (self.serial, subject)
        self.condition.notify_all()
        return dict(self.info)

    def intention(self, subject, session):
        """Keep the latest self-chosen thought even while an exposure is in flight."""
        if not isinstance(subject, str) or not subject.strip():
            return
        with self.condition:
            if self.session is not None and self.session != session:
                return
            self.own_thought = (session, subject.strip())
            return self.picture_own_thought(session)

    def picture_own_thought(self, session):
        if (
            not self.own_thought
            or self.own_thought[0] != session
            or self.pinned
            or self.manual
        ):
            return
        subject = self.own_thought[1]
        if (
            self.info.get("origin") == "resident's chosen imagery"
            and self.info.get("subject") == subject
        ):
            return self.info
        # A committed thought takes precedence over an older self-generated episode.
        # The serial invalidates late generator results from the previous thought.
        return self.begin_cue(
            subject, "resident's chosen imagery", session, False, False
        )

    def generate_stimulus(self, subject):
        self.info.update(
            sensory_status="Generating input",
            sensory_source="local SD-Turbo",
            stimulus_subject=subject,
        )
        self.sensory.request(
            self.serial,
            subject,
            int(torch.randint(2**30, (1,), generator=self.generator)),
        )

    def working_pattern(self, words):
        return (words @ self.working_basis * 12).tanh()

    def encode(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closed)
                if self.closed:
                    return
                job, subject = self.pending
                self.pending = None
            try:
                with torch.inference_mode():
                    words = language_signal(subject)[None]
                    cue = self.model.association(words)[0]
                    working = self.working_pattern(words)[0]
                with self.condition:
                    if self.serial == job:
                        key = F.normalize(working - working.mean(), dim=0)
                        self.thought_memory.pop(subject, None)
                        self.thought_memory[subject] = key
                        if len(self.thought_memory) > 32:
                            self.thought_memory.pop(next(iter(self.thought_memory)))
                        self.cue = cue
                        self.info["status"] = "Evolving in visual neurons"
                        self.working_input = working
            except Exception as exc:
                with self.condition:
                    if self.serial == job:
                        self.mode = "perception"
                        self.info.update(status="Unavailable", error=str(exc))

    def resume(self):
        with self.condition:
            self.serial += 1
            self.manual = False
            self.pending = None
            self.pinned = self.restore_focus = None
            self.clear()
            self.next_auto = time.monotonic() + 1.0

    def interrupt_episode(self, error):
        """Discard an incomplete neural exposure and its asynchronous results."""
        with self.condition:
            old = self.info
            failures = old.get("failed_attempts", 0) + 1
            self.serial += 1
            self.pending = None
            self.clear()
            mode = old.get("mode", "autonomous")
            self.info = dict(
                id=self.serial,
                subject=old.get("subject"),
                origin=old.get("origin"),
                mode=mode,
                status="Unavailable",
                error=str(error)[:240],
                failed_attempts=failures,
                manual=self.manual,
                controller_focus=bool(self.pinned),
            )
            # A camera recall can only be repeated from a fresh body exposure.
            if mode != "recall":
                self.retry_at = time.monotonic() + min(60.0, 2 ** min(failures - 1, 6))
            self.condition.notify_all()

    def retry_interrupted_episode(self):
        if self.retry_at is None:
            return False
        if time.monotonic() < self.retry_at:
            return True
        old = self.info
        if old["mode"] == "cue" and old["subject"]:
            self.begin_cue(
                old["subject"],
                old["origin"],
                self.session,
                self.manual,
                bool(self.pinned),
            )
        else:
            self.begin(
                "Uncued visual activity",
                "resident's uncued circuit activity",
                self.session,
                "autonomous",
            )
        self.info["failed_attempts"] = old["failed_attempts"]
        return False

    def daydream(
        self,
        session,
        emotions=None,
        body=None,
        origin="resident's uncued circuit activity",
    ):
        with self.condition:
            if self.picture_own_thought(session):
                return
            pending = self.sensory and self.info.get("sensory_status") in (
                "Generating input",
                "Retrying visual input",
            )
            if not self.manual and self.mode == "perception" and not pending:
                self.begin("Uncued visual activity", origin, session, "autonomous")

    def receive(self, session, scan):
        stamp = (session, scan["tick"])
        if self.eye_stamp == stamp:
            return
        rgb = torch.frombuffer(bytearray(scan["rgb"]), dtype=torch.uint8).reshape(
            16, 24, 3
        )
        native = F.interpolate(
            rgb.permute(2, 0, 1)[None].float() / 255,
            (32, 32),
            mode="bilinear",
            align_corners=False,
        )
        self.eye = self.model.code.encode(native)[0].detach()
        self.eye_stamp = stamp
        self.unread = True

    def recall_view(self, session, tick, scan=None):
        with self.condition:
            if (
                self.native_eye_sample
                and self.native_eye_sample[0] == session
                and 0 <= tick - self.native_eye_sample[1]["tick"] <= 60
            ):
                scan = self.native_eye_sample[1]
            if scan and 0 <= tick - scan["tick"] <= 60:
                self.receive(session, scan)
            if (
                not self.eye_stamp
                or self.eye_stamp[0] != session
                or not 0 <= tick - self.eye_stamp[1] <= 60
            ):
                raise ValueError("Waiting for a fresh resident-eye scan.")
            self.begin(
                "Remembered view",
                "controller requested visual recall",
                session,
                "recall",
            )
            self.pinned = self.restore_focus = None
            self.optical = self.eye.clone()
            self.manual = True
            self.pending = None
            self.info["manual"] = True
            self.info["eye_tick"] = self.eye_stamp[1]
            if (
                self.sensory
                and (saved := self.sensory.outputs.get("eye"))
                and saved[3].get("session") == session
                and 0 <= tick - saved[0] <= 60
            ):
                from cardinal_retinocortical import decode

                self.sensory.stimulus = (self.serial, decode(saved[1]))
                self.info.update(
                    sensory_status="Recalling measured eye activity",
                    sensory_source="recorded eye population",
                )
            return dict(self.info)

    @torch.inference_mode()
    def prepare(self, session, tick, scan, *, world_id=None):
        with self.condition:
            if self.body_absent and self.pinned and self.pinned.get("resident_scope"):
                # Reattach an available body to the resident's ongoing controller
                # episode. A late image still belongs to the same measured exposure.
                if self.session != session:
                    self.own_thought = None
                self.session = session
                self.pinned.update(session=session, world_id=world_id)
            self.body_absent = False
            if self.session is not None and self.session != session:
                saved = self.pinned or self.restore_focus
                self.resume()
                self.own_thought = None
                self.eye = self.eye_stamp = self.native_eye_sample = None
                self.unread = False
                if self.sensory:
                    self.sensory.clear_eye()
                if saved and (
                    saved.get("resident_scope")
                    or world_id
                    and saved.get("world_id") == world_id
                ):
                    self.restore_focus = saved
            self.world_id = world_id
            self.session, self.tick = session, tick
            if self.restore_thought and world_id:
                saved, self.restore_thought = self.restore_thought, None
                if saved.get("world_id") == world_id and saved.get("subject"):
                    self.own_thought = (session, saved["subject"])
            if self.restore_focus:
                saved, self.restore_focus = self.restore_focus, None
                if saved.get("subject") and (
                    saved.get("resident_scope")
                    or saved.get("session") == session
                    or world_id
                    and saved.get("world_id") == world_id
                ):
                    self.request(saved["subject"], "controller suggestion", session)
                    if saved.get("resident_scope"):
                        self.pinned["resident_scope"] = True
                    if saved.get("drink_receipt"):
                        self.pinned["drink_receipt"] = saved["drink_receipt"]
            if self.retry_interrupted_episode():
                return
            if (
                self.native_eye_sample
                and self.native_eye_sample[0] == session
                and 0 <= tick - self.native_eye_sample[1]["tick"] <= 60
            ):
                scan = self.native_eye_sample[1]
            if scan and 0 <= tick - scan["tick"] <= 60:
                self.forecast.receive(session, scan)
                if self.mode == "perception":
                    self.receive(session, scan)
            if self.mode == "perception" and not self.manual:
                if self.own_thought:
                    self.picture_own_thought(session)
                elif time.monotonic() >= self.next_auto and (self.sensory or scan):
                    self.daydream(session)

    def prepare_internal(self, step):
        """Advance mental time without importing a body frame, even from the previous session."""
        with self.condition:
            if not self.body_absent:
                self.eye = self.eye_stamp = self.native_eye_sample = None
                self.unread = False
                if self.sensory:
                    self.sensory.clear_eye()
                self.body_absent = True
            if self.session is None:
                saved = self.restore_focus or self.restore_thought or {}
                self.session = saved.get("session") or "resident"
                self.world_id = saved.get("world_id")
                if (
                    self.restore_thought
                    and self.restore_thought.get("world_id") == self.world_id
                ):
                    self.own_thought = (self.session, self.restore_thought["subject"])
                    self.restore_thought = None
                if self.restore_focus:
                    saved = self.restore_focus
                    self.request(
                        saved["subject"], "controller suggestion", self.session
                    )
                    self.pinned["resident_scope"] = saved.get("resident_scope", False)
                    if saved.get("drink_receipt"):
                        self.pinned["drink_receipt"] = saved["drink_receipt"]
            self.tick = step
            if self.retry_interrupted_episode():
                return
            if self.mode == "perception" and not self.manual:
                if self.own_thought:
                    self.picture_own_thought(self.session)
                elif time.monotonic() >= self.next_auto:
                    self.daydream(self.session)

    def internal_step_needed(self):
        with self.condition:
            if self.pending_updates():
                return True
            if self.sensory:
                with self.sensory.condition:
                    return self.sensory.stimulus is not None or bool(
                        self.sensory.error
                        and self.sensory.error != self.info.get("sensory_error")
                    )
            return False

    def pending_updates(self):
        with self.condition:
            if self.mode == "perception" or (
                self.mode == "cue" and self.step == 0 and self.cue is None
            ):
                return 0
            return len(self.sigmas) - 1 - self.step

    def inject(self, target, rates, spikes, seconds):
        with self.condition:
            self.integrated = (self.serial, self.step) if seconds > 0 else None
            if (
                self.integrated
                and self.mode == "cue"
                and self.step == 0
                and self.cue is not None
            ):
                # One afferent input to association cells. Downstream visual neurons read only their firing state.
                background = (2 * rates[self.cortex] - 1).clamp(-1, 1)
                rates[self.cortex] = compact_rates(0.97 * self.cue + 0.03 * background)
                if self.working_input is not None:
                    self.working_before = rates[self.working_cells]
                    pulse = torch.stack(
                        (
                            self.working_input.clamp_min(0),
                            (-self.working_input).clamp_min(0),
                        ),
                        1,
                    )
                    rates[self.working_cells] = (
                        self.working_before + 0.18 * (1 - self.working_before) * pulse
                    )
                    self.working_input = None
            if (
                self.mode == "perception"
                and self.unread
                and seconds > 0
                and self.eye is not None
            ):
                target[self.ids[:LATENT]] = compact_rates(self.eye)
                self.unread = False

    def measure_currents(self, rates, target, synaptic, drive, transmission, gain):
        with self.condition:
            self.inputs = None
            if (
                self.mode == "perception"
                or self.integrated != (self.serial, self.step)
                or (self.mode == "cue" and self.step == 0 and self.cue is None)
            ):
                return
            if self.step == 0 and self.working_before is not None:
                measured = (rates[self.working_cells] - self.working_before) / (
                    0.18 * (1 - self.working_before)
                ).clamp_min(1.0e-6)
                self.working_read = measured[:, 0] - measured[:, 1]
                self.working_before = None
            self.inputs = (
                rates[self.ids],
                rates[self.cortex],
                target[self.cortex],
                drive[self.ids],
                transmission[self.partners],
            )

    def record_impulse(self, indices, delta, source):
        # Pre-update rates below include every intervening write; subtract the last observed state for exact replay.
        pass

    @torch.inference_mode()
    def observe(self, rates, spikes, human_gain):
        self.observe_intrinsic(rates, spikes, human_gain)
        if self.sensory:
            self.observe_sensory(rates)

    def observe_intrinsic(self, rates, spikes, human_gain):
        with self.condition:
            if (
                self.inputs is None
                or self.mode == "perception"
                or self.integrated != (self.serial, self.step)
            ):
                return
            prior, association, cortical_current, drive, released = self.inputs
            self.inputs = None
            i = self.step
            if i == 0:
                self.initial = prior.clone()
                cortical = (
                    unpack_rates(association).clamp(-2, 2)
                    if self.mode == "cue"
                    else (2 * association - 1).tanh()
                )
            else:
                cortical = (
                    0.965 * unpack_rates(association).clamp(-2, 2)
                    + 0.035 * (2 * cortical_current - 1)
                ).clamp(-2, 2)
            rates[self.cortex] = compact_rates(cortical)
            if i == 0 and self.mode == "cue" and self.working_read is not None:
                self.attention.thought(self.serial, self.working_read, self.concepts)
                # Content-addressed recall can fail even when a suggestion was received.
                # An imagined view has no access to this bank.
                if self.thought_memory:
                    names = list(self.thought_memory)
                    similarities = (
                        torch.stack(list(self.thought_memory.values()))
                        @ self.attention.cortex
                    )
                    values, indices = similarities.topk(min(2, len(names)))
                    if values[0] > 0.80 and (
                        len(values) == 1 or values[0] - values[1] > 0.005
                    ):
                        self.attention.receipts["thought"].update(
                            recalled=names[int(indices[0])],
                            recall_similarity=round(float(values[0]), 4),
                        )
                if self.sensory and (
                    recalled := self.attention.receipts.get("thought", {}).get(
                        "recalled"
                    )
                ):
                    self.generate_stimulus(recalled)
                if (
                    self.pinned
                    and self.attention.receipts.get("thought", {}).get("recalled")
                    == self.pinned["subject"]
                ):
                    from cardinal_felt_needs import decode_needs

                    drives = decode_needs(
                        self.attention.cortex, self.attention.cortical_reliability
                    )
                    if drives:
                        if self.pinned.get("drink_receipt"):
                            drives["thirst"] = 0.0
                        self.info["felt_needs"] = drives
                        self.info["drink_receipt"] = self.pinned.get("drink_receipt")
                self.condition.notify_all()
                if (
                    self.sensory
                    and self.info.get("sensory_status") == "Reading working memory"
                ):
                    self.info.update(
                        sensory_status="Unavailable",
                        sensory_error="The cue could not be recalled from this cortical exposure.",
                    )
            ext = (torch.mv(self.edges, released).reshape_as(prior) + drive).tanh()
            new = neural_update(
                self.model,
                prior,
                self.noise,
                self.optical,
                ext,
                cortical,
                self.sigmas,
                i,
                self.guidance,
            )
            jump = (prior - self.last_state) if i else torch.zeros_like(prior)
            rates[self.ids] = new
            self.last_state = new
            self.recordings.append((released, drive, cortical, jump))
            self.step += 1
            if i == 0:
                self.cue = None
                self.optical_record = self.optical
                self.optical = None
            actual = frame(self.model, rates[self.ids])
            self.history.append(actual)
            self.ticks.append(self.tick)
            self.png = png_bytes(pixels(actual))
            pulse = int(self.mode != "autonomous")
            self.info.update(
                signal_tick=self.tick,
                image_step=self.step,
                measured_updates=self.step,
                free_updates=self.step - pulse,
                cue_updates=int(self.mode == "cue"),
                eye_updates=int(self.mode == "recall"),
            )
            if self.step == len(self.sigmas) - 1:
                self.spike_image = frame(self.model, spikes[self.ids].clamp(0.08, 0.92))
                self.signal = self.packet(rates, spikes)
                from cardinal_optic_recognition import describe

                interpretation = describe(
                    actual, self.read_image, include_distribution=True
                )
                distribution = interpretation.pop("distribution", None)
                if not self.info.get("sensory_status"):
                    self.attention.image(
                        self.serial,
                        distribution,
                        self.read_image[1] if self.read_image else (),
                        self.concepts,
                    )
                    if "image" in self.attention.receipts:
                        self.attention.receipts["image"]["description"] = (
                            interpretation["description"]
                        )
                    self.info.update(
                        description=interpretation["description"],
                        visual_readback=interpretation,
                    )
                    if self.sensory and self.mode == "autonomous":
                        # Without a verbal plan the stimulus follows the independently decoded
                        # intrinsic image. No camera pixels or prepared image enter this path.
                        nearest = interpretation.get("nearest", [])
                        subject = (
                            nearest[0]["subject"]
                            if nearest
                            else interpretation["description"]
                        )
                        self.info["subject"] = subject
                        self.generate_stimulus(subject)
                self.info.update(
                    status="Ready",
                    ready_ms=round((time.perf_counter() - self.started_at) * 1000, 1),
                    intrinsic_readback=interpretation,
                    completed_tick=self.tick,
                    image_sha256=hashlib.sha256(self.png).hexdigest(),
                    anatomical_connections=self.edges.values().numel(),
                    presynaptic_partners=len(self.partners),
                )
                self.mode = "perception"

    def packet(self, rates, spikes):
        release, drive, cortical, jumps = (
            torch.stack(x).numpy() for x in zip(*self.recordings)
        )
        return dict(
            schema=np.int32(2),
            working_parcels=self.working_cells.numpy(),
            measured_working_pattern=self.working_read.numpy()
            if self.working_read is not None
            else np.empty(0, np.float32),
            sigmas=np.asarray(self.sigmas),
            guidance=np.float64(self.guidance),
            initial_local=self.initial.numpy(),
            initial_noise=self.noise.numpy(),
            optical_cue=self.optical_record.numpy()
            if self.optical_record is not None
            else np.empty(0, np.float32),
            phasic_input=jumps,
            cortical_release=cortical,
            sensory_drive=drive,
            released_activity=release,
            edge_indptr=self.edges.crow_indices().numpy(),
            edge_pre=self.edges.col_indices().numpy(),
            edge_weight=self.edges.values().numpy(),
            presynaptic_nodes=self.partners.numpy(),
            optic_indices=self.ids.numpy(),
            cortical_indices=self.cortex.numpy(),
            rates=rates.numpy().copy(),
            spike_trace=spikes.numpy().copy(),
            frames=np.stack(self.history),
            ticks=np.array(self.ticks),
            **{"p_" + k: v.numpy() for k, v in self.model.state_dict().items()},
        )

    def snapshot(self):
        with self.condition:
            eye = self.sensory.outputs.get("eye") if self.sensory else None
            fresh = (
                eye
                and eye[3].get("session") == self.session
                and 0 <= self.tick - eye[0] <= 60
            )
            return dict(
                self.info,
                next_view=self.forecast.last,
                scene_attention=self.attention.report(),
                resident_eye=eye[3] if fresh else None,
            )

    def await_focus(self, episode, timeout=0.9):
        with self.condition:
            self.condition.wait_for(
                lambda: (
                    self.serial != episode
                    or self.closed
                    or "thought" in self.attention.receipts
                ),
                timeout,
            )
            return self.snapshot() if self.serial == episode else None

    def satisfy_thirst(self, episode, receipt):
        with self.condition:
            if (
                self.serial != episode
                or not self.pinned
                or self.pinned.get("drink_receipt")
            ):
                return
            self.pinned["drink_receipt"] = dict(receipt)
            self.info["felt_needs"] = {**self.info.get("felt_needs", {}), "thirst": 0.0}
            self.info["drink_receipt"] = dict(receipt)

    def observe_sensory(self, rates):
        from cardinal_visual_input import interpret

        sensor = self.sensory
        with self.condition:
            eye = sensor.eye_frame
            sensor.eye_frame = None
            with sensor.condition:
                stimulus = sensor.stimulus
                sensor.stimulus = None
                if sensor.error:
                    self.info.update(
                        sensory_status="Retrying visual input",
                        sensory_error=sensor.error,
                    )
            if eye and eye[0] == self.session:
                session, tick, rgb, meta = eye
                decoded, detail = sensor.expose(
                    "eye", tick, rgb, rates, "Minecraft Java framebuffer"
                )
                detail.update(meta, session=session)
                observed, _, _ = interpret(decoded, self.read_image, eyesight=True)
                detail["interpretation"] = observed
                from PIL import Image

                small = np.asarray(
                    Image.fromarray(decoded).resize((24, 16), Image.Resampling.BOX)
                ).tobytes()
                small_scan = dict(
                    tick=tick,
                    rgb=small,
                    yaw=meta.get("yaw", 0.0),
                    pitch=meta.get("pitch", 0.0),
                )
                self.native_eye_sample = (session, small_scan)
                self.eye_stamp = None
                self.receive(session, small_scan)
                self.forecast.receive(session, small_scan)
            if stimulus and stimulus[0] == self.serial:
                job, rgb = stimulus
                decoded, detail = sensor.expose(
                    "imagination",
                    job,
                    rgb,
                    rates,
                    self.info.get("sensory_source", "local SD-Turbo"),
                )
                interpretation, distribution, labels = interpret(
                    decoded, self.read_image
                )
                self.attention.image(
                    job,
                    distribution,
                    labels,
                    tuple(dict.fromkeys((*self.concepts, *labels))),
                )
                if "image" in self.attention.receipts:
                    self.attention.receipts["image"]["description"] = interpretation[
                        "description"
                    ]
                self.info.update(
                    sensory_status="Ready",
                    sensory_readout=detail,
                    visual_readback=interpretation,
                    description=interpretation["description"],
                    sensory_ready_ms=round(
                        1000 * (time.perf_counter() - self.started_at), 1
                    ),
                )
                self.info.pop("sensory_error", None)
                if self.info.get("origin") == "visitor suggestion":
                    self.manual = False

    def rank_activities(self, rows):
        with self.condition:
            return self.attention.rank(rows)

    def apply_feedback(self, brain):
        with self.condition:
            for route, appraisal, confidence in self.attention.pending:
                self.attention.receipts[route].update(
                    brain.mental_feedback(route, appraisal, confidence)
                )
            self.attention.pending.clear()

    def captured_signal(self, job):
        with self.condition:
            return self.signal if job == self.serial else None

    def capture(self, job, step=None, source="rates"):
        with self.condition:
            if job != self.serial:
                return None
            if step is not None and not 1 <= step <= len(self.history):
                return None
            if source == "spikes":
                return (
                    png_bytes(pixels(self.spike_image))
                    if self.spike_image is not None and step is None
                    else None
                )
            if source != "currents":
                return (
                    self.png
                    if step is None
                    else png_bytes(pixels(self.history[step - 1]))
                )
            packet = self.signal
            cached = self.replayed
        if packet is None:
            return None
        if cached is None:
            cached = replay(packet)
        with self.condition:
            if job != self.serial:
                return None
            self.replayed = cached
            same = pixels(cached[-1]) == pixels(self.history[-1])
            self.info.update(
                matching_channels=int(same.sum()),
                image_channels=int(same.size),
                current_replay_error=float(
                    np.max(np.abs(cached[-1] - self.history[-1]))
                ),
            )
            return png_bytes(pixels(cached[-1 if step is None else step - 1]))
