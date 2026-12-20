"""Schedule sensory withdrawal and publish direct measurements of the visual circuit."""

import hashlib
import threading
import time

import numpy as np
import torch

from cardinal_visual_circuit import (
    PULSE,
    STEPS,
    VisualCircuit,
    cue_activity,
    integrate_currents,
    pixels,
    png_bytes,
)


class InternalImagination:
    direct_activity = True

    def __init__(self, graph, reserved=None, saved=None):
        self.circuit = VisualCircuit(graph, reserved)
        self.circuit.restore(saved)
        self.condition = threading.Condition()
        self.session = None
        self.tick = 0
        self.serial = (
            time.time_ns() // 1_000_000
        )  # Stale browser URLs also expire across controller restarts.
        self.closed = False
        self.pending = None
        self.manual = False
        self.next_auto = 0.0
        self.clear()
        self.thread = threading.Thread(
            target=self.encode_requests, name="Cardinal associative cues", daemon=True
        )
        self.thread.start()

    def clear(self):
        self.info, self.history, self.inputs, self.ticks = {}, [], [], []
        self.currents, self.gains, self.native, self.afferents, self.learned = (
            [],
            [],
            [],
            [],
            [],
        )
        self.impulses = []
        self.transmission, self.feature_presynaptic, self.patch_presynaptic = [], [], []
        self.optical_steps, self.optical_measurements = [], []
        self.next_impulse = torch.zeros(self.circuit.h, self.circuit.w, 3)
        self.phasic_sources = {}
        self.initial = self.spike_image = self.current_measurement = None
        self.signal, self.png = None, None
        self.replayed_connections = None
        self.circuit.release()

    def save(self):
        with self.condition:
            return self.circuit.save()

    def restore(self, saved):
        with self.condition:
            self.circuit.restore(saved)

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def resume(self):
        with self.condition:
            self.serial += 1
            self.manual = False
            self.pending = None
            self.clear()
            self.next_auto = time.monotonic() + 1.0
            self.condition.notify_all()

    def begin(self, subject, origin, session, mode):
        self.serial += 1
        self.clear()
        self.session = session
        self.info = dict(
            id=self.serial,
            subject=subject[:200],
            origin=origin,
            mode=mode,
            engine="composite-rate-sheet-v1",
            status="Settling in the visual circuit",
            width=self.circuit.w,
            height=self.circuit.h,
            fly_cells=self.circuit.fly_nodes.numel(),
            human_parcels=self.circuit.cortex.numel(),
            signal_cells=self.circuit.rgb.numel(),
            measured_updates=0,
            total_updates=STEPS,
            eye_updates=0,
            cue_updates=0,
            free_updates=0,
            signal_tick=self.tick,
            online_visual_pairs=self.circuit.pairs,
        )
        self.next_auto = time.monotonic() + 70.0

    def request(self, subject, origin, session, emotions=None, *, manual=True):
        with self.condition:
            if not manual and (
                self.manual or self.pending or self.circuit.mode != "perception"
            ):
                return
            self.begin(subject, origin, session, "cue")
            self.manual = manual
            self.info["status"] = "Associating the cue"
            self.pending = (self.serial, subject)
            self.condition.notify_all()
            return dict(self.info)

    def recall_view(self, session, tick, scan=None):
        with self.condition:
            stamp = self.circuit.eye_stamp
            fresh = scan and 0 <= tick - scan["tick"] <= 60
            if not fresh and (
                self.circuit.eye is None
                or not stamp
                or stamp[0] != session
                or not 0 <= tick - stamp[1] <= 60
            ):
                raise ValueError("Waiting for a fresh resident-eye scan.")
            self.begin(
                "Remembered view",
                "controller requested visual recall",
                session,
                "recall",
            )
            if fresh:
                self.circuit.receive(session, scan)
            self.info["eye_tick"] = self.circuit.eye_stamp[1]
            self.manual, self.pending = True, None
            self.circuit.start("recall")
            return dict(self.info)

    def daydream(
        self, session, emotions=None, body=None, origin="resident's private daydream"
    ):
        with self.condition:
            if (
                self.manual
                or self.circuit.mode != "perception"
                or self.pending
                or self.info.get("status") == "Associating the cue"
            ):
                return
            self.begin("Uncued visual activity", origin, session, "autonomous")
            self.circuit.start("autonomous")

    def prepare(self, session, tick, scan):
        with self.condition:
            if self.session is not None and self.session != session:
                self.resume()
                self.circuit.eye = self.circuit.previous_code = (
                    self.circuit.eye_stamp
                ) = None
            self.session, self.tick = session, tick
            # New camera samples cannot train or influence a free-running episode.
            if self.circuit.mode == "perception":
                fresh = scan and 0 <= tick - scan["tick"] <= 60
                if fresh:
                    self.circuit.receive(session, scan)
                else:
                    self.circuit.eye = None
                if not self.manual and time.monotonic() >= self.next_auto and fresh:
                    self.daydream(session, origin="resident's uncued circuit activity")

    def encode_requests(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closed)
                if self.closed:
                    return
                job, subject = self.pending
                self.pending = None
            try:
                with torch.inference_mode():
                    result = cue_activity(
                        subject,
                        self.circuit.data,
                        lambda: self.closed or job != self.serial,
                    )
                with self.condition:
                    if result is not None and self.serial == job and not self.closed:
                        activity, links, strength = result
                        self.circuit.start("cue", activity)
                        self.info.update(
                            status="Settling in the visual circuit",
                            associations=links,
                            cue_strength=round(strength, 3),
                        )
            except Exception as exc:
                with self.condition:
                    if self.serial == job:
                        self.info.update(status="Unavailable", error=str(exc))

    def inject(self, target, rates, spikes, seconds):
        with self.condition:
            self.integrated = (
                (self.serial, self.circuit.mode, self.circuit.step)
                if seconds > 0
                else None
            )
            self.circuit.inject(target, rates, spikes, seconds)

    def measure_currents(self, rates, target, synaptic, drive, transmission, gain):
        with self.condition:
            c = self.circuit
            self.current_measurement = None
            if c.mode != "perception" and self.integrated == (
                self.serial,
                c.mode,
                c.step,
            ):
                ids = c.receptor_map
                if not self.history:
                    self.initial = c.sample(rates)
                self.current_measurement = (
                    target[ids].numpy().copy(),
                    gain,
                    synaptic[ids].numpy().copy(),
                    drive[ids].numpy().copy(),
                    c.last_learned_current.numpy().copy(),
                    transmission[c.pre_nodes].numpy().copy(),
                    rates[c.features].numpy().copy(),
                    rates[c.patch].numpy().copy(),
                    c.optical_input,
                )

    def record_impulse(self, indices, delta, source):
        """Record the actual inter-step input at its application site, independently of the readout."""
        with self.condition:
            if self.circuit.mode == "perception" or not self.history:
                return
            positions = self.circuit.rgb_location[indices]
            active = (positions >= 0) & (delta != 0)
            if active.any():
                self.next_impulse.view(-1).index_add_(
                    0, positions[active], delta[active]
                )
                self.phasic_sources[source] = self.phasic_sources.get(source, 0) + 1

    def observe(self, rates, spikes, human_gain):
        with self.condition:
            c = self.circuit
            if (
                c.mode == "perception"
                or self.integrated != (self.serial, c.mode, c.step)
                or self.current_measurement is None
            ):
                return
            c.observed()
            (
                current,
                gain,
                native,
                afferent,
                learned,
                released,
                features,
                patches,
                optical,
            ) = self.current_measurement
            self.currents.append(current)
            self.gains.append(gain)
            self.native.append(native)
            self.afferents.append(afferent)
            self.learned.append(learned)
            self.transmission.append(released)
            self.feature_presynaptic.append(features)
            self.patch_presynaptic.append(patches)
            if optical is not None:
                self.optical_steps.append(len(self.history))
                self.optical_measurements.append(optical.numpy().copy())
            self.impulses.append(self.next_impulse.numpy().copy())
            self.next_impulse.zero_()
            frame = c.sample(rates)
            self.history.append(frame)
            self.inputs.append(c.last_source)
            self.ticks.append(self.tick)
            self.info.update(
                measured_updates=c.step,
                signal_tick=self.tick,
                eye_updates=self.inputs.count("eye"),
                cue_updates=self.inputs.count("words"),
                free_updates=self.inputs.count("none"),
            )
            if c.step == PULSE:
                self.info["status"] = "Evolving without input"
            if c.step == 1 or c.step % 4 == 0:
                self.png = png_bytes(pixels(frame))
                self.info["image_step"] = c.step
            if c.step == STEPS:
                self.signal = c.record(
                    rates, spikes, self.history, self.inputs, self.ticks
                )
                self.signal.update(
                    initial_rgb_rates=self.initial,
                    postsynaptic_current=np.stack(self.currents),
                    integration_gain=np.array(self.gains),
                    anatomical_current=np.stack(self.native),
                    sensory_drive=np.stack(self.afferents),
                    learned_visual_current=np.stack(self.learned),
                    phasic_input=np.stack(self.impulses),
                    anatomical_mix=np.float32(0.022),
                )
                self.signal.update(
                    edge_indptr=c.row_ptr.numpy(),
                    edge_pre=c.edge_pre.numpy().astype(np.int32),
                    edge_weight=c.edge_weight.numpy(),
                    presynaptic_nodes=c.pre_nodes.numpy(),
                    released_activity=np.stack(self.transmission),
                    feature_activity=np.stack(self.feature_presynaptic),
                    patch_activity=np.stack(self.patch_presynaptic),
                    eye_steps=np.array(self.optical_steps, dtype=np.int32),
                    eye_samples=np.asarray(
                        self.optical_measurements, dtype=np.float32
                    ).reshape(-1, 3, c.h, c.w),
                    schema=np.int32(1),
                    **c.readout_weights(),
                )
                replay = integrate_currents(
                    self.initial, self.currents, self.gains, self.impulses
                )
                self.spike_image = pixels(spikes[c.receptor_map].numpy())
                description, colour = c.description(frame)
                self.info.update(
                    status="Ready",
                    description=description,
                    mean_rgb=colour,
                    current_replay_error=float(np.abs(frame - replay).max()),
                    phasic_sources=dict(self.phasic_sources),
                    anatomical_connections=len(c.edge_weight),
                    presynaptic_partners=len(c.pre_nodes),
                    matching_channels=int(
                        np.count_nonzero(pixels(frame) == pixels(replay))
                    ),
                    completed_tick=self.tick,
                    image_sha256=hashlib.sha256(self.png).hexdigest(),
                )
                self.next_auto = time.monotonic() + 65.0
                c.release()

    def snapshot(self):
        with self.condition:
            return dict(self.info)

    def capture(self, job, step=None, source="rates"):
        with self.condition:
            if job != self.serial:
                return None
            if source == "currents" and self.signal is not None:
                packet, cached = self.signal, self.replayed_connections
            elif source == "currents" and self.currents:
                n = len(self.currents) if step is None else step
                if 1 <= n <= len(self.currents):
                    image = integrate_currents(
                        self.initial,
                        self.currents[:n],
                        self.gains[:n],
                        self.impulses[:n],
                    )
                    return png_bytes(pixels(image))
                return None
            elif source == "spikes":
                return (
                    png_bytes(self.spike_image)
                    if step is None and self.spike_image is not None
                    else None
                )
            elif step is None:
                return self.png
            elif 1 <= step <= len(self.history):
                return png_bytes(pixels(self.history[step - 1]))
            else:
                return None
        if cached is None:
            from cardinal_visual_readout import from_connections

            cached = from_connections(packet)
        with self.condition:
            if job != self.serial or (
                step is not None and not 1 <= step <= len(cached)
            ):
                return None
            self.replayed_connections = cached
            return png_bytes(pixels(cached[-1 if step is None else step - 1]))

    def captured_signal(self, job):
        with self.condition:
            return self.signal if self.serial == job else None
