"""Serve the persistent resident's courtyard on the loopback interface."""

import argparse
from copy import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import sqlite3
from pathlib import Path
import threading
import struct
import time
from urllib.parse import parse_qs, urlsplit
from urllib.error import URLError
import uuid

import torch
from cardinal_world import (
    Resident,
    PLACES,
    WALLS,
    COVER,
    WIDTH,
    MOTOR_PRIOR,
    cardinal_chat,
    fit_motor_prior,
)
from cardinal_minecraft import MinecraftBridge, game_clock, game_senses, perceive
from cardinal_self_model import MAX_BODY, ResidentSelfModel, RevisionConflict
from minecraft.remote_body import BodyConflict, GameBodies


ROOT = Path(__file__).resolve().parent
PORT = 8084


class CourtyardServer(ThreadingHTTPServer):
    resting_interval = 3.0
    mental_save_interval = 300.0

    def __init__(
        self,
        state,
        port=PORT,
        *,
        endpoint=None,
        key_path=None,
        open_visual=False,
        paper_world=None,
    ):
        self.state = state
        self.lock = threading.Lock()
        self.turn_lock = threading.Lock()
        self.generate = endpoint.generate if endpoint else cardinal_chat
        self.html = (ROOT / "cardinal_courtyard.html").read_bytes()
        if not MOTOR_PRIOR.is_file():
            fit_motor_prior()
        if not state.exists():
            release = ROOT / "artifacts/cardinal-world/release-visit.pt"
            resident = (
                Resident.load(release)
                if endpoint is None and release.exists()
                else Resident()
            )
            state.parent.mkdir(parents=True, exist_ok=True)
            resident.save(state)
        super().__init__(("127.0.0.1", port), Handler)
        key_path = key_path or (
            state.with_suffix(".key")
            if endpoint
            else ROOT / "artifacts/cardinal-minecraft/bridge.key"
        )
        opts = (
            dict(
                generate=endpoint.generate,
                action_model=endpoint.generate,
                endpoint=endpoint,
            )
            if endpoint
            else {}
        )
        self.minecraft = MinecraftBridge(
            state, self.lock, key_path, paper_world=paper_world, **opts
        )
        if endpoint is None and port == PORT:
            from cardinal_world import expect_player

            self.minecraft.expect_player = expect_player
        self.bodies = GameBodies(self.minecraft)
        self.imagination_clock = None
        self.resident_planner = None
        brain = self.minecraft.connectome
        if open_visual:
            from cardinal_neural_imagination import NeuralImagination
            from cardinal_resident_plan import ResidentPlanner

            brain.open_imagination = NeuralImagination(
                brain.graph, brain.visual.population, brain.saved_visual_learning
            )

            def awaiting_speech():
                with self.minecraft.condition:
                    active = self.minecraft.active_speech
                    return (
                        active.get("kind") == "chat" and not active.get("text")
                    ) or any(item[1] == "chat" for item in self.minecraft.pending)

            brain.open_imagination.enable_visual_input(
                brain.graph, brain.visual.population, awaiting_speech=awaiting_speech
            )
            if endpoint is None and port == PORT:
                from minecraft.eye_client import CameraReceiver

                self.minecraft.camera = CameraReceiver()
            brain.graph.accelerate()
        brain.self_model = ResidentSelfModel(
            state, endpoint.name if endpoint else "Cardinal", brain
        )
        self.imagination_wake = threading.Event()
        self.imagination_stopped = False
        if open_visual:
            self.resident_planner = ResidentPlanner(brain)
            self.planning_wake = threading.Event()
            self.planning_thread = threading.Thread(
                target=self.run_planning, name="Cardinal activity planning", daemon=True
            )
            self.planning_thread.start()
        self.imagination_clock = threading.Thread(
            target=self.run_imagination, name="Cardinal resting circuit", daemon=True
        )
        self.imagination_clock.start()

    def use_imagination(self, *, changed=False):
        """A new cue wakes the running clocks promptly. Reads don't drive cognition."""
        if changed and self.imagination_clock is not None:
            self.imagination_wake.set()
            if self.resident_planner:
                self.resident_planner.reconsider()
                self.planning_wake.set()

    def run_imagination(self):
        bridge = self.minecraft
        delay = 0.0
        observed_step = None
        rest_interval = self.resting_interval
        last_advance = 0.0
        while True:
            self.imagination_wake.wait(delay)
            self.imagination_wake.clear()
            with bridge.condition:
                if self.imagination_stopped:
                    return
                now = time.monotonic()
                circuit = bridge.connectome
                optic = circuit.open_imagination
                if self.resident_planner and self.resident_planner.received_image(
                    optic
                ):
                    self.planning_wake.set()
                in_world = bool(bridge.frame) and now - bridge.seen_at < 12
                if circuit.steps != observed_step:
                    # A Discord turn or a recent body frame has already advanced this tissue.
                    observed_step = circuit.steps
                    last_advance = now
                delay = 1.0 if in_world else 0.25
                visual_work = False
                if not in_world and self.resident_planner:
                    try:
                        optic.prepare_internal(circuit.steps)
                        visual_work = optic.internal_step_needed()
                    except Exception as exc:
                        logging.getLogger(__name__).exception(
                            "Could not prepare internal vision"
                        )
                        optic.interrupt_episode(exc)
                try:
                    if visual_work or now - last_advance >= rest_interval:
                        start = time.perf_counter()
                        seconds = circuit.spiking.microstep
                        circuit.advance(torch.zeros_like(circuit.rates), seconds)
                        circuit.update_regulation(seconds)
                        circuit.last_ms = 1000 * (time.perf_counter() - start)
                        observed_step = circuit.steps
                        last_advance = time.monotonic()
                        if visual_work:
                            delay = seconds
                        else:
                            # Spend at most about 4% of elapsed time updating tissue at rest.
                            # Measure this specific step: generating a picture can cost far more.
                            rest_interval = max(
                                self.resting_interval, 24 * circuit.last_ms / 1000
                            )
                except Exception as exc:
                    logging.getLogger(__name__).exception(
                        "Resting circuit update failed"
                    )
                    last_advance = time.monotonic()
                    if visual_work:
                        optic.interrupt_episode(exc)

    def run_planning(self):
        from cardinal_resident_plan import (
            POLICIES,
            choose_policy,
            initial_goal,
            propose,
        )
        from cardinal_regulation import semantic_appraisal
        from embodied_policy import private_language

        bridge = self.minecraft
        planner = self.resident_planner
        next_save = 0.0
        while True:
            with bridge.condition:
                if self.imagination_stopped:
                    return
                delay = max(0.0, planner.next_at - time.monotonic())
            if delay:
                self.planning_wake.wait(delay)
                self.planning_wake.clear()
                continue
            try:
                with bridge.condition:
                    if self.imagination_stopped:
                        return
                    circuit = bridge.connectome
                    optic = circuit.open_imagination
                    dream = optic.snapshot()
                    if dream.get("controller_focus") and dream.get("status") not in (
                        "Ready",
                        "Unavailable",
                    ):
                        planner.next_at = time.monotonic() + 1.0
                        continue
                    now = time.monotonic()
                    live = bool(bridge.frame) and now - bridge.seen_at < 12
                    session = bridge.session
                    discord = (
                        dict(planner.discord) if planner.discord_until > now else None
                    )
                    history = list(planner.history)
                    neuro = dict(
                        regulation=dict(circuit.regulation),
                        emotions=dict(circuit.emotions),
                        open_imagination=dream,
                        motor_output=circuit.motor_output,
                    )
                    neuro["self_identity"] = circuit.self_model.profile()
                    # A rank uses immutable captured projections, but computes
                    # new word embeddings and shifts. Do this outside the live
                    # lock and keep its writable caches local to this decision.
                    attention = copy(optic.attention)
                    attention.words = dict(attention.words)
                    game_action = bridge.plan.get("choice") if live else None
                    request = planner.request
                    planner.state = "considering"
                policy, ranked = choose_policy(
                    neuro["regulation"],
                    discord,
                    history,
                    attention,
                    neuro["motor_output"],
                )
                preliminary = initial_goal(policy, dream)
                rank = next(
                    row for row in ranked if row["activity"] == POLICIES[policy]
                )
                with bridge.condition:
                    if self.imagination_stopped:
                        return
                    if request != planner.request:
                        continue
                    planner.pending = dict(
                        activity=preliminary,
                        first_step=policy,
                        step=circuit.steps,
                        revision=history[-1]["revision"] + 1 if history else 1,
                        source="neural selection",
                        decided_at=time.time(),
                        scene_id=dream.get("id"),
                        scene_routes=list(
                            (dream.get("scene_attention") or {}).get("paths", {})
                        ),
                    )
                    if not live and optic.serial == dream.get("id"):
                        circuit.visual.activity_estimates = ranked
                        circuit.visual.desires = ranked[:3]
                        if optic.attention.phase == attention.phase:
                            optic.attention.shift = attention.shift
                # Never hold a circuit or body lock during language inference.
                try:
                    name = bridge.endpoint.name if bridge.endpoint else "Cardinal"
                    phrase, appraisal = propose(
                        name,
                        self.generate,
                        neuro,
                        policy,
                        discord,
                        game_action,
                        history,
                        endpoint=bridge.endpoint,
                    )
                    source = "resident model"
                except (OSError, RuntimeError, ValueError, KeyError):
                    # The language queue may preempt an initiative. The selected
                    # policy still executes, using the actual measured subject.
                    phrase = preliminary
                    with private_language():
                        appraisal = semantic_appraisal(phrase)
                    source = "neural selection"
                with bridge.condition:
                    if self.imagination_stopped:
                        return
                    connected = (
                        bool(bridge.frame) and time.monotonic() - bridge.seen_at < 12
                    )
                    if (
                        request != planner.request
                        or live != connected
                        or (live and bridge.session != session)
                    ):
                        planner.next_at = time.monotonic() + 0.25
                        continue
                    current = optic.snapshot()
                    if (
                        current.get("controller_focus") or dream.get("controller_focus")
                    ) and current.get("id") != dream.get("id"):
                        planner.next_at = time.monotonic() + 0.25
                        continue
                    planner.record(
                        circuit,
                        phrase,
                        policy,
                        dream,
                        source,
                        rank["share"],
                        appraisal,
                        live,
                    )
                    self.imagination_wake.set()
                if not live and time.monotonic() >= next_save:
                    try:
                        if bridge.checkpoint(offline_only=True)["saved"]:
                            next_save = time.monotonic() + self.mental_save_interval
                    except (OSError, RuntimeError):
                        logging.getLogger(__name__).exception(
                            "Could not save resident planning progress"
                        )
            except Exception:
                logging.getLogger(__name__).exception(
                    "Background resident planning failed"
                )
                with bridge.condition:
                    planner.state = "retrying"
                    planner.next_at = time.monotonic() + 15.0

    def server_close(self):
        if getattr(self, "imagination_clock", None) is not None:
            with self.minecraft.condition:
                self.imagination_stopped = True
                self.imagination_wake.set()
                if self.resident_planner:
                    self.planning_wake.set()
            self.imagination_clock.join()
            # An outstanding HTTP generation can finish after shutdown; its
            # result is discarded before accessing the released visual circuit.
            if self.resident_planner:
                self.planning_thread.join(timeout=1.0)
        if hasattr(self, "minecraft"):
            self.minecraft.close()
        super().server_close()

    def view(self, r):
        w = r.world
        light, rain, temp = w.weather()
        game = self.minecraft.snapshot()
        result = dict(
            tick=w.tick,
            width=WIDTH,
            position=w.pos,
            visible=w.nearby(),
            walls=sorted(WALLS),
            cover=sorted(COVER),
            landmarks=PLACES,
            perception=w.view(),
            sensation=r.brain.sensations(),
            temperature=round(temp, 1),
            rain=round(rain, 2),
            light=round(light, 2),
            thirst=w.thirst,
            hunger=w.hunger,
            tired=w.fatigue,
            memory=r.memory[-12:],
            dialogue=r.dialogue[-12:],
            last=getattr(r, "last_request", {}),
        )
        if game["connected"]:
            frame = game["frame"]
            game_clock(r, game["session"], frame["tick"])
            r.brain.sense(game_senses(r, frame))
            result.update(
                tick=frame["tick"],
                position=frame["position"],
                perception=perceive(frame),
                sensation=r.brain.sensations(),
                hunger=1 - frame["food"] / 20,
            )
        result.update(
            minecraft=game,
            injury=r.brain.injury.summary(),
            distress=r.brain.distress(),
            last_injury=r.last_injury,
            affect=r.brain.affect.summary(),
            mood=r.brain.affect.description(),
        )
        return result

    def turn(self, route, req):
        request_id = str(uuid.UUID(req["id"]))
        talk = route == "/talk"
        line = req.get("text", "")
        if talk and (not isinstance(line, str) or not line.strip() or len(line) > 1800):
            raise ValueError("Supply a line of dialogue between 1 and 1800 characters.")
        line = line.strip()
        with self.turn_lock:
            with self.lock:
                r = Resident.load(self.state)
                record = r.processed.get(request_id, {})
                if record.get("kind"):
                    return {**self.view(r), "last": record}
                live = self.minecraft.snapshot()["connected"]
                if (
                    talk
                    and not live
                    and not record.get("contact")
                    and r.apply_contact(line)
                ):
                    r.processed[request_id] = {"contact": True}
                    r.save(self.state)
            if live and talk:
                self.minecraft.talk("Visitor", line, request_id)
                r = Resident.load(self.state)
                return {**self.view(r), "last": r.processed[request_id]}
            composite = None
            if not live:
                from cardinal_regulation import regulating, semantic_appraisal

                signal = (
                    semantic_appraisal(
                        line, addressed=True, context=r.previous_social_line("Visitor")
                    )
                    if talk
                    else None
                )
                sense = r.world.sensors()
                with self.minecraft.condition:
                    circuit = self.minecraft.connectome
                    if signal is not None:
                        circuit.language_event(signal)
                    circuit.body_inputs = dict(
                        injury=r.brain.injury.summary(),
                        affect=r.brain.affect.summary(),
                        appraisal=r.brain.affect.appraisal.tolist(),
                    )
                    neural = circuit.step(
                        0.2,
                        sensory=(
                            sense["daylight"],
                            0.25 if talk else 0.0,
                            sense["discomfort"],
                        ),
                    )
                    composite = circuit.save_dynamic()
                    self_identity = circuit.self_model.profile()
                r.brain.sense({**sense, "cortex": neural})
                neural = {**neural, "self_identity": self_identity}

                def generate(messages, budget):
                    from cardinal_identity_context import with_identity
                    from cardinal_world import chat_length

                    endpoint = self.minecraft.endpoint
                    measure = endpoint.measure if endpoint else chat_length
                    limit = endpoint.context_window if endpoint else 1024
                    messages = with_identity(
                        messages, self_identity, line, measure, limit - budget
                    )
                    with regulating({"neuro": neural}):
                        return self.generate(messages, budget)

            if talk:
                result = r.speak(
                    "Visitor",
                    line,
                    self.generate,
                    apply_stage=False,
                    neuro=neural,
                    endpoint=self.minecraft.endpoint,
                )
            elif live:
                result = dict(
                    kind="observation", generated="", executed="observe the world"
                )
            else:
                messages = r.messages(
                    "Choose your next action. Answer with exactly one word from this list: "
                    + ", ".join(r.world.available())
                    + ".",
                    False,
                )
                proposed = generate(messages, 12)
            if not live:
                projection = semantic_appraisal(
                    result["generated"] if talk else proposed
                )
                with self.minecraft.condition:
                    circuit.language_event(
                        projection, "speech" if talk else "intention"
                    )
                    neural = circuit.readout()
                    composite = circuit.save_dynamic()
            with self.lock:
                latest = Resident.load(self.state)
                if composite and not self.minecraft.snapshot()["connected"]:
                    latest.update_connectome(composite)
                    latest.brain.sense({**latest.world.sensors(), "cortex": neural})
                if talk:
                    latest.record_speech(
                        "Visitor",
                        line,
                        result["generated"],
                        self.minecraft.endpoint.model
                        if self.minecraft.endpoint
                        else "Cardinal-M",
                    )
                    latest.hear_social("Visitor", signal)
                    latest.remember(f'Visitor said, "{line}"', 0.4)
                elif not live:
                    if self.minecraft.snapshot()["connected"]:
                        result = dict(
                            kind="observation",
                            generated=proposed,
                            executed="observe the world",
                        )
                    else:
                        result = latest.execute(proposed, messages)
                latest.last_request = dict(
                    id=request_id,
                    kind=result["kind"],
                    spoken_or_proposed=result["generated"],
                    executed=result.get("executed"),
                )
                latest.processed[request_id] = latest.last_request
                latest.save(self.state)
            return self.view(latest)


class Handler(BaseHTTPRequestHandler):
    def regional_sample(self, circuit):
        """Call under the bridge condition so all three populations belong to the same tick."""
        sampled_at = circuit.regional_sample_at
        if sampled_at is None:
            return dict(
                available=False,
                step=circuit.steps,
                sampled_at=None,
                region_activity=None,
            )
        cached = getattr(self.server, "last_regional_sample", None)
        if cached is None or (cached["step"], cached["sampled_at"]) != (
            circuit.steps,
            sampled_at,
        ):
            from cardinal_region_activity import region_activity

            cached = dict(
                available=True,
                step=circuit.steps,
                sampled_at=sampled_at,
                region_activity=region_activity(circuit),
                motor_output=circuit.motor_output,
            )
            self.server.last_regional_sample = cached
        return cached

    def discord_profile(self, appraisal=None, *, advance=False):
        from cardinal_discord_model import body_evidence, local_discord_profile

        bridge = self.server.minecraft
        with bridge.condition:
            circuit = bridge.connectome
            connected = bool(bridge.frame) and time.monotonic() - bridge.seen_at < 12
            if hasattr(circuit.open_imagination, "prepare_internal"):
                self.server.use_imagination()
                if advance and not connected:
                    circuit.open_imagination.prepare_internal(circuit.steps)
            if advance:
                if appraisal is not None:
                    circuit.language_event(appraisal)
                seconds = circuit.spiking.microstep
                circuit.advance(torch.zeros_like(circuit.rates), seconds)
                alternatives = circuit.update_regulation(seconds, reply_probes=True)
            profile = local_discord_profile(bridge.endpoint, circuit.regulation)
            profile.update(body_evidence(bridge, connected))
            if getattr(circuit, "self_model", None) is not None:
                profile["self_identity"] = circuit.self_model.profile()
            if planner := getattr(self.server, "resident_planner", None):
                profile["resident_plan"] = planner.snapshot(public=True)
            if advance:
                profile["neuro_step"] = circuit.steps
                profile["pathways"] = dict(circuit.pathways)
                profile["region_activity"] = self.regional_sample(circuit)[
                    "region_activity"
                ]
                profile["face_state"] = dict(
                    step=circuit.steps,
                    emotions=dict(circuit.emotions),
                    regulation=dict(circuit.regulation),
                )
                profile["regulation_ablations"] = alternatives
            profile["fired_synapses"] = circuit.fired_synapses()
        return profile

    def reply(self, status, value, content_type="application/json; charset=utf-8"):
        payload = (
            value
            if isinstance(value, bytes)
            else json.dumps(value, ensure_ascii=False).encode("utf-8")
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        route = urlsplit(self.path)
        if route.path == "/brain":
            return self.reply(
                200,
                (ROOT / "cardinal_brain_view.html").read_bytes(),
                "text/html; charset=utf-8",
            )
        if route.path.startswith("/brain/"):
            bridge = self.server.minecraft
            circuit = bridge.connectome
            graph = circuit.graph
            if route.path in ("/brain/self", "/brain/self/portrait.png"):
                if not bridge.authorized(self.headers.get("X-Cardinal-Bridge")):
                    return self.reply(
                        403,
                        {"error": "Use the resident manager to view the self-image."},
                    )
                model = circuit.self_model
                if route.path == "/brain/self":
                    return self.reply(200, model.snapshot())
                try:
                    query = parse_qs(route.query)
                    revision = (
                        int(query["revision"][0]) if "revision" in query else None
                    )
                except ValueError:
                    return self.reply(400, {"error": "Invalid identity revision."})
                png = model.reference(revision)
                return self.reply(200 if png else 204, png or b"", "image/png")
            if route.path == "/brain/face":
                with bridge.condition:
                    state = {
                        "available": bool(circuit.emotions),
                        "step": circuit.steps,
                        "emotions": dict(circuit.emotions),
                        "regulation": dict(circuit.regulation),
                    }
                return self.reply(200, state)
            if route.path == "/brain/regions":
                with bridge.condition:
                    sample = self.regional_sample(circuit)
                return self.reply(200, sample)
            if route.path in (
                "/brain/visual-exposure.png",
                "/brain/visual-exposure.npz",
            ):
                import io
                import numpy as np

                query = parse_qs(route.query)
                kind = query.get("kind", ["imagination"])[0]
                if kind not in ("imagination", "eye"):
                    return self.reply(400, {"error": "Unknown exposure"})
                with bridge.condition:
                    optic = circuit.open_imagination
                    row = None
                    fresh = (
                        bool(bridge.frame) and time.monotonic() - bridge.seen_at < 12
                    )
                    if (
                        optic
                        and getattr(optic, "sensory", None)
                        and (kind == "imagination" or fresh)
                    ):
                        with optic.condition:
                            row = optic.sensory.recording(
                                kind, query.get("id", [None])[0]
                            )
                            if row and (
                                (
                                    kind == "eye"
                                    and (
                                        row[3].get("session") != bridge.session
                                        or query.get("session", [bridge.session])
                                        != [bridge.session]
                                        or not 0 <= bridge.frame["tick"] - row[0] <= 60
                                    )
                                )
                                or (kind == "imagination" and row[0] != optic.serial)
                                or query.get("id")
                                and query["id"] != [str(row[0])]
                            ):
                                row = None
                if not row:
                    return self.reply(204, b"", "application/octet-stream")
                if route.path.endswith(".png"):
                    return self.reply(200, row[2], "image/png")
                stream = io.BytesIO()
                np.savez_compressed(stream, **row[1])
                return self.reply(200, stream.getvalue(), "application/octet-stream")
            if route.path == "/brain/next-view.png":
                which = parse_qs(route.query).get("source", ["forecast"])[0]
                if which not in (
                    "forecast",
                    "observed",
                    "pending",
                    "pair",
                    "foreground",
                ):
                    return self.reply(400, {"error": "Unknown forecast exposure"})
                world = circuit.open_imagination
                if not world or not hasattr(world, "forecast"):
                    return self.reply(204, b"", "image/png")
                with world.condition:
                    eye = world.forecast
                    predicted, observed = eye.scored_image, eye.observed
                    wanted = parse_qs(route.query).get("observed_tick")
                    if wanted or which == "foreground":
                        recordings = (
                            eye.foreground_pairs if which == "foreground" else eye.pairs
                        )
                        pair = next(
                            (
                                p
                                for p in reversed(recordings)
                                if not wanted or str(p[0]) == wanted[0]
                            ),
                            None,
                        )
                        if pair is None or which == "pending":
                            return self.reply(204, b"", "image/png")
                        _, predicted, observed = pair
                    image = {
                        "forecast": predicted,
                        "observed": observed,
                        "pending": eye.next_image,
                        "pair": predicted,
                        "foreground": predicted,
                    }[which]
                    if image is None or time.monotonic() - bridge.seen_at >= 12:
                        return self.reply(204, b"", "image/png")
                    if which in ("pair", "foreground"):
                        import numpy as np

                        image = np.concatenate((image, observed), axis=1)
                    from cardinal_visual_circuit import pixels, png_bytes

                    return self.reply(200, png_bytes(pixels(image)), "image/png")
            if route.path in (
                "/brain/daydream-signal.npz",
                "/brain/daydream-field.png",
            ):
                import io
                import numpy as np

                try:
                    job = int(parse_qs(route.query).get("id", ["-1"])[0])
                except ValueError:
                    return self.reply(400, {"error": "Invalid imagination request ID."})
                with bridge.condition:
                    data = (
                        circuit.open_imagination.captured_signal(job)
                        if circuit.open_imagination
                        else None
                    )
                if data is None:
                    return self.reply(204, b"", "application/octet-stream")
                buffer = io.BytesIO()
                if circuit.direct_imagery:
                    if route.path.endswith(".png"):
                        from cardinal_visual_circuit import pixels, png_bytes

                        if int(data["schema"]) == 2:
                            from cardinal_visual_readout import raster

                            rgb = raster(data, "rates")
                        else:
                            rgb = pixels(data["rates"][data["rgb_indices"]])
                        planes = np.concatenate(list(rgb.transpose(2, 0, 1)), axis=1)
                        return self.reply(200, png_bytes(planes), "image/png")
                    np.savez_compressed(buffer, **data)
                    return self.reply(
                        200, buffer.getvalue(), "application/octet-stream"
                    )
                field = data[2].numpy()
                if route.path.endswith(".png"):
                    from PIL import Image

                    # Each tile is one measured plane, scaled independently for viewing.
                    floor = field.min(axis=(-1, -2), keepdims=True)
                    planes = (
                        (field - floor)
                        / (field.max(axis=(-1, -2), keepdims=True) - floor).clip(1e-8)
                        * 255
                    ).astype(np.uint8)
                    mosaic = np.block([[planes[0], planes[1]], [planes[2], planes[3]]])
                    Image.fromarray(mosaic).resize(
                        (256, 256), Image.Resampling.NEAREST
                    ).save(buffer, "PNG")
                    return self.reply(200, buffer.getvalue(), "image/png")
                np.savez_compressed(
                    buffer,
                    response=data[0].numpy(),
                    seed=np.uint32(data[1]),
                    spatial_field=field,
                )
                return self.reply(200, buffer.getvalue(), "application/octet-stream")
            if route.path == "/brain/daydream.png":
                try:
                    query = parse_qs(route.query)
                    job = int(query.get("id", ["-1"])[0])
                    step = int(query["step"][0]) if "step" in query else None
                    source = query.get("source", ["rates"])[0]
                    if source not in ("rates", "currents", "spikes"):
                        raise ValueError("Unknown signal")
                except ValueError:
                    return self.reply(400, {"error": "Invalid imagination request ID."})
                with bridge.condition:
                    world = circuit.open_imagination
                png = (
                    (
                        world.capture(job, step, source)
                        if circuit.direct_imagery
                        else world.capture(job)
                    )
                    if world
                    else None
                )
                return self.reply(200 if png else 204, png or b"", "image/png")
            if route.path == "/brain/atlas":
                return self.reply(
                    200,
                    {
                        k: v
                        for k, v in graph.meta.items()
                        if k not in ("files", "sources")
                    },
                )
            if route.path == "/brain/imagery":
                with bridge.condition:
                    visual = circuit.visual
                    if circuit.direct_imagery:
                        readout = circuit.open_imagination
                        with readout.condition:
                            if not readout.history:
                                return self.reply(204, b"", "application/octet-stream")
                            from cardinal_visual_circuit import pixels

                            scene = pixels(readout.history[-1])
                            return self.reply(
                                200,
                                struct.pack(
                                    "<QBB",
                                    readout.ticks[-1],
                                    scene.shape[1],
                                    scene.shape[0],
                                )
                                + scene.tobytes(),
                                "application/octet-stream",
                            )
                    if (
                        not visual.pixels
                        or not bridge.frame
                        or time.monotonic() - bridge.seen_at >= 12
                    ):
                        return self.reply(204, b"", "application/octet-stream")
                    captured = int(visual.report["tick"])
                    if parse_qs(route.query).get("detail") == ["1"]:
                        size = visual.report.get("detail_size", visual.report["width"])
                        packet = struct.pack("<QBB", captured, size, size) + (
                            visual.detail_pixels or visual.pixels
                        )
                    else:
                        packet = struct.pack("<Q", captured) + visual.pixels
                return self.reply(200, packet, "application/octet-stream")
            if route.path == "/brain/retina":
                with bridge.condition:
                    scan = circuit.visual.scan
                    if (
                        not scan
                        or not bridge.frame
                        or time.monotonic() - bridge.seen_at >= 12
                    ):
                        return self.reply(204, b"", "application/octet-stream")
                    packet = (
                        struct.pack("<QBB", scan["tick"], scan["width"], scan["height"])
                        + scan["rgb"]
                    )
                return self.reply(200, packet, "application/octet-stream")
            if route.path == "/brain/coordinates":
                return self.reply(
                    200, graph.position.tobytes(), "application/octet-stream"
                )
            if route.path == "/brain/control":
                if parse_qs(route.query).get("view") == ["discord"]:
                    try:
                        profile = self.discord_profile()
                    except ValueError as exc:
                        return self.reply(503, {"error": str(exc)})
                    if not bridge.authorized(self.headers.get("X-Cardinal-Bridge")):
                        profile.pop("self_identity", None)
                    return self.reply(200, profile)
                from cardinal_regulation import regulation_state

                with bridge.condition:
                    live = bool(bridge.frame) and time.monotonic() - bridge.seen_at < 12
                    current = dict(
                        regulation=(regulation_state(bridge.frame) if live else None)
                        or dict(circuit.regulation),
                        emotions=dict(circuit.emotions),
                        steps=circuit.steps,
                        recurrence_backend=circuit.graph.recurrence_backend,
                        update_ms=round(circuit.last_ms, 2),
                        cpu_substitutions=circuit.graph.cpu_substitutions,
                        spiking=circuit.spiking.report(),
                        human_microcircuit=circuit.h01.report(),
                        language_counts=dict(circuit.language_counts),
                        last_language=dict(circuit.last_language),
                        last_heard=dict(circuit.last_heard),
                    )
                return self.reply(200, current)
            if route.path == "/brain/activity":
                query = parse_qs(route.query)
                signal = query.get("signal", ["rates"])[0]
                if signal not in ("rates", "spikes"):
                    return self.reply(400, {"error": "Unknown activity signal."})
                try:
                    node = int(query["node"][0]) if "node" in query else None
                except ValueError:
                    return self.reply(400, {"error": "Invalid node index."})
                if node is not None and not 0 <= node < graph.size:
                    return self.reply(404, {"error": "Unknown node."})
                with bridge.condition:
                    live = bool(bridge.frame) and time.monotonic() - bridge.seen_at < 12
                    internal = hasattr(
                        getattr(circuit, "open_imagination", None), "prepare_internal"
                    )
                    if internal:
                        self.server.use_imagination()
                    meta = dict(
                        tick=circuit.tick,
                        signal=signal,
                        connected=live,
                        brain_available=True,
                        imagination_available=internal or live,
                        **circuit.readout(),
                    )
                    if not live and meta.get("open_imagination"):
                        meta["open_imagination"].update(resident_eye=None, next_view={})
                    meta["activity_estimates"] = list(circuit.visual.activity_estimates)
                    if getattr(circuit, "self_model", None) is not None:
                        identity = circuit.self_model.snapshot()
                        meta["self_identity"] = {
                            k: identity[k] for k in ("revision", "portrait", "activity")
                        }
                    if planner := getattr(self.server, "resident_planner", None):
                        meta["resident_plan"] = planner.snapshot()
                    meta["focus_planning"] = dict(getattr(bridge, "focus_planning", {}))
                    meta["planned_speech"] = dict(getattr(bridge, "planned_speech", {}))
                    if hasattr(bridge, "fieldwork"):
                        meta["fieldwork"] = bridge.fieldwork.snapshot()
                        meta["pointing"] = dict(bridge.pointing)
                        meta["initiative"] = {
                            **bridge.initiative_status,
                            "sociability": bridge.opportunities.outgoing,
                        }
                        meta["social_motion"] = bridge.motor.get("affective_choice")
                        meta["executive"] = bridge.motor.get("executive")
                    meta["shared_scene"] = dict(getattr(bridge, "shared_scene", {}))
                    proximity = (bridge.frame or {}).get("scene_proximity") or {}
                    encounter = meta["shared_scene"]
                    if (
                        encounter.get("state")
                        in {"sending", "proposed", "agreed", "paused"}
                        and encounter.get("expires", 0) <= time.time()
                    ):
                        encounter["state"] = "expired"
                    if (
                        encounter.get("state") == "agreed"
                        and proximity.get("id") == encounter["id"]
                    ):
                        encounter.update(
                            phase=proximity["phase"],
                            distance=proximity["distance"],
                            scope=proximity["scope"],
                            sites=proximity["sites"],
                            simulated_contact=proximity["simulated_contact"],
                        )
                    meta["focus_speech"] = dict(getattr(bridge, "focus_speech", {}))
                    if bridge.plan.get("choice"):
                        meta["chosen_activity"] = dict(
                            choice=bridge.plan["choice"], tick=bridge.plan["tick"]
                        )
                    if node is not None:
                        meta["node"] = dict(
                            index=node,
                            rate=float(circuit.rates[node]),
                            **circuit.spiking.inspect(node),
                        )
                    projected = bridge.plan.get("imagined_connection")
                    if projected:
                        meta["prospective"] = dict(
                            **projected, choice=bridge.plan.get("choice")
                        )
                    values = (
                        circuit.spiking.trace if signal == "spikes" else circuit.rates
                    )
                    raw = values.numpy().astype("<f4", copy=False).tobytes()
                header = json.dumps(meta, separators=(",", ":")).encode()
                return self.reply(
                    200,
                    struct.pack("<I", len(header)) + header + raw,
                    "application/octet-stream",
                )
            if route.path == "/brain/cell":
                query = parse_qs(route.query)
                try:
                    index = (
                        graph.index_for_root(int(query["root"][0]))
                        if "root" in query
                        else int(query["index"][0])
                    )
                except (KeyError, ValueError, IndexError):
                    return self.reply(
                        400, {"error": "Supply a FlyWire root ID or a node index."}
                    )
                if index is None or not 0 <= index < graph.size:
                    return self.reply(404, {"error": "Unknown node."})
                with bridge.condition:
                    detail = graph.cell(index, float(circuit.rates[index]))
                    detail["spike_state"] = circuit.spiking.inspect(index)
                return self.reply(200, detail)
        if self.path == "/":
            return self.reply(200, self.server.html, "text/html; charset=utf-8")
        if self.path == "/health":
            bridge = self.server.minecraft
            return self.reply(
                200,
                dict(
                    service="cardinal-courtyard",
                    model=bridge.endpoint.model if bridge.endpoint else "Cardinal-M",
                    minecraft_bridge=4,
                    remote_player=True,
                    voice_profile="embodied-dialogue-v4",
                    connectome=True,
                    brain_atlas=bridge.connectome.graph.meta["version"],
                ),
            )
        if self.path == "/state":
            return self.reply(200, self.server.view(Resident.load(self.server.state)))
        self.reply(404, {"error": "Unknown path"})

    def do_POST(self):
        game_paths = (
            "/minecraft/frame",
            "/minecraft/damage",
            "/minecraft/probe",
            "/minecraft/hear",
            "/minecraft/sound",
            "/minecraft/vision-probe",
            "/minecraft/undelivered",
            "/minecraft/checkpoint",
            "/minecraft/body-control",
            "/minecraft/jev",
            "/brain/impulse",
            "/brain/discord/turn",
            "/brain/discord/presence",
            "/brain/self",
        )
        remote_paths = tuple(
            "/minecraft/remote/" + part
            for part in (
                "claim",
                "frame",
                "hear",
                "attention",
                "speech-ready",
                "damage",
                "release",
                "undelivered",
            )
        )
        if self.path not in (
            "/step",
            "/talk",
            "/brain/imagine",
            "/brain/lesson",
            "/brain/sociability",
            *game_paths,
            *remote_paths,
        ):
            return self.reply(404, {"error": "Unknown path"})
        if self.path in (
            *game_paths,
            *remote_paths,
        ) and not self.server.minecraft.authorized(
            self.headers.get("X-Cardinal-Bridge")
        ):
            return self.reply(403, {"error": "Invalid game bridge credentials."})
        origin = self.headers.get("Origin")
        allowed = ("localhost", "127.0.0.1")
        if origin and (
            urlsplit(origin).hostname not in allowed
            or urlsplit(origin).port != self.server.server_port
        ):
            return self.reply(
                403, {"error": "Open the courtyard on localhost to send an action."}
            )
        try:
            size = int(self.headers.get("Content-Length", 0))
            limit = {
                "/brain/self": MAX_BODY,
                "/brain/imagine": 1048576,
                "/minecraft/remote/frame": 10 * 1024 * 1024,
            }.get(self.path, 16384)
            if not 0 < size <= limit:
                raise ValueError(
                    "Send one JSON request that fits the checkpoint context."
                )
            req = json.loads(self.rfile.read(size))
            if not isinstance(req, dict):
                raise ValueError("Expected a JSON object.")
            bridge = self.server.minecraft
            if self.path == "/brain/self":
                if self.headers.get_content_type() != "application/json":
                    return self.reply(415, {"error": "Expected application/json."})
                try:
                    result = bridge.connectome.self_model.update(req)
                except RevisionConflict as exc:
                    return self.reply(409, {"error": str(exc)})
                except (OSError, sqlite3.Error):
                    logging.getLogger(__name__).exception(
                        "Could not save resident self-reference"
                    )
                    return self.reply(
                        503, {"error": "Could not save the resident profile."}
                    )
                with bridge.condition:
                    self.server.use_imagination(changed=True)
                return self.reply(200, result)
            if self.path == "/brain/discord/presence":
                if self.headers.get_content_type() != "application/json" or any(
                    k not in ("channels", "active_channels", "pending_inputs")
                    or type(v) is not int
                    or not 0 <= v <= 1_000_000
                    for k, v in req.items()
                ):
                    raise ValueError("Expected Discord availability counts.")
                with bridge.condition:
                    if planner := getattr(self.server, "resident_planner", None):
                        planner.presence(req)
                        self.server.planning_wake.set()
                return self.reply(200, {})
            if self.path == "/brain/discord/turn":
                if self.headers.get_content_type() != "application/json":
                    return self.reply(415, {"error": "Expected application/json."})
                message, addressed = req.get("text"), req.get("addressed")
                if (
                    not isinstance(message, str)
                    or len(message) > 2000
                    or type(addressed) is not bool
                    or (addressed and not message.strip())
                ):
                    raise ValueError(
                        "Expected Discord text of at most 2000 characters and an addressed flag."
                    )
                from cardinal_regulation import semantic_appraisal
                from embodied_policy import private_language

                with private_language():
                    appraisal = (
                        semantic_appraisal(message, addressed=addressed)
                        if message.strip()
                        else None
                    )
                return self.reply(200, self.discord_profile(appraisal, advance=True))
            if self.path == "/brain/sociability":
                if (
                    not origin
                    and not bridge.authorized(self.headers.get("X-Cardinal-Bridge"))
                ) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "Use the local brain viewer."})
                with bridge.condition:
                    value = bridge.fieldwork.sociability(req["value"])
                    bridge.opportunities.set_sociability(value)
                return self.reply(200, {"value": value})
            if self.path == "/brain/lesson":
                if (
                    not origin
                    and not bridge.authorized(self.headers.get("X-Cardinal-Bridge"))
                ) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "Use the local brain viewer."})
                with bridge.condition:
                    action = req.get("action")
                    if action == "list":
                        return self.reply(200, {"names": bridge.fieldwork.lessons()})
                    if action == "export":
                        lesson = bridge.fieldwork.get_lesson(req.get("name", ""))
                        return (
                            self.reply(200, lesson)
                            if lesson
                            else self.reply(404, {"error": "Unknown lesson."})
                        )
                    if action == "import":
                        return self.reply(
                            200, bridge.fieldwork.save_lesson(req.get("lesson"))
                        )
                    raise ValueError("Unknown lesson operation.")
            if self.path == "/brain/imagine":
                if (
                    not origin
                    and not bridge.authorized(self.headers.get("X-Cardinal-Bridge"))
                ) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "Use the local brain viewer."})
                from cardinal_visual_imagination import concept

                subject = req.get("subject")
                if not isinstance(subject, str):
                    raise ValueError("Enter a text description.")
                recall = req.get("recall_view") is True
                world = bridge.connectome.open_imagination
                if bridge.connectome.direct_imagery:
                    with bridge.condition:
                        live = (
                            bool(bridge.frame)
                            and time.monotonic() - bridge.seen_at < 12
                        )
                        if not live and recall:
                            raise ValueError(
                                "Recall needs a fresh resident-eye scan from Minecraft."
                            )
                        if not live and not hasattr(world, "prepare_internal"):
                            raise ValueError(
                                "This visual circuit requires a Minecraft frame."
                            )
                        if hasattr(world, "prepare_internal"):
                            self.server.use_imagination(changed=True)
                            if not live:
                                world.prepare_internal(bridge.connectome.steps)
                        if recall:
                            sensor = bridge.connectome.visual
                            scan = (
                                sensor.scan
                                if sensor.scan_session == bridge.session
                                else None
                            )
                            queued = world.recall_view(
                                bridge.session, bridge.frame["tick"], scan
                            )
                        elif subject.strip():
                            queued = world.request(
                                subject.strip(),
                                "controller suggestion",
                                bridge.session if live else world.session,
                            )
                        else:
                            world.resume()
                            return self.reply(
                                200,
                                {
                                    "subject": None,
                                    "status": "Autonomous imagery resumed",
                                },
                            )
                    return self.reply(
                        202,
                        {
                            "subject": queued["subject"],
                            "request": queued["id"],
                            "status": queued["status"],
                        },
                    )
                if (
                    world
                    and not recall
                    and req.get("mode") != "calibrated"
                    and subject.strip()
                ):
                    with bridge.condition:
                        if not bridge.frame or time.monotonic() - bridge.seen_at >= 12:
                            raise ValueError("Waiting for the resident to connect.")
                        queued = world.request(
                            subject.strip(),
                            "controller suggestion",
                            bridge.session,
                            bridge.connectome.emotions,
                        )
                    return self.reply(
                        202,
                        {
                            "subject": queued["subject"],
                            "request": queued["id"],
                            "status": queued["status"],
                        },
                    )
                selected = (
                    concept(subject.strip()) if subject.strip() and not recall else None
                )
                if subject.strip() and selected is None:
                    raise ValueError("No learned visual concept matches that subject.")
                with bridge.condition:
                    if not bridge.frame or time.monotonic() - bridge.seen_at >= 12:
                        raise ValueError("Waiting for the resident to connect.")
                    visual = bridge.connectome.visual
                    if world:
                        world.resume(
                            calibrated=recall
                            or (
                                selected is not None and req.get("mode") == "calibrated"
                            )
                        )
                    if recall:
                        if not visual.recall_scan(
                            bridge.session,
                            bridge.frame["tick"],
                            "controller requested visual recall",
                        ):
                            raise ValueError("A fresh resident-eye scan is required.")
                    elif selected is None:
                        visual.suggestion = None
                    else:
                        visual.suggest(
                            selected,
                            bridge.session,
                            bridge.frame["tick"],
                            "controller suggestion",
                        )
                    result = {
                        "subject": "remembered view"
                        if recall
                        else visual.data["names"][selected]
                        if selected is not None
                        else None
                    }
            elif self.path == "/minecraft/checkpoint":
                result = bridge.checkpoint()
            elif self.path == "/minecraft/jev":
                result = bridge.configure_jev(req)
            elif self.path == "/minecraft/body-control":
                result = bridge.operator_posture(req)
            elif self.path == "/brain/impulse":
                result = bridge.neural_impulse(req)
            elif self.path.startswith("/minecraft/"):
                result = self.server.bodies.dispatch(
                    self.path.rsplit("/", 1)[-1], req, remote=self.path in remote_paths
                )
            else:
                result = self.server.turn(self.path, req)
            self.reply(200, result)
        except BodyConflict as e:
            self.reply(409, {"error": str(e)})
        except (KeyError, ValueError, TypeError) as e:
            self.reply(400, {"error": str(e)})
        except (TimeoutError, URLError) as e:
            self.reply(
                503, {"error": f"The Cardinal inference service is unavailable. {e}"}
            )
        except (ConnectionResetError, BrokenPipeError):
            return

    def log_request(self, code="-", size="-"):
        if (
            self.path
            not in (
                "/minecraft/frame",
                "/minecraft/remote/frame",
                "/minecraft/sound",
                "/state",
                "/brain/activity",
                "/brain/regions",
            )
            or str(code) != "200"
        ):
            super().log_request(code, size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument(
        "--model", help="Chat-completions model ID for an independent resident"
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8083/v1")
    p.add_argument("--name", help="Resident display name")
    p.add_argument(
        "--context-window",
        type=int,
        default=4096,
        help="Context capacity of the replacement language endpoint",
    )
    p.add_argument(
        "--direct-chat",
        action="store_true",
        help="Use visible-output mode on endpoints whose chat template supports enable_thinking",
    )
    p.add_argument(
        "--numeric-brain",
        action="store_true",
        help="Send the tissue's numerical regulation vector to a trained resident adapter",
    )
    p.add_argument(
        "--adult-scenes",
        action="store_true",
        help="Enable private scene decisions for an explicitly adult replacement resident",
    )
    p.add_argument(
        "--bridge-key",
        type=Path,
        help="Bridge key for this resident's own game instance",
    )
    p.add_argument(
        "--paper-world",
        type=Path,
        help="Saved Paper world for identifying sessions from an older bridge",
    )
    a = p.parse_args()
    from embodied_actions import ResidentEndpoint

    if a.context_window < 512:
        p.error("--context-window must be at least 512")
    endpoint = (
        ResidentEndpoint(
            a.model,
            a.base_url,
            a.name or a.model,
            a.context_window,
            a.direct_chat,
            a.numeric_brain,
            a.adult_scenes,
        )
        if a.model
        else None
    )
    if a.model and a.state is None:
        ident = uuid.uuid5(
            uuid.NAMESPACE_URL, a.base_url + "/" + a.model + "/" + endpoint.name
        )
        a.state = ROOT / "artifacts/residents" / str(ident) / "resident.pt"
    state = a.state or ROOT / "artifacts/cardinal-world/resident.pt"
    torch.set_num_threads(1)
    with CourtyardServer(
        state,
        a.port,
        endpoint=endpoint,
        key_path=a.bridge_key,
        open_visual=True,
        paper_world=a.paper_world,
    ) as service:
        print(
            f"{a.model or 'Cardinal-M'} resident at http://127.0.0.1:{a.port}",
            flush=True,
        )
        service.serve_forever()
