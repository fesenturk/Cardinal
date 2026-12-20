"""Archived caption-conditioned diffusion experiment. The live controller uses cardinal_internal_imagination."""

import hashlib
import threading
import time

from cardinal_open_vision import MODEL, VisualTransmission
from cardinal_visual_worker import VisualWorker


def visual_passages(text, byte_limit):
    """Split operator notes on word or Unicode boundaries for a native context window."""
    data = text.encode("utf8")
    while len(data) > byte_limit:
        section = data[:byte_limit].decode("utf8", errors="ignore")
        space = section.rfind(" ")
        if space >= len(section) // 2:
            section = section[: space + 1]
        yield section
        data = data[len(section.encode("utf8")) :]
    if data:
        yield data.decode("utf8")


class OpenImagination:
    def __init__(self, graph, visual, generate, regulation=None, context_window=1024):
        self.circuit = VisualTransmission(graph, visual.population)
        self.generate = generate
        self.regulation = regulation
        self.passage_bytes = max(128, min(1700, context_window - 260))
        self.condition = threading.Condition()
        self.serial = 0
        self.pending = None
        self.measured = None
        self.controller = False
        self.closed = False
        self.info = {}
        self.png = None
        self.last_signal = None
        self.last_auto = 0.0
        self.job_session = None
        self.tick = 0
        self.decoder = None
        self.thread = threading.Thread(
            target=self.work, name="Cardinal visual imagination", daemon=True
        )
        self.thread.start()

    def request(self, subject, origin, session, emotions, *, manual=True):
        with self.condition:
            if not manual and (
                self.controller
                or self.pending
                or self.info.get("status") not in (None, "Ready", "Unavailable")
            ):
                return
            self.serial += 1
            self.controller = manual
            self.circuit.cancel()
            self.measured = None
            self.png = None
            self.last_signal = None
            self.job_session = session
            self.last_auto = time.monotonic()
            axes = dict(self.regulation()) if self.regulation else {}
            self.pending = (self.serial, subject, dict(emotions), axes)
            title = subject if len(subject) <= 200 else subject[:197] + "…"
            self.info = dict(
                id=self.serial,
                subject=title,
                origin=origin,
                status="Interpreting the description",
                tick=self.tick,
            )
            self.condition.notify_all()
            return dict(self.info)

    def resume(self, *, calibrated=False):
        with self.condition:
            self.serial += 1
            self.controller = calibrated
            self.pending = None
            self.circuit.cancel()
            self.measured = None
            self.png = None
            self.last_signal = None
            self.info = {}
            self.last_auto = 0.0
            self.job_session = None
            self.condition.notify_all()

    def daydream(self, session, emotions, body, origin="resident's private daydream"):
        """Only a fresh private choice may originate an unrestricted scene."""
        with self.condition:
            if self.controller or (
                self.info and self.info.get("status") not in ("Ready", "Unavailable")
            ):
                return
            context = {
                key: body[key]
                for key in ("place", "day", "sheltered", "food", "health")
                if key in body
            }
            self.request(
                "A scene of my own choosing", origin, session, emotions, manual=False
            )
            self.pending = (*self.pending, context)

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.decoder is not None:
            self.decoder.close()

    def frame(self, session, tick, visual, emotions, body):
        self.tick = tick
        with self.condition:
            if self.job_session is not None and session != self.job_session:
                self.resume()
            if (
                self.controller
                or visual.get("origin") == "predicted activity preference"
            ):
                return
            if self.info and self.info.get("status") not in ("Ready", "Unavailable"):
                return
            now = time.monotonic()
            if not visual.get("concept"):
                if self.info and now - self.last_auto < 300:
                    return
                self.daydream(
                    session, emotions, body, "resident-composed during an idle interval"
                )
                return
            if visual.get("frames", 0) < 12:
                return
            if self.info and now - self.last_auto < (
                480 if self.info["subject"] == visual["concept"] else 60
            ):
                return
            self.request(
                visual["concept"], visual["origin"], session, emotions, manual=False
            )

    def inject(self, target, rates, spikes, seconds):
        with self.condition:
            self.circuit.inject(target, rates, spikes, seconds)

    def observe(self, rates, spikes, human_gain):
        with self.condition:
            self.circuit.observe(rates, spikes, human_gain)
            if self.circuit.language is not None:
                self.info["measured_updates"] = (
                    2 * (self.circuit.row // 4) + self.circuit.phase
                )
            if self.circuit.result is not None:
                self.measured = self.circuit.result
                self.circuit.result = None
                self.info["signal_tick"] = self.tick
                self.info["measured_updates"] = 40
                self.condition.notify_all()

    def capture(self, job):
        with self.condition:
            if job != self.serial or not self.png:
                return None
            return self.png

    def captured_signal(self, job):
        with self.condition:
            return self.last_signal if self.serial == job and self.png else None

    def snapshot(self):
        with self.condition:
            return dict(self.info)

    def describe(self, prompt, budget, job):
        from cardinal_world import cardinal_chat, cardinal_stream

        messages = [{"role": "user", "content": prompt}]
        if self.generate is not cardinal_chat:
            return self.generate(messages, budget)
        stream = cardinal_stream(messages, budget)
        words = ""
        try:
            for piece in stream:
                with self.condition:
                    if job != self.serial or self.closed:
                        return ""
                words += piece
                with self.condition:
                    if job == self.serial:
                        self.info["draft"] = words[-360:]
                if len(words.split()) >= 12 and words.rstrip().endswith(
                    (".", "!", "?")
                ):
                    break
        finally:
            stream.close()
        return words

    def work(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending)
                if self.closed:
                    return
                job = self.pending[0]
                if self.condition.wait_for(
                    lambda: self.closed or self.serial != job, timeout=0.35
                ):
                    continue
                job, subject, emotion, axes, *context = self.pending
                self.pending = None
            try:
                if not (MODEL / "source.json").is_file():
                    raise ValueError("The local diffusion readout is still installing")
                strongest = max(emotion, key=emotion.get, default="neutral")
                idea = subject
                from cardinal_regulation import regulating

                while len(idea.encode("utf8")) > self.passage_bytes:
                    notes = []
                    for section in visual_passages(idea, self.passage_bytes):
                        with self.condition:
                            if job != self.serial or self.closed:
                                break
                            self.info["status"] = "Reading the longer description"
                        question = (
                            "Compress these scene notes into a few concrete visual details. Retain objects, "
                            "relations, exclusions and any unusual details.\n" + section
                        )
                        with regulating({"neuro": {"regulation": axes or None}}):
                            notes.append(self.describe(question, 35, job).strip())
                    if job != self.serial or self.closed:
                        break
                    summary = " ".join(notes)
                    if len(summary.encode("utf8")) >= len(idea.encode("utf8")):
                        raise ValueError("The resident could not condense these notes")
                    idea = summary
                if self.closed:
                    return
                if job != self.serial:
                    continue
                from cardinal_visual_semantics import (
                    caption_is_complete,
                    complete_caption,
                    grounding_score,
                    scene_lexicon,
                )

                lexicon = scene_lexicon()
                meanings, associations = (
                    lexicon.lookup(idea) if lexicon and not context else ([], [])
                )
                prompt = (
                    f'Describe a picture of "{idea}". What does the subject look like and what is around it? '
                    "Give one concrete visual scene in a sentence, keeping the requested details."
                )
                if meanings or associations:
                    prompt = f"Describe {idea} in its natural setting. What does it look like, and what is around it?"
                abstract = bool(
                    meanings
                    and len(idea.split()) <= 2
                    and not lexicon.visible_words(idea)
                )
                if abstract:
                    prompt = f'The subject is "{idea}". Describe a picture that would illustrate the meaning of this word.'
                if context:
                    place = context[0].get("place", "here")
                    prompt = (
                        f"While resting in {place}, what place or activity would you like to picture? "
                        "Describe a scene of your own choosing in one sentence."
                    )
                with regulating({"neuro": {"regulation": axes or None}}):
                    description = complete_caption(self.describe(prompt, 48, job))

                    def evidence(caption):
                        if not caption_is_complete(caption):
                            return -1
                        if abstract:
                            return max(0, len(lexicon.visible_words(caption)) - 1)
                        return grounding_score(caption, idea, associations, lexicon)

                    score = evidence(description)
                    if (
                        (not context and score <= 0)
                        or (context and not caption_is_complete(description))
                    ) and job == self.serial:
                        second_prompt = (
                            f"What is {idea}? Describe it in one sentence with its surroundings. "
                            f"Possible associations: {', '.join(associations)}."
                            if associations
                            else f"What would someone see in this scene? {idea}"
                        )
                        if abstract and associations:
                            second_prompt = (
                                f'I want to illustrate "{idea}" using one of these related ideas: '
                                f"{', '.join(associations)}. What can I draw? Give one short, concrete example."
                            )
                        if context:
                            second_prompt = "Choose a scene for a daydream. Where is it and what is happening there?"
                        alternate = complete_caption(
                            self.describe(second_prompt, 46, job)
                        )
                        alternate_score = evidence(alternate)
                        if alternate_score > score or (
                            context and caption_is_complete(alternate)
                        ):
                            description, score = alternate, alternate_score
                if not description:
                    raise ValueError("The resident produced no scene description")
                supported = score > 0 or bool(
                    context and caption_is_complete(description)
                )
                with self.condition:
                    if self.closed:
                        return
                    if job != self.serial:
                        continue
                    self.info.pop("draft", None)
                    self.info.update(
                        status="Encoding the scene",
                        interpretation=description,
                        regulation=axes,
                        dominant_emotion=strongest,
                        definitions=meanings,
                        associations=associations,
                        caption_linked_to_subject=supported,
                    )
                if self.decoder is None or self.decoder.proc.poll() is not None:
                    self.decoder = VisualWorker()
                cue = "; ".join((idea, *associations)) if not context else ""
                embedding = self.decoder.encode(
                    description if supported or context else (meanings or [idea])[0],
                    cue,
                )
                with self.condition:
                    if job != self.serial:
                        continue
                    self.circuit.start(embedding)
                    self.info.update(
                        status="Measuring visual neurons",
                        fly_cells=self.circuit.fly.numel(),
                        human_parcels=self.circuit.human.numel(),
                    )
                    if not self.condition.wait_for(
                        lambda: (
                            self.closed
                            or job != self.serial
                            or self.measured is not None
                        ),
                        120,
                    ):
                        self.circuit.cancel()
                        raise TimeoutError(
                            "The game did not supply enough live circuit updates"
                        )
                    if self.closed:
                        return
                    if job != self.serial:
                        continue
                    signal, seed, agreement, field = self.measured
                    self.measured = None
                    self.info.update(
                        status="Rendering measured activity",
                        neural_seed=seed,
                        signal_cosine=round(agreement, 5),
                        signal_sha256=hashlib.sha256(
                            signal.numpy().tobytes()
                        ).hexdigest(),
                        field_sha256=hashlib.sha256(
                            field.numpy().tobytes()
                        ).hexdigest(),
                        field_nodes=sum(
                            len(cells) for cells, _, _ in self.circuit.spatial.groups
                        ),
                    )
                png = self.decoder.render(signal, seed, field)
                with self.condition:
                    if job == self.serial:
                        self.png = png
                        self.last_signal = (signal, seed, field)
                        self.info.update(
                            status="Ready",
                            width=512,
                            height=512,
                            completed_tick=self.tick,
                            image_sha256=hashlib.sha256(png).hexdigest(),
                        )
            except Exception as exc:
                with self.condition:
                    if job == self.serial:
                        self.info.update(status="Unavailable", error=str(exc)[:240])
