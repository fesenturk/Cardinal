"""Run the embodied Cardinal-M resident on JET and resume its life from an atomic snapshot."""

import argparse
from contextvars import ContextVar
import hashlib
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
import math
import os
import random
from pathlib import Path
import re
import tempfile
import time
import urllib.request

import torch
from cardinal_brain import ACTIONS, ResidentBrain


WIDTH = 16
MOVE = dict(north=(0, -1), south=(0, 1), east=(1, 0), west=(-1, 0))
PLACES = {
    "drinking fountain": (7, 7),
    "wooden bench": (8, 8),
    "pear tree": (5, 8),
    "wicker basket": (9, 8),
    "Mara": (8, 7),
    "greenhouse door": (11, 9),
}
WALLS = {(x, 4) for x in range(3, 10)} | {(11, y) for y in range(4, 9)}
COVER = {(x, y) for x in range(8, 11) for y in range(8, 11)}
MOTOR_PRIOR = (
    Path(__file__).resolve().parent / "artifacts/cardinal-world/motor-prior.pt"
)
MODEL_DIR = Path(__file__).resolve().parent / "artifacts/cardinal-m"


@lru_cache(maxsize=1)
def chat_vocabulary():
    from balanced_tokenizer import Tokenizer

    return Tokenizer.load(MODEL_DIR / "tokenizer.json"), json.loads(
        (MODEL_DIR / "lexical.json").read_text()
    )["roles"]


@lru_cache(maxsize=512)
def token_count(tokenizer, text):
    return len(tokenizer.encode(text))


def chat_length(messages):
    from cardinal_profile import chat_messages

    tok, roles = chat_vocabulary()
    return (
        sum(
            len(roles[m["role"]]) + token_count(tok, m["content"]) + len(roles["end"])
            for m in chat_messages(messages)
        )
        + len(roles["assistant"])
        + len(roles["gen"])
    )


def clamp(x):
    return max(0.0, min(1.0, x))


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def offset(p, direction):
    dx, dy = MOVE[direction]
    return p[0] + dx, p[1] + dy


def clear(p):
    return 0 < p[0] < WIDTH - 1 and 0 < p[1] < WIDTH - 1 and p not in WALLS


@dataclass
class Courtyard:
    seed: int = 42
    tick: int = 0
    pos: tuple = (7, 8)
    thirst: float = 0.88
    hunger: float = 0.24
    fatigue: float = 0.23
    wetness: float = 0.18
    pears: int = 4
    scarf: str = "wooden bench"
    visited: list = field(default_factory=list)

    def sees(self, point):
        dx, dy = point[0] - self.pos[0], point[1] - self.pos[1]
        steps = max(abs(dx), abs(dy))
        if steps > 2:
            return False
        return all(
            (self.pos[0] + round(dx * i / steps), self.pos[1] + round(dy * i / steps))
            not in WALLS
            for i in range(1, steps)
        )

    def weather(self):
        hour = (8 + self.tick / 12) % 24
        light = clamp(math.sin((hour - 6) * math.pi / 12))
        rain = clamp(0.53 + 0.44 * math.cos((self.tick + self.seed % 31) / 17))
        return light, rain, 11.0 + 9 * light - 3 * rain

    def nearby(self):
        return {k: v for k, v in PLACES.items() if self.sees(v)}

    def available(self):
        actions = [name for name in MOVE if clear(offset(self.pos, name))]
        if distance(self.pos, PLACES["drinking fountain"]) <= 1:
            actions.append("drink")
        if self.pears and distance(self.pos, PLACES["pear tree"]) <= 1:
            actions.append("eat")
        return actions + ["rest", "wait"]

    def view(self):
        light, rain, temp = self.weather()
        where = "under the awning" if self.pos in COVER else "in the open courtyard"
        sky = "Rain is falling." if rain > 0.50 else "The sky is clearing."
        seen = []
        for name, (x, y) in self.nearby().items():
            dx, dy = x - self.pos[0], y - self.pos[1]
            parts = [
                word
                for n, word in (
                    (-dy, "north"),
                    (dy, "south"),
                    (dx, "east"),
                    (-dx, "west"),
                )
                if n > 0
            ]
            seen.append(f"{name} {'-'.join(parts) if parts else 'beside you'}")
        time = "It is daylight." if light > 0.18 else "The light is dim."
        return (
            f"You are {where}. {time} {sky} You see "
            + (", ".join(seen) or "an empty path")
            + "."
        )

    def sensors(self, discomfort=0.0, relief=0.0):
        light, rain, temp = self.weather()
        near = self.nearby()
        return dict(
            thirst=self.thirst,
            hunger=self.hunger,
            fatigue=self.fatigue,
            wetness=self.wetness,
            cold=clamp((17 - temp) / 12 + 0.65 * self.wetness),
            rain=rain,
            daylight=light,
            cover=float(self.pos in COVER),
            water=float("drinking fountain" in near),
            food=float("pear tree" in near and self.pears > 0),
            company=float("Mara" in near),
            novelty=1 / (1 + self.visited.count(self.pos)),
            eastward=self.pos[0] / 15,
            northward=1 - self.pos[1] / 15,
            discomfort=clamp(discomfort),
            relief=clamp(relief),
        )

    def burden(self):
        return (
            0.42 * self.thirst**2
            + 0.19 * self.hunger**2
            + 0.22 * self.fatigue**2
            + 0.17 * self.wetness**2
        )

    def advance(self, action):
        if action not in self.available():
            raise ValueError(f"Unavailable action {action!r}")
        before = self.burden()
        if action in MOVE:
            self.pos = offset(self.pos, action)
        self.visited.append(self.pos)
        self.thirst = clamp(
            self.thirst + 0.016 + 0.01 * (action in MOVE) - 0.76 * (action == "drink")
        )
        self.hunger = clamp(self.hunger + 0.009 - 0.50 * (action == "eat"))
        self.fatigue = clamp(
            self.fatigue + 0.035 * (action in MOVE) - 0.14 * (action == "rest")
        )
        self.pears -= int(action == "eat")
        self.tick += 1
        light, rain, _ = self.weather()
        self.wetness = clamp(
            self.wetness
            + (0.075 * rain if self.pos not in COVER else 0.0)
            - 0.022
            - 0.016 * light
        )
        experiences = {
            "drink": "You drink cool water from the fountain.",
            "eat": "You pick and eat a ripe pear.",
            "rest": "You stop to rest your legs.",
            "wait": "You wait and listen.",
        }
        events = [experiences.get(action, f"You walk {action} along the path.")]
        if self.tick == 1 and self.sees(PLACES["wooden bench"]):
            events.append("You notice Mara's green scarf on the wooden bench.")
        if self.tick == 2:
            self.scarf = "wicker basket"
            if self.sees(PLACES["wooden bench"]) and self.sees(PLACES["wicker basket"]):
                events.append(
                    "You see Mara lift her green scarf from the bench and put it in the wicker basket."
                )
        return 2.5 * (before - self.burden()), events


def words(text):
    return {w.casefold() for w in re.findall(r"[^\W\d_]+", text) if len(w) > 3}


COMMON_WORDS = set(
    "what where when then that this would could about your have with just there here will know want some something words says please".split()
)


def dialogue_prompt(name, scene, body, line, speaker, memories=(), previous=""):
    system = "Write one short spoken reply for the named character in this scene. Use ordinary conversation."
    facts = [f"Character: {name}.", f"Setting: {scene}", f"Body and mood: {body}"]
    if memories:
        facts.append("Earlier: " + " ".join(memories))
    if previous:
        facts.append("Previous exchange: " + previous)
    facts.append(f"{speaker}: {line}" if speaker else line)
    facts.append(name + ":")
    return [
        dict(role="system", content=system),
        dict(role="user", content="\n".join(facts)),
    ]


def voice_messages(resident, scene, line, speaker=None, *, recall=True):
    """Give the speaker witnessed facts and current sensations without replaying unrelated answers."""
    scene += " People here know you as Cardinal."
    memories = resident.recall(line, relevant_only=True) if recall else []
    followup = bool(
        re.search(
            r"\b(you said|did you say|your last|mean by that|what about that|why so|why is that|what do you mean|where did you see it)\b",
            line,
            re.I,
        )
        or line.strip().lower().strip("?!.,") in {"why", "how come", "and then"}
    )
    body = resident.brain.sensations()
    if resident.brain.injury.signal >= 0.08 and resident.last_injury.get("cause"):
        body += " You remember a recent " + resident.last_injury["cause"] + "."
    previous = ""
    if followup and speaker:
        from cardinal_dialogue import exchanges

        recent = exchanges(resident, speaker)
        if recent:
            previous = f"{speaker}: {recent[-1][0]} You: {recent[-1][1]}"
    message = dialogue_prompt(
        "Cardinal", scene, body, line, speaker, memories, previous
    )
    if chat_length(message) > 900:
        message = dialogue_prompt("Cardinal", scene, body, line, speaker)
    if chat_length(message) > 1016:
        raise ValueError("The current dialogue fills the checkpoint context.")
    return message


def staged_contact(line):
    # Only explicit standalone stage directions have physical effects in the text courtyard.
    m = re.fullmatch(
        r"\*\s*i\s+(bite|hit|bump into)\s+(?:cardinal(?:['’]?s)?|you|your)(?:\s+(?:arm|hand|shoulder|leg))?[.!]?\s*\*",
        line.strip(),
        re.I,
    )
    if m:
        return ("bite", 0.45) if m[1].lower() == "bite" else ("hit", 0.28)
    if re.fullmatch(
        r"\*\s*cardinal (?:trips and falls|falls down|falls)[.!]?\s*\*",
        line.strip(),
        re.I,
    ):
        return "fall", 0.40
    return None


def fit_motor_prior(path=MOTOR_PRIOR, seed=811, samples=320):
    """Fit a rate readout to witnessed body changes, with independent validation transitions."""
    brain = ResidentBrain(42)
    rng = random.Random(seed)
    train, valid = {}, {}
    for action in ACTIONS:
        features, targets = [], []
        for _ in range(samples):
            pos = rng.choice(
                list(PLACES.values()) + [(7, 8), (8, 9), (6, 7), (10, 8), (7, 6)]
            )
            w = Courtyard(
                seed=rng.randrange(10000),
                tick=rng.randrange(288),
                pos=pos,
                thirst=rng.random(),
                hunger=rng.random(),
                fatigue=rng.random(),
                wetness=rng.random(),
            )
            if action == "drink":
                w.pos = rng.choice([(7, 7), (7, 8), (6, 7), (7, 6)])
            if action == "eat":
                w.pos = rng.choice([(5, 8), (5, 7), (6, 8), (4, 8)])
            if action not in w.available():
                continue
            brain.rates.zero_()
            rates = brain.sense(w.sensors())
            features.append(rates / rates.norm().clamp_min(1.0))
            reward, _ = w.advance(action)
            targets.append(reward)
        cut = len(targets) * 4 // 5
        x, y = (
            torch.stack(features).double(),
            torch.tensor(targets, dtype=torch.float64),
        )
        if cut < 30:
            raise ValueError(
                "Insufficient physical transitions to calibrate the motor circuit"
            )
        # Solve the regularized minimum-squares fit in double precision on CPU.
        coef = torch.linalg.solve(
            x[:cut].T @ x[:cut] + 0.018 * torch.eye(x.shape[1], dtype=x.dtype),
            x[:cut].T @ y[:cut],
        )
        brain.action_values[ACTIONS.index(action)].copy_(coef.float())
        train[action] = cut
        valid[action] = dict(
            count=len(y) - cut,
            mae=float((x[cut:] @ coef - y[cut:]).abs().mean()),
            constant_mae=float((y[:cut].mean() - y[cut:]).abs().mean()),
        )
    payload = dict(
        version=1,
        brain_seed=42,
        weights=brain.action_values,
        seed=seed,
        training=train,
        validation=valid,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(payload, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return payload


class Resident:
    def __init__(self, seed=42):
        self.world = Courtyard(seed=seed)
        # Residents share the initial sensory organization used for the bodily calibration.
        # Ongoing rates, learned action values and personal experiences belong to one resident.
        self.brain = ResidentBrain(42)
        if MOTOR_PRIOR.is_file():
            prior = torch.load(MOTOR_PRIOR, map_location="cpu", weights_only=True)
            if prior["version"] != 1 or prior["brain_seed"] != 42:
                raise ValueError("Unexpected motor calibration")
            self.brain.action_values.copy_(prior["weights"])
        self.memory = []
        self.dialogue = []
        self.speech_receipts = {}
        self.last_request = {}
        self.processed = {}
        self.minecraft_clock = {}
        self.last_injury = {}
        self.last_meal = {}
        self.avatar_memory = {}
        self.relationships = {}
        self.connectome_state = {}
        self.brain.sense(self.world.sensors())

    def remember(self, text, salience):
        self.memory.append(
            dict(tick=self.world.tick, text=text, salience=float(salience))
        )

    def record_speech(self, speaker, question, reply, model):
        if speaker:
            self.dialogue.append((speaker, question))
        self.dialogue.append(("You", reply))
        receipt = {
            "model": model,
            "sha256": hashlib.sha256(reply.encode()).hexdigest(),
            "speaker": speaker,
        }
        self.speech_receipts[len(self.dialogue) - 1] = receipt
        return receipt

    def social_contact(self, person, cue, strength=1.0):
        self.brain.affect.receive(cue, strength)
        if not person:
            return
        bond = self.relationships.setdefault(
            person.casefold(), {"exchanges": 0, "rapport": 0.0}
        )
        if cue != "impact":
            bond["exchanges"] += 1
        impulse = {
            "conversation": 0.018,
            "invitation": 0.13,
            "reassurance": 0.10,
            "boundary": -0.04,
            "hostility": -0.29,
            "impact": -0.48,
        }[cue] * strength
        previous = bond["rapport"]
        bond["rapport"] = previous + impulse * (
            (1 - previous) if impulse >= 0 else (1 + previous)
        )

    def hear_social(self, person, appraisal):
        """Integrate the encoder's continuous appraisal as sensory input from this person."""
        reward, loss, threat = appraisal.unbind()
        affect = self.brain.affect
        change = torch.stack(
            (
                0.38 * reward - 0.22 * threat,
                0.42 * threat + 0.20 * loss - 0.18 * reward,
                0.10 * reward - 0.08 * threat,
                0.24 * threat,
            )
        )
        affect.level.add_(
            torch.where(change >= 0, 1 - affect.level, affect.level) * change
        )
        affect.appraisal.add_((1 - affect.appraisal) * appraisal)
        bond = self.relationships.setdefault(
            person.casefold(), {"exchanges": 0, "rapport": 0.0}
        )
        bond["exchanges"] += 1
        impulse = float(0.20 * reward - 0.24 * threat)
        previous = bond["rapport"]
        bond["rapport"] = previous + impulse * (
            1 - previous if impulse >= 0 else 1 + previous
        )

    def recall(self, query, *, relevant_only=False):
        terms = words(query)
        if relevant_only:
            terms -= COMMON_WORDS

        def score(item):
            age = self.world.tick - item["tick"]
            overlap = len(terms & words(item["text"]))
            return 1.5 * overlap + 1 / (1 + 0.15 * age) + min(1.0, item["salience"])

        indices = range(len(self.memory))
        if relevant_only:
            indices = [i for i in indices if terms & words(self.memory[i]["text"])]
        top = sorted(indices, key=lambda i: (score(self.memory[i]), i), reverse=True)[
            :3
        ]
        return [self.memory[i]["text"] for i in sorted(top)]

    def messages(self, task, speaking):
        w = self.world
        if speaking:
            return voice_messages(self, w.view(), task)
        recalls = self.recall(task)
        parts = [w.view(), self.brain.sensations()]
        if recalls:
            parts.append(
                "What you remember, in the order it happened:\n" + "\n".join(recalls)
            )
        values = self.brain.values(self.brain.rates, w.available())
        best = max(values, key=values.get)
        if values[best] > 0.06 and max(values.values()) - min(values.values()) > 0.045:
            parts.append(f"From experience, you feel an inclination to {best}.")
        parts.append(task)
        return [
            {
                "role": "system",
                "content": "You live in the courtyard. You can walk around it, speak to the people nearby, drink at the fountain, eat ripe fruit and rest. Tell others what you see, feel or remember in your own words.",
            },
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    def act(self, generate, *, motor=True):
        available = self.world.available()
        task = (
            "Choose your next action. Answer with exactly one word from this list: "
            + ", ".join(available)
            + "."
        )
        messages = self.messages(task, False)
        raw = generate(messages, 12)
        return self.execute(raw, messages, motor=motor)

    def execute(self, raw, messages, *, motor=True):
        available = self.world.available()
        choice = raw.strip().strip(" .!?\n\t*`'\"").casefold()
        accepted = choice in available
        intent = choice if accepted else "wait"
        values = self.brain.values(self.brain.rates, available)
        # A voluntary intent has an advantage. Learned bodily relief can outweigh it.
        action = (
            max(
                available,
                key=lambda name: values[name] + (0.12 if name == intent else 0.0),
            )
            if motor
            else intent
        )
        before = self.brain.rates.clone()
        sensations = self.brain.sensations()
        reward, events = self.world.advance(action)
        self.brain.injury.elapse(300)
        after = self.brain.sense(self.world.sensors(max(-reward, 0), max(reward, 0)))
        error = self.brain.learn(before, action, reward, after, self.world.available())
        for event in events:
            self.remember(event, max(abs(error), 0.65 if "scarf" in event else 0.05))
        return dict(
            tick=self.world.tick,
            kind="action",
            sensations=sensations,
            choices=available,
            prompt=messages,
            generated=raw,
            accepted=accepted,
            executed=action,
            motor_values=values,
            events=events,
            reward=reward,
            td_error=error,
            thirst=self.world.thirst,
            neural_mean_change=float((after - before).abs().mean()),
        )

    def apply_contact(self, line):
        contact = staged_contact(line)
        if contact:
            cause, strength = contact
            self.brain.injury.receive(strength)
            self.brain.sense(self.world.sensors())
            self.last_injury = dict(
                cause=cause, input=strength, **self.brain.injury.summary()
            )
            self.remember(
                f"You felt a {cause} in the courtyard and recoiled.", strength
            )
        return contact

    def previous_social_line(self, speaker):
        return next(
            (
                words
                for name, words in reversed(self.dialogue[-8:])
                if name.casefold() == speaker.casefold()
            ),
            "",
        )

    def speak(
        self, speaker, line, generate, *, apply_stage=True, neuro=None, endpoint=None
    ):
        if not speaker.strip() or not line.strip():
            raise ValueError("Supply a speaker name and a line of dialogue.")
        if apply_stage:
            self.apply_contact(line)
        from cardinal_dialogue import free_speech, speech_context
        from cardinal_regulation import semantic_appraisal, regulating

        self.hear_social(
            speaker,
            semantic_appraisal(
                line, addressed=True, context=self.previous_social_line(speaker)
            ),
        )
        frame = dict(
            place="courtyard", surroundings=[self.world.view()], neuro=neuro or {}
        )
        measure = endpoint.measure if endpoint else chat_length
        limit = endpoint.context_window if endpoint else 1024
        messages, social = speech_context(
            self,
            frame,
            line,
            speaker,
            measure,
            name=endpoint.name if endpoint else "Cardinal",
            context_limit=limit,
        )
        remaining = limit - measure(messages)
        if remaining < 8:
            raise ValueError(
                "The current utterance and immediate surroundings fill the language model's context."
            )
        from cardinal_identity_context import spoken_identity

        budget = min(88 if endpoint or generate is cardinal_chat else 64, remaining)
        messages, social = spoken_identity(
            messages,
            (neuro or {}).get("self_identity"),
            line,
            social,
            measure,
            limit - budget,
        )
        with regulating(frame):
            if endpoint or generate is cardinal_chat:
                source = endpoint.speech if endpoint else cardinal_stream
                answer = "".join(free_speech(source, messages, budget, social)).strip()
            else:
                answer = generate(messages, budget).strip()
        if not answer:
            raise ValueError("The model returned an empty reply.")
        self.record_speech(
            speaker, line, answer, endpoint.model if endpoint else "Cardinal-M"
        )
        self.remember(f'{speaker} said, "{line}"', 0.40)
        return dict(
            tick=self.world.tick,
            kind="speech",
            heard=line,
            prompt=messages,
            generated=answer,
        )

    def update_connectome(self, snapshot):
        """Keep the newest circuit when speech, body and mental saves overlap."""
        if not snapshot:
            return False
        current = self.connectome_state
        if current and current.get("atlas") == snapshot.get("atlas"):

            def version(state):
                plans = state.get("resident_plans") or ()
                return state.get("steps", 0), plans[-1].get(
                    "revision", 0
                ) if plans else 0

            if version(snapshot) < version(current):
                return False
        self.connectome_state = snapshot
        return True

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            version=3,
            world=asdict(self.world),
            brain=self.brain.state_dict(),
            memory=self.memory,
            dialogue=self.dialogue,
            speech_receipts=self.speech_receipts,
            last_request=self.last_request,
            processed=self.processed,
            minecraft_clock=self.minecraft_clock,
            last_injury=self.last_injury,
            last_meal=self.last_meal,
            avatar_memory=self.avatar_memory,
            relationships=self.relationships,
            connectome_state=self.connectome_state,
        )
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            torch.save(payload, temp)
            # Windows readers can briefly hold the previous checkpoint open.
            for attempt in range(9):
                try:
                    temp.replace(path)
                    break
                except PermissionError as exc:
                    if (
                        getattr(exc, "winerror", None) not in (5, 32, 33)
                        or attempt == 8
                    ):
                        raise
                    time.sleep(min(0.02 * 2**attempt, 0.25))
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["version"] not in (1, 2, 3):
            raise ValueError("Unrecognized resident snapshot")
        resident = cls(data["world"]["seed"])
        resident.world = Courtyard(**data["world"])
        brain = data["brain"]
        if data["version"] == 1:
            brain = {**brain, "injury.traces": torch.zeros(2)}
        if data["version"] < 3 and "affect.level" not in brain:
            brain = {**brain, "affect.level": resident.brain.affect.level.clone()}
        brain.setdefault("affect.appraisal", torch.zeros(3))
        resident.brain.load_state_dict(brain, strict=True)
        resident.memory, resident.dialogue = data["memory"], data["dialogue"]
        resident.speech_receipts = data.get("speech_receipts", {})
        resident.last_request = data.get("last_request", {})
        resident.minecraft_clock = data.get("minecraft_clock", {})
        resident.last_injury = data.get("last_injury", {})
        resident.last_meal = data.get("last_meal", {})
        resident.avatar_memory = data.get("avatar_memory", {})
        resident.relationships = data.get("relationships", {})
        resident.connectome_state = data.get("connectome_state", {})
        resident.processed = data.get("processed", {})
        if resident.last_request:
            resident.processed.setdefault(
                resident.last_request["id"], resident.last_request
            )
        return resident


def native_messages(messages, social):
    if social and social.get("compact_native") and messages[-1]["role"] == "user":
        return [messages[-1]]
    return messages


INFERENCE_WORKLOAD = ContextVar("resident_inference_workload", default="interactive")


def expect_player():
    """Notify the local decoder while the game is still processing the player's words."""
    request = urllib.request.Request(
        "http://127.0.0.1:8083/v1/cardinal/expect-player", data=b""
    )
    try:
        with urllib.request.urlopen(request, timeout=0.4):
            pass
    except OSError:
        pass


def checkpoint_request(
    messages, budget, stream, options=None, social=None, *, speculative=False
):
    from cardinal_regulation import CURRENT

    trial = os.environ.get("CARDINAL_TRIAL_CHECKPOINT")
    workload = INFERENCE_WORKLOAD.get()
    priority = os.environ.get("CARDINAL_INFERENCE_WORKLOAD") or workload
    if priority == "playtest":
        # A private visitor shares the ordinary initiative queue. A real player
        # still goes first, and speculative planning retains its lower priority.
        priority = "initiative" if workload == "interactive" else workload
    return urllib.request.Request(
        "http://127.0.0.1:8083/v1/chat/completions",
        data=json.dumps(
            dict(
                model="Cardinal-M",
                messages=native_messages(messages, social),
                temperature=social.get("temperature", 0.62) if social else 0,
                top_p=0.89,
                seed=social["seed"] if social else 42,
                max_tokens=budget,
                stream=stream,
                metadata={
                    "cardinal_mode": "checkpoint",
                    "observation_choices": options,
                    "resident_speech": social,
                    "resident_brain": CURRENT.get(),
                    "cardinal_priority": priority,
                    **(
                        {"yield_to_player": True}
                        if (options or speculative)
                        and priority in ("background", "initiative")
                        else {}
                    ),
                    **({"cardinal_trial_checkpoint": trial} if trial else {}),
                },
            )
        ).encode(),
        headers={"Content-Type": "application/json"},
    )


def cardinal_chat(messages, budget, *, social=None, speculative=False, timings=None):
    with urllib.request.urlopen(
        checkpoint_request(
            messages, budget, False, social=social, speculative=speculative
        ),
        timeout=240,
    ) as response:
        result = json.load(response)
    if result.get("model") != "Cardinal-M" or result.get(
        "cardinal_trial_checkpoint"
    ) != os.environ.get("CARDINAL_TRIAL_CHECKPOINT"):
        raise RuntimeError(
            "The simulation received a reply from a different checkpoint"
        )
    if timings is not None:
        timings.update(
            {
                k: v
                for k, v in (result.get("timings") or {}).items()
                if k
                in (
                    "queue_ms",
                    "first_token_ms",
                    "generation_ms",
                    "prompt_tokens",
                    "completion_tokens",
                )
            }
        )
    return result["choices"][0]["message"]["content"]


def cardinal_stream(messages, budget, options=None, *, social=None):
    finished = False
    with urllib.request.urlopen(
        checkpoint_request(messages, budget, True, options, social), timeout=240
    ) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                if not finished:
                    raise RuntimeError("The stream ended before a completion.")
                return
            entry = json.loads(data)
            if (
                entry.get("model") != "Cardinal-M"
                or "error" in entry
                or entry.get("cardinal_trial_checkpoint")
                != os.environ.get("CARDINAL_TRIAL_CHECKPOINT")
            ):
                raise RuntimeError("Cardinal-M returned an invalid speech stream.")
            choice = entry["choices"][0]
            finished = choice.get("finish_reason") is not None
            piece = choice.get("delta", {}).get("content")
            if piece:
                yield piece
    raise RuntimeError("The speech stream was interrupted.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--state", type=Path, default=Path("artifacts/cardinal-world/resident.pt")
    )
    cli.add_argument("--steps", type=int, default=0)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--say")
    cli.add_argument("--speaker", default="Mara")
    cli.add_argument(
        "--demo",
        action="store_true",
        help="Run the recorded two-tick visit on a fresh resident.",
    )
    cli.add_argument(
        "--fit-motor",
        action="store_true",
        help="Calibrate the bodily action values from independent physical transitions.",
    )
    a = cli.parse_args()
    if a.steps < 0 or (a.demo and a.state.exists()):
        cli.error("Use nonnegative steps and a new state path for the demonstration.")
    torch.set_num_threads(1)
    if a.fit_motor or not MOTOR_PRIOR.is_file():
        fit_motor_prior()
    r = Resident.load(a.state) if a.state.exists() else Resident(a.seed)
    records = []

    def record(row):
        r.save(a.state)
        records.append(row)
        with a.state.with_suffix(".jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{row['kind']} {row['tick']}: {row['generated']}", flush=True)

    if a.demo:
        record(
            r.speak(
                "Mara",
                "I am nervous about meeting the new gardeners. Would you walk over with me?",
                cardinal_chat,
            )
        )
    for _ in range(2 if a.demo else a.steps):
        record(r.act(cardinal_chat))
    if a.demo:
        r = Resident.load(a.state)
        record(
            r.speak(
                "Mara", "Where did I put my green scarf most recently?", cardinal_chat
            )
        )
    if a.say:
        record(r.speak(a.speaker, a.say, cardinal_chat))
    if not records:
        print(r.world.view(), r.brain.sensations())
