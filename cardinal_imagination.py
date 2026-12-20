"""A resident-local predictive model of movement, with explicit imagined and observed states."""

import json
import hashlib
import math
from functools import lru_cache
from pathlib import Path

import snntorch as snn
import torch
from torch.nn import functional as F

PRIOR = (
    Path(__file__).resolve().parent / "artifacts/embodied-action-policy/motion-prior.pt"
)
MOVES = (
    "approach",
    "explore",
    "retreat",
    "forward",
    "back",
    "left",
    "right",
    "swim",
    "sprint",
)


@lru_cache(maxsize=1)
def food_catalog():
    path = PRIOR.with_name("food-imagery.json")
    if not path.is_file():
        return {}
    return {
        name: {
            "nutrition": properties.get("nutrition"),
            "colours": properties.get("colours", []),
        }
        for name, properties in json.loads(path.read_text(encoding="utf8"))[
            "items"
        ].items()
    }


class FoodImagination:
    """Predict relief for an individual food from verified meals, with an uncertain game prior."""

    def __init__(self, catalog=None):
        self.catalog = food_catalog() if catalog is None else catalog
        self.experience = {}
        self.recent = []

    def save(self):
        return {
            "experience": {k: dict(v) for k, v in self.experience.items()},
            "recent": list(self.recent),
        }

    def restore(self, state):
        self.experience = {k: dict(v) for k, v in state.get("experience", {}).items()}
        self.recent = list(state.get("recent", []))[-128:]

    def observe(self, receipt, place=None, affect_change=None):
        from cardinal_food import verified_bite, verified_item

        if not (verified_bite(receipt) or verified_item(receipt)):
            return False
        name = receipt.get("name") or receipt.get("detail")
        key = [receipt.get("session"), receipt["request"]]
        if not name or key in self.recent:
            return False
        material = receipt.get("item", {}).get("material", receipt.get("detail", name))
        if not verified_bite(receipt) and material not in self.catalog:
            return False
        self.recent = (self.recent + [key])[-128:]
        entry = self.experience.setdefault(
            name,
            dict(meals=0, relief=0.0, relief_samples=0, affect=0.0, affect_samples=0),
        )
        entry["meals"] += 1
        if place:
            entry["place"] = place
        before, after = receipt.get("food_before"), receipt.get("food_after")
        if (
            before is not None
            and after is not None
            and 0 <= before < 20
            and before <= after < 20
        ):
            # A full hunger bar censors the magnitude of the effect.
            entry["relief"] += after - before
            entry["relief_samples"] += 1
        if affect_change is not None:
            entry["affect"] += max(-1.0, min(1.0, float(affect_change)))
            entry["affect_samples"] += 1
        return True

    @torch.inference_mode()
    def forecast(self, frame):
        sources = {item: ("memory", None) for item in self.experience}
        for obj in sorted(
            frame.get("objects", []), key=lambda x: -x.get("distance", 0)
        ):
            sources[obj["kind"]] = ("visible", obj)
        hand = frame.get("player_action", {})
        carried = {
            item["name"]: item
            for item in hand.get("items", [])
            if item.get("consumable")
        }
        for item in carried.values():
            if self.catalog.get(item["material"], {}).get("nutrition") is not None:
                sources[item["name"]] = ("inventory", None)
        for item in [] if "items" in hand else hand.get("consumables", []):
            if self.catalog.get(item, {}).get("nutrition") is not None:
                sources[item] = ("inventory", None)
        deficit = max(0.0, min(20.0, 20.0 - frame.get("food", 20)))
        report = {"food_level": 20 - deficit, "alternatives": [], "goal": None}
        if not sources:
            return report
        rows, estimates = [], []
        for name, (source, obj) in sorted(sources.items()):
            entry = self.experience.get(name, {})
            spec = self.catalog.get(carried.get(name, {}).get("material", name), {})
            prior = spec.get("nutrition")
            # Two points is a weak common prior when a portion's nutrition is unknown.
            relief = ((2.0 if prior is None else prior) + entry.get("relief", 0.0)) / (
                1 + entry.get("relief_samples", 0)
            )
            affect = entry.get("affect", 0.0) / (1 + entry.get("affect_samples", 0))
            steps = {
                "inventory": ["select", "eat"],
                "visible": ["approach", "eat"],
                "memory": ["search", "recognise", "eat if found"],
            }[source]
            expense = {"inventory": 0.03, "visible": 0.09, "memory": 0.35}[source]
            if obj:
                expense += min(12.0, obj.get("distance", 0.0)) * 0.018
            row = dict(
                item=name,
                source=source,
                steps=steps,
                witnessed_meals=entry.get("meals", 0),
                expected_food_points=round(min(deficit, relief), 2),
                colours=spec.get("colours", []),
            )
            if entry.get("place"):
                row["remembered_place"] = entry["place"]
            if obj is not None:
                row["position"] = list(obj["position"])
            rows.append(row)
            estimates.append((relief, affect, expense))
        # Compare counterfactual bodily outcomes against doing nothing, whose utility is zero.
        relief, affect, expense = torch.tensor(estimates).T
        values = (deficit / 20.0) * (relief.clamp(max=deficit) / 5.0 + affect) - expense
        for i in values.argsort(descending=True, stable=True).tolist():
            row = dict(**rows[i], value=round(float(values[i]), 4))
            report["alternatives"].append(row)
        if values.max().item() > 0.0:
            report["goal"] = report["alternatives"][0]
        return report


@lru_cache(maxsize=256)
def food_thought_relevance(line):
    """Foreground a private preference only in dialogue about prospective food."""
    from embodied_policy import vector

    cues = (
        "What food are you craving?",
        "Picture the meal you would most like to eat.",
        "What would you like for dinner?",
        "Which snack are you in the mood for?",
    )
    others = (
        "Did you already eat it?",
        "Look at what's in front of you.",
        "How do you feel?",
        "Do you think I'm a good person?",
        "What model are you?",
        "Take one now.",
    )
    q = F.normalize(vector(line), dim=0)

    def peak(lines):
        return max(float(q @ F.normalize(vector(cue), dim=0)) for cue in lines)

    score = peak(cues)
    return score >= 0.42 and score > peak(others) + 0.07


def food_possibility(report):
    """Small model-facing description. No observed event or world handle is asserted."""
    goal = report.get("goal")
    if not goal:
        return {"food_level_out_of_twenty": report["food_level"], "desired_food": None}
    return {
        "desired_food": goal["item"].replace("_", " "),
        "pictured_colours": goal["colours"],
        "source": goal["source"],
        "possible_next_steps": goal["steps"],
        "expected_hunger_points_restored": goal["expected_food_points"],
    }


@torch.inference_mode()
def associate(frame, memories, recent=()):
    """Retrieve complementary episodes for a prospective plan, without creating a new memory."""
    from cardinal_activity import audible_event
    from embodied_policy import vector

    place = frame.get("place", "")
    hand = frame.get("player_action", {})
    held = next(
        (
            i["name"]
            for i in hand.get("items", [])
            if i.get("slot") == hand.get("hotbar", 1) - 1
        ),
        hand.get("held", ""),
    )
    cues = [frame.get("underfoot", ""), held]
    cues.extend(item["name"] for item in hand.get("ground_items", [])[:3])
    cues.extend(item.get("kind") for item in frame.get("objects", [])[:3])
    sound = audible_event(frame)
    sound_tick = sound.get("tick")
    sound_kind = str(sound.get("description") or sound.get("kind") or "").replace(
        "_", " "
    )
    if sound_kind:
        cues.append(sound_kind)
    cues = list(
        dict.fromkeys(str(c).replace("_", " ") for c in cues if c and c != "air")
    )
    scene = ", ".join(filter(None, [place, *cues]))
    distinct = {}
    for index, entry in enumerate(memories[-24:], max(0, len(memories) - 24)):
        text = str(entry.get("text", "")).strip()[:200]
        if text:
            source = dict(
                key=hashlib.blake2s(
                    text.casefold().encode(), digest_size=8
                ).hexdigest(),
                memory_index=index,
                memory_tick=entry.get("tick"),
            )
            distinct[text] = (
                min(1.0, max(float(entry.get("salience", 0)), 0.0)),
                source,
            )
    if not scene or not distinct:
        return None
    lines = list(distinct)
    vectors = F.normalize(torch.stack([vector(line) for line in lines]), dim=1)
    relevance = vectors @ F.normalize(vector(scene), dim=0)
    # A shared building name alone is weak evidence for an old occurrence.
    # Require a relevant foreground cue when one is available. Location-only
    # retrieval requires a closer semantic match than a specific perception.
    if cues:
        matches = vectors @ F.normalize(torch.stack([vector(c) for c in cues]), dim=1).T
        detail = matches.amax(1)
    else:
        detail = relevance
    eligible = detail >= (0.30 if cues else 0.60)
    sources = [entry[1] for entry in distinct.values()]
    combined = (
        0.52 * detail
        + 0.34 * relevance
        + 0.14 * torch.tensor([entry[0] for entry in distinct.values()])
    )
    for i, (text, source) in enumerate(zip(lines, sources)):
        if sound_kind and (
            sound_kind.casefold() in text.casefold()
            or matches[i, cues.index(sound_kind)] >= 0.30
        ):
            source["stimulus_tick"] = sound_tick
            if frame.get("session"):
                source["stimulus_session"] = frame["session"]
        for age, row in enumerate(reversed(recent[-8:])):
            prior = next(
                (
                    s
                    for s in row.get("recall_sources", ())
                    if s.get("key") == source["key"]
                    and s.get("memory_index") == source["memory_index"]
                ),
                None,
            )
            if prior is None:
                continue
            # A new onset of a matching sound can renew an association. A
            # retained frame for that same onset cannot renew it on each plan.
            if "stimulus_tick" in source and (
                prior.get("stimulus_tick"),
                prior.get("stimulus_session"),
            ) != (source["stimulus_tick"], source.get("stimulus_session")):
                break
            combined[i] -= 0.85 * (0.72**age)
            break
    eligible &= combined >= 0.25
    if not eligible.any():
        return None
    combined = combined.masked_fill(~eligible, -torch.inf)
    first = int(combined.argmax())
    indices = [first]
    if len(lines) > 1:
        # Maximal marginal relevance retains useful but distinct second experiences.
        similarity = vectors @ vectors[first]
        scores = (0.6 * combined - 0.4 * similarity).masked_fill(
            similarity > 0.86, -torch.inf
        )
        second = int(scores.argmax())
        if torch.isfinite(scores[second]):
            indices.append(second)
    return dict(
        current_cue=scene,
        recalled_fragments=[lines[i] for i in indices],
        sources=[sources[i] for i in indices],
    )


def features(action, speed, blocked):
    moving = float(action in MOVES)
    speed = min(max(speed, 0.0), 6.0) / 4
    return torch.tensor(
        [1.0, speed, moving, float(blocked), moving * blocked, moving * speed],
        dtype=torch.float32,
    )


class MotorImagination:
    """Online ridge regression learns blocks per second. Private forecasts have no game handles."""

    def __init__(self, prior=None):
        if prior is None and PRIOR.is_file():
            prior = torch.load(PRIOR, map_location="cpu", weights_only=True)
        self.gram = prior["gram"].clone() if prior else torch.eye(6)
        self.rhs = prior["rhs"].clone() if prior else torch.zeros(6)
        self.weight = torch.linalg.solve(self.gram, self.rhs)
        self.latest = None
        self.samples = 0
        self.spikes = 0
        self.error_average = 0.4
        self.detector = snn.Leaky(
            beta=0.60, threshold=1.0, reset_mechanism="subtract", reset_delay=False
        )
        self.membrane = torch.zeros(1)
        self.report = {}
        self.food = FoodImagination()

    def save(self):
        return dict(
            gram=self.gram.clone(),
            rhs=self.rhs.clone(),
            samples=self.samples,
            spikes=self.spikes,
            error_average=self.error_average,
            membrane=self.membrane.clone(),
            food=self.food.save(),
        )

    def restore(self, state):
        if not state:
            return
        self.gram = state["gram"].clone()
        self.rhs = state["rhs"].clone()
        self.weight = torch.linalg.solve(self.gram, self.rhs)
        self.samples = state["samples"]
        self.spikes = state["spikes"]
        self.error_average = state["error_average"]
        self.membrane = state["membrane"].clone()
        self.latest = None
        self.report = {}
        self.food.restore(state.get("food", {}))

    def forecast(self, actions, speed, blocked, steps=2, seconds=0.6, ongoing=None):
        # Each branch starts at the same observed speed. A branch can only update its own predicted speed.
        paths = []
        for action in dict.fromkeys(actions):
            velocity = speed
            distance = 0.0
            for _ in range(steps):
                if action != ongoing:
                    velocity = float(
                        torch.dot(
                            features(action, velocity, blocked), self.weight
                        ).clamp(0, 6)
                    )
                distance += velocity * seconds
            paths.append(
                dict(
                    action=action,
                    distance_blocks=round(distance, 3),
                    estimator="recent velocity"
                    if action == ongoing
                    else "learned motion",
                )
            )
        return paths

    @torch.no_grad()
    def step(self, session, tick, position, action, blocked, measured_speed):
        observed = None
        spike = False
        previous = self.latest
        if previous and previous["session"] == session and tick > previous["tick"]:
            dt = (tick - previous["tick"]) / 20.0
            displacement = math.dist(position, previous["position"])
            if 0.15 <= dt <= 2.0 and displacement <= 6.0 * dt + 0.15:
                measured_speed = min(displacement / dt, 6.0)
                error = abs(measured_speed - previous["expected"])
                # Integrate unexpected motion over time. A teleport or disconnected interval cannot train a transition.
                current = max(0.0, error - self.error_average) / (
                    self.error_average + 0.35
                )
                fired, self.membrane = self.detector(
                    torch.tensor([min(current, 2.0)]), self.membrane
                )
                spike = bool(fired.item())
                self.spikes += int(spike)
                self.error_average = 0.94 * self.error_average + 0.06 * error
                x = previous["x"]
                self.gram.mul_(0.992).add_(torch.outer(x, x)).diagonal().add_(0.008)
                self.rhs.mul_(0.992).add_(x * measured_speed)
                self.weight = torch.linalg.solve(self.gram, self.rhs)
                self.samples += 1
                observed = dict(
                    action=previous["action"],
                    seconds=round(dt, 3),
                    predicted_blocks=round(previous["expected"] * dt, 3),
                    actual_blocks=round(displacement, 3),
                    surprise_spike=spike,
                )
        ongoing = previous["action"] if observed else None
        x = features(action, measured_speed, blocked)
        # Persistence won on uninterrupted, held-out walks. The fitted model evaluates changes of action.
        expected = (
            measured_speed
            if action == ongoing
            else float(torch.dot(x, self.weight).clamp(0, 6))
        )
        self.latest = dict(
            session=session,
            tick=tick,
            position=tuple(position),
            x=x,
            expected=expected,
            action=action,
        )
        self.report = dict(
            horizon_seconds=1.2,
            alternatives=self.forecast(
                [action, "rest", "explore"], measured_speed, blocked, ongoing=ongoing
            ),
            mean_recent_error_blocks_per_second=round(self.error_average, 3),
            last_observation=observed,
            observed_transitions=self.samples,
            surprise_spikes=self.spikes,
        )
        return spike
