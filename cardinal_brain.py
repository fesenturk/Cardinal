"""A per-resident PyTorch rate network for bodily sensations and experience-based action values."""

import math
import torch
from torch import nn


ACTIONS = ("north", "south", "east", "west", "drink", "eat", "rest", "wait")
SENSORS = (
    "thirst",
    "hunger",
    "fatigue",
    "wetness",
    "cold",
    "rain",
    "daylight",
    "cover",
    "water",
    "food",
    "company",
    "novelty",
    "eastward",
    "northward",
    "discomfort",
    "relief",
)
GROUPS = (
    "thirst",
    "hunger",
    "effort",
    "cold",
    "place",
    "objects",
    "distress",
    "relief",
    "social",
    "novelty",
)
TUNING = (
    {"thirst": 1.3},
    {"hunger": 1.3},
    {"fatigue": 1.3},
    {"cold": 0.9, "wetness": 0.45},
    {"daylight": 0.25, "cover": 0.45, "eastward": 0.2, "northward": 0.2},
    {"water": 0.55, "food": 0.55},
    {"discomfort": 0.9, "cold": 0.25, "thirst": 0.25},
    {"relief": 1.2},
    {"company": 1.1},
    {"novelty": 1.2},
)


class Nociception(nn.Module):
    """Dimensionless fast and lingering injury signals. Times are simulated seconds."""

    def __init__(self):
        super().__init__()
        self.register_buffer("traces", torch.zeros(2))

    @property
    def signal(self):
        fast, slow = self.traces.unbind()
        return float(fast + (1 - fast) * slow)

    @torch.no_grad()
    def receive(self, strength):
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Injury input must be finite and between zero and one")
        excitation = self.traces.new_tensor([strength, 0.45 * strength**1.5])
        self.traces.add_((1 - self.traces) * excitation).clamp_(0, 1)

    @torch.no_grad()
    def elapse(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Elapsed simulation time must be finite and nonnegative")
        self.traces.mul_(
            self.traces.new_tensor([2 ** (-seconds / 2), 2 ** (-seconds / 30)])
        )

    def summary(self):
        return dict(
            fast=float(self.traces[0]),
            soreness=float(self.traces[1]),
            signal=self.signal,
        )


class AffectCircuit(nn.Module):
    """Four bounded rates with opponent responses and different recovery times."""

    names = ("warmth", "unease", "curiosity", "startle")
    resting = (0.28, 0.08, 0.32, 0.03)
    cues = {
        "conversation": (0.04, -0.025, 0.12, 0.0),
        "invitation": (0.31, -0.13, 0.17, -0.04),
        "reassurance": (0.26, -0.2, 0.04, -0.15),
        "boundary": (-0.08, 0.18, -0.06, 0.05),
        "hostility": (-0.30, 0.48, -0.14, 0.28),
        "impact": (-0.16, 0.72, -0.20, 0.94),
        "novel sound": (0.0, 0.06, 0.36, 0.20),
    }

    def __init__(self):
        super().__init__()
        self.register_buffer("level", torch.tensor(self.resting))
        self.register_buffer("appraisal", torch.zeros(3))

    @torch.no_grad()
    def receive(self, cue, strength=1.0):
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Affect cue strength must be between zero and one")
        change = self.level.new_tensor(self.cues[cue]) * strength
        self.level.add_(torch.where(change >= 0, 1 - self.level, self.level) * change)
        impulse = {
            "invitation": (0.52, 0, 0),
            "reassurance": (0.62, 0, 0),
            "conversation": (0.07, 0, 0),
            "boundary": (0, 0.26, 0),
            "hostility": (0, 0.55, 0.48),
            "impact": (0, 0.24, 0.55),
        }.get(cue, (0, 0, 0))
        self.appraisal.add_(
            (1 - self.appraisal) * self.appraisal.new_tensor(impulse) * strength
        )

    @torch.no_grad()
    def elapse(self, seconds, social=0.0, novelty=0.0, pain=0.0, pathways=None):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Elapsed affect time must be finite and nonnegative")
        target = self.level.new_tensor(self.resting)
        target += self.level.new_tensor(
            (0.09 * social - 0.10 * pain, 0.42 * pain, 0.19 * novelty, 0.12 * pain)
        )
        if pathways:
            # Bounded modulation of the emotional recovery target. Physical injury
            # itself is written only by accepted body events and its receptor decay.
            activity = [
                0.5 * (pathways[name]["fly"] + pathways[name]["human"])
                for name in self.names
            ]
            target += self.level.new_tensor(activity) * self.level.new_tensor(
                (0.10, 0.12, 0.10, 0.08)
            )
        retention = torch.exp2(
            -seconds / self.level.new_tensor((150.0, 42.0, 28.0, 3.5))
        )
        self.level.copy_(torch.lerp(target.clamp(0, 1), self.level, retention))
        self.appraisal.mul_(
            torch.exp2(-seconds / self.appraisal.new_tensor((12.0, 35.0, 10.0)))
        )

    def summary(self):
        return dict(zip(self.names, self.level.tolist()))

    def description(self):
        warmth, unease, curiosity, startle = self.level.tolist()
        if startle > 0.30:
            return "You're startled and need a breath."
        if unease > 0.33:
            return "You're wary and would like a little room."
        if warmth > 0.47:
            return "You feel warm toward your company and inclined to open up."
        if curiosity > 0.49:
            return "You're curious about what they have to say."
        return "You feel fairly at ease."


class ResidentBrain(nn.Module):
    """Ten functional populations with 20 excitatory and five inhibitory units each."""

    def __init__(self, seed=42):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        n = len(GROUPS) * 25
        sensory = torch.zeros(n, len(SENSORS))
        for group, weights in enumerate(TUNING):
            for name, strength in weights.items():
                sensory[group * 25 : (group + 1) * 25, SENSORS.index(name)] = (
                    strength * (0.8 + 0.4 * torch.rand(25, generator=rng))
                )
        group_id = torch.arange(n) // 25
        local = group_id[:, None] == group_id[None, :]
        connection = torch.rand(n, n, generator=rng) < (0.05 + local.float() * 0.35)
        sign = torch.where(torch.arange(n) % 25 < 20, 1.0, -3.0)
        recurrent = torch.rand(n, n, generator=rng) * connection * sign[None, :]
        recurrent.fill_diagonal_(0.0)
        recurrent /= recurrent.abs().sum(1, keepdim=True).clamp_min(1.0)
        self.register_buffer("sensory", sensory)
        self.register_buffer("recurrent", recurrent)
        self.register_buffer("rates", torch.zeros(n))
        self.register_buffer("action_values", torch.zeros(len(ACTIONS), n))
        self.register_buffer("eligibility", torch.zeros_like(self.action_values))
        self.injury = Nociception()
        self.affect = AffectCircuit()
        self.central_nociception = 0.0

    @torch.no_grad()
    def sense(self, sensors):
        x = torch.tensor([sensors[name] for name in SENSORS], dtype=torch.float32)
        if not torch.isfinite(x).all() or not ((x >= 0) & (x <= 1)).all():
            raise ValueError("Each sensory input must be finite and in [0,1]")
        idx = SENSORS.index("discomfort")
        x[idx] = 1 - (1 - x[idx]) * (1 - self.injury.signal)
        drive = 3.5 * (self.sensory @ x) - 1.65
        # Maintain the original sensory tuning at rest. Departures from baseline feed
        # social attention, novelty, and defensive readiness back into the rate network.
        affect = self.affect
        warmth, unease, curiosity, startle = (
            affect.level - affect.level.new_tensor(affect.resting)
        ).unbind()
        groups = drive.view(len(GROUPS), 25)
        groups[GROUPS.index("social")].add_(0.55 * warmth - 0.36 * unease)
        groups[GROUPS.index("distress")].add_(0.58 * unease + 0.3 * startle)
        groups[GROUPS.index("novelty")].add_(0.6 * curiosity + 0.35 * startle)
        cortex = sensors.get("cortex") or {}
        self.central_nociception = cortex.get("regulation", {}).get("nociception", 0.0)
        if cortex:
            groups[GROUPS.index("place")].add_(0.7 * cortex["directional_confidence"])
            groups[GROUPS.index("novelty")].add_(1.6 * cortex["parietal"])
            groups[GROUPS.index("distress")].add_(0.65 * cortex["insula"])
            if pathways := cortex.get("pathways"):
                injury = pathways["fast_injury"]
                soreness = pathways["soreness"]
                groups[GROUPS.index("distress")].add_(
                    0.30 * (injury["fly"] + soreness["human"])
                )
                groups[GROUPS.index("social")].add_(
                    0.32 * pathways["warmth"]["human"]
                    - 0.20 * pathways["unease"]["fly"]
                )
                groups[GROUPS.index("novelty")].add_(
                    0.24 * pathways["curiosity"]["fly"]
                    + 0.20 * pathways["startle"]["human"]
                )
        if "vision" in sensors:
            sight = torch.as_tensor(sensors["vision"], dtype=drive.dtype)
            if (
                sight.shape != (4,)
                or not torch.isfinite(sight).all()
                or (sight < 0).any()
                or (sight > 1).any()
            ):
                raise ValueError("Visual inputs must be four finite signals in [0,1]")
            groups = drive.view(len(GROUPS), 25)
            for i, name in enumerate(("social", "objects", "novelty", "place")):
                groups[GROUPS.index(name)].add_(sight[i] * 2.8)
        for _ in range(8):
            target = (drive + self.recurrent @ self.rates).sigmoid()
            self.rates.lerp_(target, 0.24)
        return self.rates.clone()

    def values(self, features, available):
        values = self.action_values @ features / features.norm().clamp_min(1)
        return {name: float(values[ACTIONS.index(name)]) for name in available}

    @torch.no_grad()
    def learn(self, before, action, reward, after, available):
        a = ACTIONS.index(action)
        phi = before / before.norm().clamp_min(1.0)
        prediction = float(self.action_values[a] @ phi)
        bootstrap = max(self.values(after, available).values())
        error = reward + 0.88 * bootstrap - prediction
        self.eligibility.mul_(0.88 * 0.65)
        self.eligibility[a].add_(phi)
        self.action_values.add_(
            self.eligibility, alpha=0.22 * max(-1.0, min(1.0, error))
        )
        return error

    def sensations(self):
        levels = self.rates.view(len(GROUPS), 25).mean(1).tolist()
        statements = (
            "Your mouth feels dry.",
            "Your stomach feels empty.",
            "Your legs feel tired.",
            "You feel chilled.",
            "",
            "",
            "You feel uncomfortable.",
            "You feel a little relief.",
            "You notice someone nearby.",
            "The surroundings catch your attention.",
        )
        salient = sorted(
            (i for i, s in enumerate(statements) if s and levels[i] > 0.53),
            key=lambda i: levels[i],
            reverse=True,
        )
        body = " ".join(statements[i] for i in salient[:3])
        fast, slow = self.injury.traces.tolist()
        if fast >= 0.55:
            return (
                "A sudden sharp pain makes you recoil. You feel startled. " + body
            ).strip()
        if self.central_nociception >= 0.50:
            return (
                "There's a sharp ache. It is hard to concentrate on anything else. "
                + body
            ).strip()
        if fast >= 0.12 or slow >= 0.08:
            return ("You feel sore and a little wary." + " " + body).strip()
        if all(levels[i] < 0.45 for i in (0, 1, 2, 3, 6)):
            return ("Your body feels at ease. " + body).strip()
        return body or "You feel fairly comfortable."

    def distress(self):
        return self.population("distress")

    def population(self, name):
        return float(self.rates.reshape(len(GROUPS), 25)[GROUPS.index(name)].mean())
