"""Body-independent private activity decisions for the running resident."""

import json
import math
import time

from cardinal_activity import activity_observations, activity_phrase
from cardinal_identity_context import with_identity
from cardinal_motor_output import AXES, direction
from cardinal_regulation import regulating, semantic_appraisal
from cardinal_world import INFERENCE_WORKLOAD, cardinal_chat, chat_length
from embodied_policy import private_language


# These are executable attention policies. The content of a plan is open-ended.
POLICIES = {
    "reflect": "Reflect on an idea",
    "imagine": "Picture a possibility",
    "rehearse": "Rehearse a movement",
    "listen": "Read a conversation",
    "converse": "Consider joining a conversation",
}


def choose_policy(regulation, discord, history, attention, motor=None):
    exploration = regulation.get("exploration", 0.0)
    affiliation = regulation.get("affiliation", 0.0)
    arousal = regulation.get("arousal", 0.0)
    scores = {
        "reflect": 1 + 0.45 * arousal - 0.3 * exploration,
        "imagine": 1 + 0.55 * exploration,
    }
    if motor:
        scores["rehearse"] = 0.85 + 0.55 * math.hypot(*(motor[axis] for axis in AXES))
    if discord is not None:
        active = min(1.0, discord.get("active_channels", 0) / 3)
        pending = min(1.0, discord.get("pending_inputs", 0))
        if discord.get("channels", 1) or pending:
            scores.update(
                listen=1 + 0.4 * exploration + 0.25 * active + 0.3 * pending,
                converse=0.8 + 0.65 * affiliation + 0.2 * active + 0.75 * pending,
            )
    for age, past in enumerate(reversed(history[-4:])):
        key = past.get("first_step")
        if key in scores:
            scores[key] *= 1 - 0.27 / (1 + age)
    mass = sum(scores.values())
    priors = [
        dict(activity=POLICIES[key], share=value / mass)
        for key, value in scores.items()
    ]
    ranked = attention.rank(priors)
    best = max(ranked, key=lambda row: row["share"])
    return next(key for key in scores if POLICIES[key] == best["activity"]), ranked


def propose(
    name, generate, neuro, policy, discord, game_action, history, *, endpoint=None
):
    facts = activity_observations({"neuro": neuro})
    # Keep long suggestions in the visual circuit. The language decoder has a
    # finite context and needs room for its own proposal.
    if "thought_in_working_memory" in facts:
        facts["thought_in_working_memory"] = facts["thought_in_working_memory"][:320]
    facts["where_attention_is_going"] = POLICIES[policy]
    if policy == "rehearse" and neuro.get("motor_output"):
        facts["imagined_movement_direction"] = direction(neuro["motor_output"])
    if discord is not None:
        facts["discord_available"] = discord or True
    if game_action:
        facts["current_game_action"] = game_action
    recent = [row["activity"] for row in history[-4:]]
    messages = [
        {
            "role": "system",
            "content": f"You are {name}. Plan privately from these observations. "
            "Minecraft movement is handled separately. Discord messages are read and sent by another step.\n"
            + json.dumps(facts, ensure_ascii=False, separators=(",", ":")),
        },
        {
            "role": "user",
            "content": "Choose a specific idea to pursue with that kind of attention. "
            "Name the activity and its subject in one short phrase.",
        },
    ]
    subject = facts.get("thought_in_working_memory") or game_action or ""
    messages = with_identity(
        messages,
        neuro.get("self_identity"),
        str(subject),
        endpoint.measure if endpoint else chat_length,
        (endpoint.context_window if endpoint else 1024) - 30,
        start=history[-1].get("revision", 0) if history else 0,
    )
    token = INFERENCE_WORKLOAD.set("background")
    try:
        with regulating({"neuro": neuro}):
            if generate is cardinal_chat:
                draft = generate(
                    messages,
                    30,
                    speculative=True,
                    social=dict(
                        seed=time.time_ns() % 2**32,
                        temperature=0.63,
                        use_checkpoint_memory=True,
                        recent=recent,
                    ),
                )
            else:
                draft = generate(messages, 30)
        activity = activity_phrase(draft)
        with private_language():
            appraisal = semantic_appraisal(activity)
        return activity, appraisal
    finally:
        INFERENCE_WORKLOAD.reset(token)


def initial_goal(policy, dream):
    recalled = (
        (dream.get("scene_attention") or {})
        .get("paths", {})
        .get("thought", {})
        .get("recalled")
    )
    if not recalled:
        nearest = (dream.get("intrinsic_readback") or {}).get("nearest") or []
        recalled = nearest[0].get("subject") if nearest else None
    if policy in ("imagine", "reflect") and recalled:
        return ("Picture " if policy == "imagine" else "Think about ") + recalled[:160]
    return POLICIES[policy]


class ResidentPlanner:
    """All lifecycle and publication methods are called under the live circuit lock."""

    def __init__(self, circuit, interval=60.0):
        self.history = circuit.resident_plans
        self.interval = interval
        self.next_at = time.monotonic() + 1.0
        self.discord_until = 0.0
        self.discord = {}
        self.state = "considering"
        self.request = 0
        self.pending = {}
        self.last_held_image = None

    def reconsider(self):
        self.request += 1
        self.pending = {}
        self.state = "considering"
        self.next_at = time.monotonic() + 0.4

    def received_image(self, optic):
        if (
            optic.pinned
            and optic.attention.episode == optic.serial
            and "image" in optic.attention.receipts
            and self.last_held_image != optic.serial
        ):
            self.last_held_image = optic.serial
            self.reconsider()
            return True
        return False

    def presence(self, counts):
        if self.discord_until <= time.monotonic() or bool(
            counts.get("pending_inputs")
        ) != bool(self.discord.get("pending_inputs")):
            self.reconsider()
        self.discord = dict(counts)
        self.discord_until = time.monotonic() + 180.0

    def snapshot(self, *, public=False):
        last = self.history[-1] if self.history else {}
        current = self.pending or last
        if public:
            return {
                k: current[k]
                for k in ("revision", "first_step", "step")
                if k in current
            }
        return {
            **current,
            "state": self.state,
            "history": list(self.history if self.pending else self.history[:-1]),
            "next_in_seconds": max(0, round(self.next_at - time.monotonic(), 1)),
        }

    def record(self, circuit, activity, policy, dream, source, share, appraisal, live):
        attention = dream.get("scene_attention") or {}
        paths = (
            attention.get("paths", {})
            if attention.get("episode") == dream.get("id")
            else {}
        )
        feedback = circuit.language_event(appraisal, "intention")
        optic = circuit.open_imagination
        # In the world, the embodied planner owns its motor & visual intentions.
        # When off-world, the new intention becomes a visual cue unless the user
        # is holding a separate thought.
        if not live:
            optic.intention(activity, optic.session)
        row = dict(
            revision=self.history[-1]["revision"] + 1 if self.history else 1,
            first_step=policy,
            activity=activity,
            source=source,
            step=circuit.steps,
            decided_at=time.time(),
            scene_id=dream.get("id"),
            scene_routes=list(paths),
            share=share,
            peak_rate_change=feedback["peak_input"],
        )
        self.history.append(row)
        del self.history[:-12]
        self.pending = {}
        self.state = "planned"
        self.next_at = time.monotonic() + self.interval
