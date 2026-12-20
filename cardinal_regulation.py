"""Continuous PyTorch readouts for the resident's affect, motor policy and decoder."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import json
import math

import torch
from torch.nn import functional as F
from embodied_policy import language_cache


CURRENT = ContextVar("resident_brain", default=None)
MOTOR_AXES = (
    "valence",
    "arousal",
    "affiliation",
    "exploration",
    "nociception",
    "irritability",
)
FEELINGS = (
    "joy",
    "happiness",
    "sadness",
    "fear",
    "disgust",
    "surprise",
    "warmth",
    "curiosity",
)
AXES = MOTOR_AXES + FEELINGS
ACTIONS = ("observe", "explore", "rest", "approach", "notice", "listen", "retreat")
# Cardinal-M is the source label in older saved plans.
VOLUNTARY_SOURCES = (
    "neural attention",
    "activity planner",
    "Cardinal-M",
    "exploration after rest",
)
# Rows score available game movements on the six continuous axes above.
MOTOR = torch.tensor(
    [
        [0.0, -0.15, 0.0, 0.15, 0.0, 0.0],
        [0.35, 0.22, -0.12, 1.15, -0.4, 0.0],
        [0.0, -0.7, 0.0, -0.35, 0.12, 0.0],
        [0.55, -0.12, 0.85, 0.32, -0.25, -0.35],
        [0.0, 0.2, 0.25, 0.22, -0.15, 1.7],
        [0.1, -0.08, 0.7, 0.10, 0.0, -0.15],
        [-1.0, 0.68, -0.6, -0.15, 0.80, -0.30],
    ]
)
STYLE = (
    (" glad", " enjoy", " delighted", " cheerful"),
    (" sad", " regret", " unhappy", " hurt"),
    (" urgent", " alarmed", " alert", " startled"),
    (" steady", " quiet", " relaxed", " calm"),
    (" together", " friend", " welcome", " trust"),
    (" distant", " avoid", " alone", " wary"),
    (" curious", " discover", " wonder", " explore"),
    (" familiar", " pause", " settle", " rest"),
    (" ache", " hurts", " sore", " wince"),
    (" easy", " comfortable", " fine", " relaxed"),
    (" annoyed", " irritated", " impatient", " stern"),
    (" gentle", " forgiving", " patient", " gracious"),
    (" delightful", " joyful", " thrilled"),
    (" joyless", " flat", " dull"),
    (" happy", " content", " satisfied"),
    (" unhappy", " dissatisfied", " unsatisfied"),
    (" sorrow", " sad", " grief"),
    (" hopeful", " recovered", " heartened"),
    (" frightened", " afraid", " scared"),
    (" unafraid", " secure", " safe"),
    (" disgusting", " repulsive", " revolting"),
    (" acceptable", " pleasant", " appealing"),
    (" unexpected", " astonished", " surprised"),
    (" expected", " familiar", " predictable"),
    (" affectionate", " caring", " fond"),
    (" detached", " indifferent", " distant"),
    (" curious", " wonder", " intrigued"),
    (" uninterested", " incurious", " bored"),
)


@lru_cache(maxsize=1)
def appraisal_templates():
    from embodied_policy import features

    descriptions = [
        "Someone shares wonderful news, offers kindness or celebrates together.",
        "A friend is leaving or something valued has been lost. It is upsetting.",
        "There is danger, hostility or something repulsive nearby.",
        "An ordinary question, an everyday instruction or neutral small talk.",
    ]
    return F.normalize(features(descriptions), dim=1)


@lru_cache(maxsize=1)
def social_weights():
    from embodied_policy import DIRECTORY
    from safetensors.torch import load_file

    path = DIRECTORY / "social-appraisal.safetensors"
    return load_file(str(path)) if path.is_file() else None


@language_cache(maxsize=512)
def social_probabilities(text, context=""):
    from cardinal_social_pragmatics import probability

    contextual = probability(text, context)
    if contextual is not None:
        return contextual
    from embodied_policy import speech_features

    weights = social_weights()
    if weights is None:
        return None
    return (weights["weight"] @ speech_features([text])[0] + weights["bias"]).softmax(0)


def semantic_appraisal(text, *, addressed=False, context=""):
    from embodied_policy import vector

    score = appraisal_templates() @ F.normalize(vector(text), dim=0)
    original = ((score[:3] - score[3] - 0.06) * 1.6).clamp(0, 0.65)
    if addressed and (prob := social_probabilities(text, context)) is not None:
        # The incoming signal encodes inferred social meaning. The downstream circuit computes its own emotion.
        evidence = (prob[:3] - prob[3] - 0.12).clamp(0, 1) * 0.65
        from cardinal_social_pragmatics import weights

        # Calibrated contextual evidence can revise the literal polarity of a remark.
        if weights() is not None:
            return evidence
        return torch.maximum(original, evidence)
    return original


def regulate(pathways, prior, physical=None):
    """Population activity determines fast emotion, with a longer integration time for happiness."""

    def activity(name):
        p = pathways[name]
        return min(1.0, 0.5 * (p["fly"] + p["human"]) + 0.38 * p.get("h01", 0.0))

    warm, wary, curious, startled = [
        activity(k) for k in ("warmth", "unease", "curiosity", "startle")
    ]
    sharp, ache = [activity(k) for k in ("fast_injury", "soreness")]
    reward, loss, aversion = (
        physical
        if physical is not None
        else [activity(k) for k in ("reward", "loss", "aversion")]
    )
    x = torch.tensor(
        [warm, wary, curious, startled, sharp, ache, reward, loss, aversion]
    ).clamp(0, 1)
    warm, wary, curious, startled, sharp, ache, reward, loss, aversion = x.unbind()
    joy = (warm + reward - 0.48 * ache - 0.35 * wary - 0.70 * loss).clamp(0, 1)
    sadness = (0.8 * loss + 0.58 * ache + 0.36 * wary - 0.6 * reward).clamp(0, 1)
    fear = (0.85 * wary + 0.70 * startled + 0.56 * sharp).clamp(0, 1)
    anger = (0.48 * sharp + 0.60 * wary + 0.45 * aversion - 0.35 * warm).clamp(0, 1)
    disgust = (0.80 * aversion + 0.22 * ache - 0.30 * reward).clamp(0, 1)
    surprise = (startled + 0.35 * curious).clamp(0, 1)
    emotion = dict(
        joy=joy,
        happiness=prior,
        sadness=sadness,
        fear=fear,
        anger=anger,
        disgust=disgust,
        surprise=surprise,
        warmth=warm,
        curiosity=curious,
    )
    central_pain = (0.78 * sharp + 0.22 * ache).clamp(0, 1)
    vector = torch.stack(
        (
            (joy + 0.5 * prior - sadness - 0.6 * fear - 0.4 * disgust).clamp(-1, 1),
            (fear + 0.5 * surprise + 0.3 * joy).clamp(0, 1),
            (warm + 0.45 * joy - wary - 0.4 * anger).clamp(-1, 1),
            (curious + 0.35 * joy - 0.50 * fear).clamp(-1, 1),
            central_pain,
            anger,
        )
    )
    emotions = {k: round(float(v), 5) for k, v in emotion.items()}
    control = dict(zip(MOTOR_AXES, [round(float(v), 5) for v in vector]))
    control.update({k: emotions[k] for k in FEELINGS})
    return emotions, control


def executive_scores(regulation, cortical):
    """Unconstrained motor preferences shared by rehearsal and embodied action selection."""
    axis = torch.tensor(validate(regulation)[: len(MOTOR_AXES)])
    # Contrast between physically measured populations carries evidence even when
    # a common tonic input increases activity throughout the whole specimen.
    signals = torch.tensor(
        [
            cortical[k]
            for k in (
                "warmth",
                "unease",
                "curiosity",
                "startle",
                "fast_injury",
                "aversion",
            )
        ]
    )
    w, u, c, s, p, a = (6 * (signals - signals.mean())).tanh().unbind()
    executive = axis + torch.stack((w - u, s, w - u, c - u, p, a - w)) * 0.75
    return MOTOR @ executive


def executive_motion(neuro, proposal, source, visible, previous, social=None):
    """Select an available voluntary movement after evaluating circuit and planner proposals."""
    cortical = neuro.get("human_microcircuit", {}).get("outputs")
    if (
        not cortical
        or source not in VOLUNTARY_SOURCES
        or (proposal is not None and proposal not in ACTIONS)
    ):
        return None
    scores = executive_scores(neuro["regulation"], cortical)
    if proposal in ACTIONS:
        scores[ACTIONS.index(proposal)] += 0.14
    if previous in ACTIONS:
        scores[ACTIONS.index(previous)] += 0.08
    if social:
        for action, value in social["scores"].items():
            if action in ACTIONS:
                scores[ACTIONS.index(action)] += 0.22 * math.tanh(value)
    # A voluntary retreat needs someone to move away from or an actual retreat proposal.
    # The independent injury reflex and explicit movement requests are handled by the caller.
    options = [
        i
        for i, name in enumerate(ACTIONS)
        if visible
        or (
            name not in ("approach", "listen", "notice")
            and (name != "retreat" or proposal == "retreat")
        )
    ]
    chosen = max(options, key=lambda i: float(scores[i]))
    return dict(
        choice=ACTIONS[chosen],
        proposal=proposal,
        scores={ACTIONS[i]: round(float(scores[i]), 4) for i in options},
        source="fly, atlas and H01 cortical activity",
    )


@lru_cache(maxsize=256)
def action_affinity(label):
    from embodied_policy import vector

    return F.normalize(vector(label), dim=0)


def executive_plan(neuro, activity, options, proposal):
    """Arbitrate among the planner's feasible first steps using the same motor populations."""
    if len(options) < 2 or not neuro.get("human_microcircuit", {}).get("outputs"):
        return None
    motor = executive_motion(neuro, None, "neural attention", True, None)
    reference = torch.stack([action_affinity(a) for a in ACTIONS])
    encoded = torch.stack([action_affinity(o) for o in options])
    membership = (8 * (encoded @ reference.T)).softmax(1)
    motor_scores = torch.tensor([motor["scores"][a] for a in ACTIONS])
    tissue = membership @ motor_scores
    # The option set already respects world state and the chosen activity. Preserve
    # semantic intent when a new action has no literal counterpart in the motor register.
    intention = encoded @ action_affinity(activity)
    scores = tissue + 0.58 * intention
    scores[options.index(proposal)] += 0.23
    chosen = options[int(scores.argmax())]
    return dict(
        choice=chosen,
        proposal=proposal,
        scores={o: round(float(s), 4) for o, s in zip(options, scores)},
        neural_scores={o: round(float(s), 4) for o, s in zip(options, tissue)},
    )


def motor_policy(proposal, source, brain, visible, previous=None):
    if not brain or proposal not in ACTIONS:
        return proposal
    axis = torch.tensor(validate(brain)[: len(MOTOR_AXES)])
    scores = MOTOR @ axis
    scores[ACTIONS.index(proposal)] += 0.53
    # A small switching cost suppresses alternating commands when two motor drives are nearly tied.
    if previous in ACTIONS:
        scores[ACTIONS.index(previous)] += 0.22
    # Direct motor requests and native reflexes have a constrained action set.
    if source in (
        "heard stop request",
        "heard movement request",
        "injury reflex",
        "personal space",
        "attending to the speaker",
        "attending to scene partner",
    ):
        return proposal
    if not visible:
        scores[
            [ACTIONS.index(a) for a in ("approach", "listen", "notice")]
        ] = -torch.inf
    return ACTIONS[int(scores.argmax())]


def sustain_exploration(decision, previous, proposal_source, plan_tick, visible):
    """Give an accepted walk out of inactivity time to reach a different viewpoint."""
    if (
        visible
        or proposal_source not in VOLUNTARY_SOURCES
        or decision["action"] not in ("observe", "rest", "explore")
    ):
        return
    tick = decision["tick"]
    prior = previous.get("exploration_bout", {})
    if (
        previous.get("action") == "explore"
        and tick < prior.get("until", 0)
        and prior.get("plan_tick") == plan_tick
    ):
        if decision["action"] != "explore":
            decision.update(action="explore", source="continuing exploration")
        decision.update(exploration_bout=prior, until=prior["until"])
    elif (
        proposal_source == "exploration after rest" and decision["action"] == "explore"
    ):
        decision["exploration_bout"] = dict(until=tick + 100, plan_tick=plan_tick)
        decision["until"] = tick + 100


def voluntary_action_ready(neuro):
    control = neuro.get("regulation", {})
    sharp = max(
        neuro.get("pathways", {}).get("fast_injury", {}).get("input", 0.0),
        control.get("nociception", 0.0),
    )
    arousal = control.get("arousal", 0.0)
    return sharp < 0.65 or arousal < 0.55


def regulation_state(frame):
    """Join the sensor readings for this episode to the continuous decoder input."""
    from cardinal_activity import held_focus

    neural = frame.get("neuro", {})
    state = neural.get("regulation")
    focus = held_focus(neural.get("open_imagination"))
    if state is None or not focus or not focus.get("drives"):
        return state
    return {**state, "felt_needs": focus["drives"]}


@contextmanager
def regulating(frame):
    token = CURRENT.set(regulation_state(frame))
    try:
        yield
    finally:
        CURRENT.reset(token)


def validate(vector):
    if vector is None:
        return None
    if not isinstance(vector, dict) or any(k not in vector for k in AXES[:4]):
        raise ValueError("Invalid resident regulation vector")
    # Older saved controllers supply four axes. Their two additional drives are neutral.
    values = tuple(vector.get(k, 0.0) for k in AXES)
    salience = vector.get("cortical_salience", 0.0)
    if (
        not isinstance(salience, (int, float))
        or not math.isfinite(salience)
        or not 0 <= salience <= 1
    ):
        raise ValueError("Invalid cortical salience")
    if not all(
        isinstance(v, (int, float))
        and math.isfinite(v)
        and (-1 if i < 4 else 0) <= v <= 1
        for i, v in enumerate(values)
    ):
        raise ValueError("Invalid resident regulation vector")
    return tuple(float(v) for v in values)


def body_observation(state):
    values = validate(state)
    if values is None:
        return ""
    signals = dict(zip(AXES, values))
    affect = {
        "pain": signals["nociception"],
        "anger": signals["irritability"],
        **{k: signals[k] for k in FEELINGS},
    }
    dominant = max(affect, key=affect.get)
    intensity = {
        k: ("intense" if x >= 0.8 else "strong" if x >= 0.5 else "noticeable")
        for k, x in affect.items()
        if x >= 0.25
    }
    data = {
        "felt_intensity": intensity,
        "most_salient": dominant if affect[dominant] >= 0.2 else None,
        "signals": signals,
    }
    needs = state.get("felt_needs") or {}
    if needs:
        data["felt_needs"] = {
            key: round(value, 3) for key, value in zip(DRIVE_NAMES, drive_values(state))
        }
    if intensity:
        # Read peripheral and affective measurements in descending salience.
        # The full continuous vector travels independently to the native decoder.
        ranked = sorted(intensity, key=affect.get, reverse=True)[:3]
        readings = ", ".join(
            f"{label} ({intensity[label]}, {affect[label]:.2f})" for label in ranked
        )
        return (
            f"Internal measurements from your body right now, strongest first: {readings}. "
            + json.dumps(
                {k: v for k, v in data.items() if k != "felt_intensity"},
                separators=(",", ":"),
            )
        )
    return (
        "Internal measurements (0 to 1 intensity, signed valence/affiliation/exploration) "
        + json.dumps(data, separators=(",", ":"))
    )


def portable_context(messages):
    state = CURRENT.get()
    if state is None:
        return messages
    note = body_observation(state)
    if messages and messages[0]["role"] == "system":
        if note in messages[0]["content"].splitlines():
            return messages
        return [
            {**messages[0], "content": messages[0]["content"] + "\n" + note},
            *messages[1:],
        ]
    return [{"role": "system", "content": note}, *messages]


def body_control_context(messages, state):
    """Construct a matched neutral observation while keeping the speaker and scene fixed."""
    observation = body_observation(state)
    if not observation or not messages or messages[0]["role"] != "system":
        return None
    context = messages[0]["content"].splitlines()
    if observation not in context:
        return None
    neutral = body_observation(dict.fromkeys(AXES, 0.0))
    return [
        {
            **messages[0],
            "content": "\n".join(
                neutral if line == observation else line for line in context
            ),
        },
        *messages[1:],
    ]


DRIVE_NAMES = ("thirst", "sexual_desire")
# Training labels for fitting directions in each native checkpoint's output embedding space.
# They describe a felt state. They carry no dialogue, action or partner label.
DRIVE_WORDS = (
    (
        " thirsty",
        " thirst",
        " parched",
        " dehydrated",
        " hydration",
        " water",
        " sip",
        " drink",
    ),
    (
        " aroused",
        " horny",
        " lust",
        " sensual",
        " longing",
        " passion",
        " desire",
        " libido",
        " yearning",
    ),
    (
        " rested",
        " ordinary",
        " routine",
        " content",
        " calm",
        " indifferent",
        " quiet",
        " satiated",
    ),
)


def drive_values(state):
    needs = state.get("felt_needs", {})
    if not isinstance(needs, dict):
        raise ValueError("Invalid measured bodily drives")
    values = tuple(needs.get(k, 0.0) for k in DRIVE_NAMES)
    if not all(
        isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 1 for x in values
    ):
        raise ValueError("Invalid measured bodily drives")
    return values


@torch.inference_mode()
def fit_drive_axes(model):
    groups = [list(group) for group in DRIVE_WORDS]
    phrases = [word for group in groups for word in group] + [" yes", " no"]
    encoded = [model.tokenizer.encode(word) for word in phrases]
    ids = sorted({i for pieces in encoded for i in pieces})
    if not ids or any(not pieces for pieces in encoded):
        raise ValueError("Drive word produced no tokens")
    rows = F.normalize(model.lex.read("readout", ids).float(), dim=-1)
    lookup = {token: i for i, token in enumerate(ids)}
    word_vectors = F.normalize(
        torch.stack([rows[[lookup[i] for i in pieces]].mean(0) for pieces in encoded]),
        dim=-1,
    )
    x = word_vectors[:-2] - word_vectors[:-2].mean(0)
    groups_id = [i for i, group in enumerate(groups) for _ in group]
    y = F.one_hot(torch.tensor(groups_id, device=x.device), num_classes=len(groups)).to(
        x.dtype
    )[:, : len(DRIVE_NAMES)]
    y = y - y.mean(0)
    gram = x @ x.T + 0.35 * torch.eye(len(x), device=x.device, dtype=x.dtype)
    axes = torch.linalg.solve(gram, y).T @ x
    # Arousal has no inherent yes/no sign. Remove this direct output distinction.
    polarity = F.normalize(word_vectors[-2] - word_vectors[-1], dim=0)
    return F.normalize(axes - (axes @ polarity)[:, None] * polarity, dim=-1)


@torch.inference_mode()
def decoder_direction(model, vector):
    """Use this checkpoint's own readout directions; this has no vocabulary-ID assumptions."""
    state = validate(vector)
    if state is None:
        return None
    if not hasattr(model, "brain_axes"):
        groups = []
        for phrases in STYLE:
            groups.append(
                sorted(
                    {i for phrase in phrases for i in model.tokenizer.encode(phrase)}
                )
            )
        ids = sorted({i for group in groups for i in group})
        rows = F.normalize(model.lex.read("readout", ids).float(), dim=-1)
        lookup = {token: index for index, token in enumerate(ids)}
        means = [rows[[lookup[i] for i in group]].mean(0) for group in groups]
        model.brain_axes = F.normalize(
            torch.stack([means[i] - means[i + 1] for i in range(0, len(means), 2)]),
            dim=-1,
        )
    coefficients = model.brain_axes.new_tensor(state)
    # Bound the perturbation relative to the decoder's actual hidden-state norm.
    gain = 0.032 + 0.075 * vector.get("cortical_salience", 0.0)
    base = gain * (coefficients @ model.brain_axes) / coefficients.norm().clamp_min(1.0)
    drives = drive_values(vector)
    if not any(drives):
        return base
    if not hasattr(model, "felt_drive_axes"):
        model.felt_drive_axes = fit_drive_axes(model)
    strength = coefficients.new_tensor(drives)
    return base + 0.062 * (
        strength @ model.felt_drive_axes
    ) / strength.norm().clamp_min(1.0)
