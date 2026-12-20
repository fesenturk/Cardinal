"""Bounded language readout of the resident's persistent self-model."""

import json
import re


def _words(text):
    return {word for word in re.findall(r"[^\W_]+", text.casefold()) if len(word) > 3}


def _passages(text):
    return [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n+", text)
        if s.strip()
    ]


def _personal_recollection(profile, question):
    """Identify a self-directed question that a particular saved passage can answer."""
    if (
        not isinstance(profile, dict)
        or not re.match(r"^\s*(?:who|what|where|when|which|how)\b", question, re.I)
        or not re.search(r"\b(?:you|your|yourself)\b", question, re.I)
    ):
        return ""
    from cardinal_conversation_memory import extra_question

    if extra_question(question):
        return ""
    bio = profile.get("bio") or ""
    passages = _passages(bio) if isinstance(bio, str) else []
    portrait = profile.get("portrait_impression")
    if profile.get("has_portrait") and isinstance(portrait, str) and portrait:
        passages.append("My self-image: " + portrait)
    if not passages:
        return ""
    from embodied_policy import features
    from torch.nn.functional import normalize

    words = _words(question)
    candidates = sorted(passages, key=lambda s: -len(_words(s) & words))[:12]
    encoded = normalize(features([question, *candidates]))
    scores = (encoded[1:] @ encoded[0]).tolist()
    best = max(scores)
    if best < 0.47:
        return ""
    # Closely matched passages can be jointly relevant (e.g. two occupations).
    return " ".join(
        s for s, score in zip(candidates, scores) if score >= max(0.47, best - 0.055)
    )[:600]


def spoken_identity(
    messages, profile, subject, controls, measure, limit, *, convention=""
):
    """Use a relevant autobiographical memory as evidence for a direct answer."""
    grounded = (
        "heard_speech",
        "quote_text",
        "recalled_name",
        "recalled_fact",
        "item_label_fact",
        "verified_profile_field",
        "observation_reference_messages",
        "addressed_subject",
        "choice",
        "focus_alignment",
        "resident_activity",
    )
    fact = (
        ""
        if any(controls.get(k) for k in grounded)
        else _personal_recollection(profile, subject)
    )
    if fact and messages[-1]["role"] == "user":
        name = controls.get("resident_name") or "the person speaking"
        instruction = f"You are {name}. Answer the speaker in one sentence."
        if convention:
            instruction += " " + convention
        turns = messages[int(messages[0]["role"] == "system") :]
        reference = [{"role": "system", "content": instruction}, *turns]
        focused = [
            {"role": "system", "content": instruction + " Your recollection: " + fact},
            *turns,
        ]
        if measure(focused) <= limit:
            return focused, {
                **controls,
                "compact_native": False,
                "conversation_draft": True,
                "use_checkpoint_memory": False,
                "temperature": 0.35,
                "observation_reference_messages": reference,
            }
    enriched = with_identity(messages, profile, subject, measure, limit)
    return (
        (enriched, {**controls, "compact_native": False})
        if enriched is not messages
        else (messages, controls)
    )


def with_identity(messages, profile, subject, measure, limit, *, start=0):
    """Fit optional background into unused input space without changing existing turns."""
    if not isinstance(profile, dict) or not messages:
        return messages
    bio = profile.get("bio")
    bio = bio.strip() if isinstance(bio, str) else ""
    portrait = (
        profile.get("portrait_impression")
        if profile.get("has_portrait") is True
        else None
    )
    portrait = " ".join(portrait.split())[:160] if isinstance(portrait, str) else ""
    if not (bio or portrait):
        return messages

    query = _words(subject or "")
    sentences = _passages(bio) or [""]
    # A long self-description can enter successive private plans in different
    # portions, while an explicit subject still brings its closest passage first.
    start = start % len(sentences) if isinstance(start, int) else 0
    sentences = sentences[start:] + sentences[:start]
    ordered = sorted(
        range(len(sentences)), key=lambda i: -len(_words(sentences[i]) & query)
    )
    excerpt = " ".join(sentences[i].strip() for i in ordered[:3]).strip()
    has_system = messages[0]["role"] == "system"
    system = messages[0]["content"] if has_system else ""
    baseline = measure(messages)
    # Leave the current conversation untouched. A profile can be much longer
    # than a turn in the native model's 1024-token window.
    ceiling = min(limit, baseline + 220)
    if ceiling - baseline < 12:
        return messages
    previous = None
    for length in (540, 260, 128, 64, 32):
        short = excerpt
        if len(short) > length:
            prefix = short[:length]
            short = (prefix.rsplit(" ", 1)[0] or prefix) + "…"
        if previous == short:
            continue
        previous = short
        facts = {}
        if short:
            facts["bio"] = short
        if portrait:
            facts["self-image"] = portrait
        note = "Personal background, when relevant: " + json.dumps(
            facts, ensure_ascii=False
        )
        result = [
            {"role": "system", "content": (system + "\n" if system else "") + note},
            *messages[int(has_system) :],
        ]
        if measure(result) <= ceiling:
            return result
    return messages
