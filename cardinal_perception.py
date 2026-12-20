"""Visible avatar features, appearance matching and sensory input for the resident."""

import re
import uuid

import torch
from torch.nn.functional import cosine_similarity


SLOTS = ("head", "chest", "legs", "feet", "main hand", "off hand")
ZONES = ("head layer", "top", "trousers")


def clean_avatar(raw):
    if not isinstance(raw, dict):
        raise ValueError("Expected a visible avatar")
    distance = raw.get("distance")
    if (
        isinstance(distance, bool)
        or not isinstance(distance, (float, int))
        or not 0 <= distance <= 16
    ):
        raise ValueError("Invalid visual distance")
    view = dict(distance=round(distance, 1), detail=raw.get("detail"))
    if view["detail"] == "silhouette":
        return view
    if view["detail"] != "clear":
        raise ValueError("Unknown visual detail")

    def fields(items, allowed):
        if not isinstance(items, dict):
            raise ValueError("Invalid visible features")
        return {
            k: v
            for k, v in items.items()
            if k in allowed
            and isinstance(v, str)
            and re.fullmatch(r"[A-Za-z0-9 #_-]{1,85}", v)
        }

    label = raw.get("name", "")
    if not re.fullmatch(r"[a-zA-Z0-9_]{1,16}", label):
        raise ValueError("Invalid game name")
    surface = raw.get("surface", "front")
    if surface not in ("front", "back", "left", "right"):
        raise ValueError("Unknown clothing surface")
    return dict(
        **view,
        id=str(uuid.UUID(raw["id"])),
        name=label,
        surface=surface,
        gear=fields(raw.get("gear", {}), SLOTS),
        skin=fields(raw.get("skin", {}), ZONES),
        skin_pending=raw.get("skin_pending") is True,
    )


def features(avatar):
    # Use visible clothing, gear and palette features. Names and account identifiers
    # never become components of the appearance vector.
    out = {}
    for slot, value in {**avatar.get("skin", {}), **avatar.get("gear", {})}.items():
        weight = 0.35 if "hand" in slot else 1.0
        for word in set(value.lower().split()):
            if word not in ("with", "trim", "and", "the"):
                out[slot + "/" + word] = weight
    return out


def similarity(left, right):
    keys = sorted(left.keys() | right.keys())
    if not left or not right:
        return None
    a = torch.tensor([left.get(k, 0.0) for k in keys])
    b = torch.tensor([right.get(k, 0.0) for k in keys])
    return round(float(cosine_similarity(a, b, dim=0)), 4)


def observe(resident, avatars):
    result = []
    for avatar in avatars:
        if avatar["detail"] != "clear":
            result.append(dict(novelty=0.15))
            continue
        key = avatar["id"]
        sig = features(avatar)
        previous = resident.avatar_memory.get(key)
        scores = []
        for other, record in resident.avatar_memory.items():
            score = similarity(sig, record["features"])
            if score is not None:
                scores.append((score, other))
        scores.sort(reverse=True)
        distinct = bool(
            scores
            and scores[0][0] >= 0.80
            and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.08)
        )
        # A visible name tag labels the encounter. Equally dressed residents stay visually ambiguous.
        match = distinct and scores[0][1] == key
        clothes = {**avatar["gear"], **avatar["skin"]}
        changes = []
        if previous:
            for slot in SLOTS:
                old, new = previous["clothes"].get(slot), clothes.get(slot)
                if old != new:
                    changes.append(dict(slot=slot, before=old, after=new))
            for zone in ZONES:
                old, new = previous["clothes"].get(zone), clothes.get(zone)
                if (
                    old
                    and new
                    and old != new
                    and avatar["surface"] == previous.get("surface")
                ):
                    changes.append(dict(slot=zone, before=old, after=new))
        score = similarity(sig, previous["features"]) if previous else None
        novelty = (
            1.0
            if previous is None
            else (
                0.75 if changes else max(0.05, 1 - (score if score is not None else 1))
            )
        )
        result.append(
            dict(
                name=avatar["name"],
                seen_before=previous is not None,
                appearance_match=match,
                similarity=score,
                changes=changes,
                novelty=novelty,
            )
        )
        if len(resident.avatar_memory) >= 64 and key not in resident.avatar_memory:
            del resident.avatar_memory[next(iter(resident.avatar_memory))]
        resident.avatar_memory[key] = dict(
            name=avatar["name"],
            features=sig,
            clothes=clothes,
            surface=avatar["surface"],
        )
    return result


def describe_avatar(avatar, recognition):
    if avatar["detail"] == "silhouette":
        return "A figure is visible, but its clothing is too dark to distinguish."
    name = avatar["name"]
    garment = [
        v for k, v in avatar["gear"].items() if k not in ("main hand", "off hand")
    ]
    if avatar["skin"]:
        garment.extend(value + " " + region for region, value in avatar["skin"].items())
    holding = [v + " in the " + k for k, v in avatar["gear"].items() if "hand" in k]
    parts = [f"You see {name} {avatar['distance']:g} blocks away."]
    if garment:
        parts.append("Visible attire: " + ", ".join(garment) + ".")
    if holding:
        parts.append("Holding: " + ", ".join(holding) + ".")
    if not garment and not holding:
        parts.append("No equipped items are visible. Clothing colors are unresolved.")
    for c in recognition.get("changes", [])[:2]:
        parts.append(
            f"On the last sighting, {c['slot']} showed {c['before'] or 'no equipment'}; now it shows {c['after'] or 'no equipment'}."
        )
    return " ".join(parts)


def visual_request(line):
    """Resolve who is looking and whether a report was requested."""
    q = " ".join(line.casefold().replace("’", "'").split())
    if len(q) > 220 or re.search(r"\b(imagine|invent|write a story|what would)\b", q):
        return ""
    q = re.sub(
        r"\b(?:do |can )?you see (?:why|what i mean|my point|where i'm coming from)\b[^?!.]*",
        "",
        q,
    )
    if re.search(
        r"\b(?:how far (?:away )?(?:am i|are (?:you|we)|from me)|how many blocks (?:away|apart|between))\b",
        q,
    ):
        return "range"
    ask = re.search(
        r"\b(?:what|which|who|how|can you|do you|could you|am i|do i|tell me|describe|look at)\b",
        q,
    )
    if ask and re.search(
        r"\b(?:my (?:outfit|clothes|clothing|shirt|top|pants|trousers|appearance|attire)|i(?:'m| am) (?:wearing|holding|carrying)|am i (?:wearing|holding|carrying)|recogni[sz]e me|describe me|do i look|colou?rs? (?:are|is) my)\b",
        q,
    ):
        return "appearance"
    if ask and re.search(
        r"\b(under your feet|underfoot|ground (?:are|is|under|beneath)|standing on)\b",
        q,
    ):
        return "ground"
    if re.search(
        r"\b(?:can|do|could|can't|don't) you (?:actually |still |really )?see (?:me|us)\b(?! (?:as|doing|being))",
        q,
    ):
        return "viewer"
    if re.search(
        r"\b(?:what|who) (?:can |do |did )?you (?:see|notice|spot)\b|\b(?:what are you (?:looking at|seeing)|look around|describe (?:the |your )?(?:area|surroundings|view|scene)|(?:what(?:'s| is) (?:there |here )?(?:around|in front of) you))\b",
        q,
    ):
        return "scene"
    if (
        ask
        and re.search(
            r"\b(?:view|visible|see|sight|surroundings|scene|room|notice|around|in front)\b",
            q,
        )
        and not re.search(
            r"\b(?:i (?:can |could )?see|my point|what i mean|see why|you see me as)\b",
            q,
        )
    ):
        from cardinal_resident_intent import intent

        if intent(q) == "look":
            return "scene"
    return ""
