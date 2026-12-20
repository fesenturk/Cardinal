"""Recall a witnessed exchange and the affect measured during that exchange."""

import re


def wants_episode(question):
    return bool(
        re.search(
            r"\b(?:remember|remind|personal|meaningful|sentimental|miss|felt|feel about|means? to you)\b",
            question,
            re.I,
        )
    )


def recall(resident, speaker, scope, question):
    if not wants_episode(question):
        return None
    words = set(re.findall(r"\w+", question.casefold()))
    best = None
    for index, receipt in resident.speech_receipts.items():
        place = receipt.get("experienced_place")
        i = int(index)
        if (
            not place
            or receipt.get("chat_scope") != scope
            or not 0 < i < len(resident.dialogue)
        ):
            continue
        who, heard = resident.dialogue[i - 1]
        if who.casefold() != speaker.casefold():
            continue
        terms = set(re.findall(r"\w+", place.casefold()))
        overlap = len(terms & words)
        if not overlap and not re.search(
            r"\b(?:here|this place|our conversation)\b", question, re.I
        ):
            continue
        if not overlap and place != getattr(resident, "place", None):
            continue
        score = (overlap, i)
        if best is None or score > best[0]:
            state = receipt.get("physiology") or {}
            reactions = [
                (state[k], k)
                for k in ("warmth", "joy", "fear", "curiosity", "sadness", "surprise")
                if isinstance(state.get(k), (int, float)) and state[k] > 0.02
            ]
            best = (
                score,
                dict(
                    place=place,
                    speaker=who,
                    heard=heard[:180],
                    reaction=max(reactions)[1] if reactions else None,
                ),
            )
    return best[1] if best else None
