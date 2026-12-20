"""Text-only checks shared by the resident's local dialogue and Discord adapters."""

import re
from difflib import SequenceMatcher


def allows_repetition(line):
    return bool(
        re.search(
            r"\b(repeat|say (that|it) again|exact words|word for word|quote (that|yourself))\b",
            line,
            re.I,
        )
    )


def repeated_answer(text, recent):
    def terms(sentence):
        return re.findall(r"[\w']+", sentence.replace("’", "'").casefold())

    candidate = terms(text)
    if not candidate:
        return True
    sentences = [
        s
        for reply in recent
        for s in re.split(r"(?<=[.!?])\s+", reply)
        if len(terms(s)) >= 4
    ]
    for previous in [*recent, *sentences]:
        tokens = terms(previous)
        if candidate == tokens:
            return True
        if (
            min(len(tokens), len(candidate)) >= 5
            and SequenceMatcher(None, candidate, tokens, autojunk=False).ratio() >= 0.79
        ):
            return True
    return False
