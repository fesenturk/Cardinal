"""Local symbolic vocabulary for named Rider–Waite–Smith tarot cards.

Original interpretive keywords informed by Waite and Smith's card imagery in
The Pictorial Key to the Tarot (https://en.wikisource.org/wiki/The_Pictorial_Key_to_the_Tarot).
Reversal keywords give one possible reading of a blocked or redirected theme.
"""

import re


MAJOR = {
    "The Fool": (
        "beginnings, openness, a leap of faith",
        "hesitation, unexamined risk",
    ),
    "The Magician": ("skill, initiative, tools at hand", "unused skills, misdirection"),
    "The High Priestess": (
        "intuition, quiet attention, mystery",
        "unheeded intuition, secrecy",
    ),
    "The Empress": ("nurture, creativity, abundance", "depletion, neglected needs"),
    "The Emperor": (
        "structure, responsibility, authority",
        "rigidity, loss of direction",
    ),
    "The Hierophant": (
        "tradition, teaching, shared values",
        "questioning convention, independent learning",
    ),
    "The Lovers": (
        "connection, choice, aligned values",
        "conflicting values, imbalance",
    ),
    "The Chariot": (
        "direction, will, coordinated effort",
        "competing impulses, stalled progress",
    ),
    "Strength": ("patience, courage, gentle restraint", "self-doubt, impatience"),
    "The Hermit": (
        "solitude, reflection, inner guidance",
        "isolation, returning to company",
    ),
    "Wheel of Fortune": (
        "changing circumstances, cycles, turning point",
        "resistance to change, repeated patterns",
    ),
    "Justice": (
        "fairness, accountability, consequences",
        "bias, unresolved responsibility",
    ),
    "The Hanged Man": (
        "pause, surrender, fresh perspective",
        "unproductive delay, resistance",
    ),
    "Death": (
        "an ending, transition, making room for change",
        "resisting closure, lingering attachment",
    ),
    "Temperance": (
        "balance, moderation, blending opposites",
        "imbalance, competing needs",
    ),
    "The Devil": (
        "attachment, temptation, a restrictive pattern",
        "recognizing a constraint, reclaiming choice",
    ),
    "The Tower": (
        "disruption, revelation, unstable foundations",
        "avoiding disruption, private upheaval",
    ),
    "The Star": ("hope, renewal, quiet confidence", "discouragement, rebuilding trust"),
    "The Moon": ("uncertainty, dreams, intuition", "emerging clarity, lingering fears"),
    "The Sun": ("joy, clarity, vitality", "muted optimism, delayed clarity"),
    "Judgement": (
        "reflection, awakening, answering a call",
        "self-criticism, postponing a decision",
    ),
    "The World": (
        "completion, integration, closing a cycle",
        "unfinished business, delayed closure",
    ),
}

RANKS = (
    "Ace",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Page",
    "Knight",
    "Queen",
    "King",
)

# Upright and reversed associations in rank order, Ace through King.
MINOR = {
    "Wands": (
        ("inspiration, a new undertaking", "false start, delayed inspiration"),
        ("planning, choosing a direction", "hesitation, limited outlook"),
        ("expansion, looking ahead", "delay, unmet expectations"),
        ("celebration, homecoming", "uneasy homecoming, private celebration"),
        ("competition, clashing aims", "avoiding conflict, finding common ground"),
        ("recognition, shared victory", "overlooked effort, shaken confidence"),
        ("holding ground, defending a position", "overwhelm, reconsidering a fight"),
        ("momentum, swift communication", "delays, crossed signals"),
        ("resilience, guarded persistence", "exhaustion, rigid defences"),
        ("burden, carrying responsibility", "delegation, releasing a burden"),
        ("enthusiasm, exploration", "scattered energy, hesitation"),
        ("bold action, pursuit", "haste, erratic momentum"),
        ("creative confidence, generosity", "self-doubt, demanding attention"),
        ("vision, enterprising leadership", "impatience, domineering leadership"),
    ),
    "Cups": (
        ("a new feeling, emotional openness", "withheld feeling, self-care"),
        ("partnership, mutual affection", "disconnection, unequal exchange"),
        ("friendship, shared celebration", "social strain, exclusion"),
        (
            "withdrawal, an overlooked offer, reconsideration",
            "renewed interest, noticing an opportunity",
        ),
        ("grief, loss, what still remains", "acceptance, recovering hope"),
        ("memory, familiarity, kindness", "idealizing the past, moving on"),
        ("many possibilities, wishful thinking", "narrowing choices, gaining focus"),
        (
            "leaving the familiar, seeking meaning",
            "reluctance to leave, revisiting a choice",
        ),
        ("contentment, personal satisfaction", "fleeting gratification, unmet needs"),
        ("belonging, shared happiness", "disagreement, strained expectations"),
        ("curiosity, a tender invitation", "blocked feelings, insecurity"),
        ("an emotional offer, idealism", "inconsistency, idealization"),
        ("empathy, compassionate attention", "overextension, weak boundaries"),
        ("emotional steadiness, understanding", "suppressed emotion, volatility"),
    ),
    "Swords": (
        ("clarity, insight, a decision", "confusion, misunderstanding"),
        ("stalemate, a difficult choice", "indecision, information overload"),
        ("heartache, disappointment", "healing, releasing hurt"),
        ("rest, recovery, contemplation", "restlessness, returning to action"),
        ("conflict, the cost of winning", "reconciliation, lingering resentment"),
        (
            "transition, moving toward calmer conditions",
            "resistance to a transition, unfinished matters",
        ),
        ("strategy, secrecy, indirect action", "disclosure, reconsidering a strategy"),
        (
            "restriction, perceived powerlessness",
            "finding options, releasing a limiting belief",
        ),
        ("worry, rumination, sleeplessness", "seeking support, facing a fear"),
        ("a difficult ending, exhaustion", "recovery, resisting an ending"),
        ("curiosity, scrutiny, vigilance", "hasty words, unfocused curiosity"),
        ("decisive action, intellectual drive", "recklessness, scattered intent"),
        ("discernment, candor, boundaries", "harsh judgment, defensiveness"),
        ("reason, principled authority", "rigid thinking, misuse of authority"),
    ),
    "Pentacles": (
        (
            "a tangible opportunity, a new foundation",
            "a missed opportunity, weak planning",
        ),
        ("juggling demands, adaptability", "overcommitment, lost balance"),
        (
            "craft, collaboration, shared standards",
            "poor coordination, overlooked contributions",
        ),
        ("security, holding resources closely", "loosening control, insecurity"),
        ("hardship, exclusion, help nearby", "finding support, gradual recovery"),
        ("giving and receiving, generosity", "unequal exchange, strings attached"),
        ("patience, reviewing an investment", "impatience, reassessing effort"),
        (
            "practice, apprenticeship, skilled work",
            "routine without progress, perfectionism",
        ),
        ("self-reliance, enjoying earned security", "dependence, fragile security"),
        (
            "legacy, family resources, continuity",
            "disputed inheritance, strained foundations",
        ),
        ("study, practical beginnings", "procrastination, poor follow-through"),
        ("diligence, routine, patient effort", "stagnation, inflexibility"),
        ("practical care, resourcefulness", "overwork, neglected personal needs"),
        ("stewardship, material stability", "possessiveness, poor stewardship"),
    ),
}

_major_names = {name.removeprefix("The ").casefold(): name for name in MAJOR}
_major_names.update(
    {"judgment": "Judgement", "fortitude": "Strength", "hanged one": "The Hanged Man"}
)
_ranks = {rank.casefold(): rank for rank in RANKS}
_ranks.update({str(n): rank for n, rank in enumerate(RANKS[:10], 1)})
_ranks.update(dict(zip("i ii iii iv v vi vii viii ix x".split(), RANKS[:10])))
_suits = {
    word: suit
    for suit, words in {
        "Wands": "wand wands rod rods staff staffs staves batons",
        "Cups": "cup cups chalice chalices",
        "Swords": "sword swords blade blades",
        "Pentacles": "pentacle pentacles coin coins disc discs disk disks",
    }.items()
    for word in words.split()
}
_short_ranks = dict(
    zip(("a", "2", "3", "4", "5", "6", "7", "8", "9", "10", "p", "kn", "q", "k"), RANKS)
)
_short_suits = dict(zip("wcsp", MINOR))


def _choices(names):
    return "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))


_cards = re.compile(
    rf"\b(?:(?:the\s+)?(?P<major>{_choices(_major_names)})"
    rf"|(?P<rank>{_choices(_ranks)})\s+(?:of\s+)?(?P<suit>{_choices(_suits)})"
    rf"|(?P<compact>{_choices(_short_ranks)})(?P<initial>[wcsp]))\b",
    re.I,
)
_orientation = r"upright|reversed|reverse|rev|rx"
_before = re.compile(rf"\b({_orientation})\s+(?:the\s+)?$", re.I)
_after = re.compile(rf"^[ \t]*(?:[\[(][ \t]*)?({_orientation})\b", re.I)
_domain = re.compile(
    r"\btarot\b|\barcana\b|\b(?:card|cards|my|your|this|the)\s+spread\b"
    r"|\b(?:reading|interpretation) of (?:the|these|my) cards\b",
    re.I,
)
_reference = re.compile(
    r"\b(?:spread|tarot|cards?|reading|interpret|selected|those|them|draw|drew|pulled|"
    r"future|past|present|mean|means|meaning|positions?)\b",
    re.I,
)
_separator = re.compile(r"\s*(?:[,;/+&|→–—-]|\band\b|\bthen\b)\s*", re.I)
_before_card = re.compile(r"\b(?:cards?\s*[:=]|drew|pulled)\s*$", re.I)
_after_card = re.compile(r"^\s+card\b", re.I)
_message_lookup = re.compile(
    r"\bwho\s+(?:posted|sent|wrote|said|shared|mentioned|asked|replied|drew|pulled)\b"
    r"|\b(?:what|when|where)\s+(?:did|was|were)\b[^?\n]{0,60}\b(?:post(?:ed)?|sent|send|said|say|mentioned)\b"
    r"|\b(?:quote|find|locate|show|retrieve|copy|link|repeat|search for|look up)\b[^?\n]{0,50}\b(?:message|post|comment|thread|chat)\b"
    r"|\b(?:quote|requote)\b",
    re.I,
)


def _matches(text):
    found = []
    for match in _cards.finditer(text):
        # A quantity followed by the substance ("four cups of tea") is ordinary prose.
        if match["suit"] and re.match(r"\s+of\s+\w", text[match.end() :], re.I):
            continue
        found.append(match)
    return found


def _card_list(text, found):
    return len(found) >= 2 and all(
        not _separator.sub("", text[a.end() : b.start()]).strip()
        for a, b in zip(found, found[1:])
    )


def _symbol(match, text):
    if match["major"]:
        name = _major_names[match["major"].casefold()]
        themes = MAJOR[name]
    else:
        if match["compact"]:
            rank, suit = (
                _short_ranks[match["compact"].casefold()],
                _short_suits[match["initial"].casefold()],
            )
        else:
            rank, suit = (
                _ranks[match["rank"].casefold()],
                _suits[match["suit"].casefold()],
            )
        name = f"{rank} of {suit}"
        themes = MINOR[suit][RANKS.index(rank)]
    orientation = _after.match(text[match.end() :]) or _before.search(
        text[: match.start()]
    )
    reversed_card = orientation and orientation[1].casefold() != "upright"
    label = f"{name} reversed" if reversed_card else name
    return label, themes[1 if reversed_card else 0]


def tarot_symbols(request, context=""):
    """Return ordered (card label, themes) pairs for a request for interpretation."""
    if not isinstance(request, str):
        return []
    request = request[:4000]
    if _message_lookup.search(request):
        return []
    context = context[-4000:] if isinstance(context, str) else ""
    found = _matches(request)
    explicit = bool(_domain.search(request))
    card_question = bool(_reference.search(request))
    named_minor = any(m["suit"] and " of " in m[0].lower() for m in found)
    listed = _card_list(request, found)
    named_draw = any(
        _before_card.search(request[: m.start()])
        or _after_card.match(request[m.end() :])
        for m in found
    )
    # An isolated sequence of card notation is also a recognizable spread.
    shorthand = listed and any(m["compact"] for m in found)
    if found and (
        explicit
        or named_minor
        or named_draw
        or shorthand
        or (listed and card_question)
        or (_domain.search(context) and card_question)
    ):
        text = request
    elif card_question and context:
        text = context
        found = _matches(text)
        if not (
            explicit
            or _domain.search(text)
            or _card_list(text, found)
            or any(m["suit"] and " of " in m[0].lower() for m in found)
        ):
            return []
    else:
        return []
    return [_symbol(m, text) for m in found[:10]]


def tarot_context(request, context=""):
    """Compact decoder reference for the same symbols used to check reading coverage."""
    symbols = tarot_symbols(request, context)
    if not symbols:
        return ""
    return "Tarot symbolism, in supplied order. " + " | ".join(
        f"{name}: {themes}" for name, themes in symbols
    )
