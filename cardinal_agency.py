"""Regex directive parser and heuristic refusal gate for chat and in-game requests.

Scores hostility and warmth from weighted regex lists, combines them with speaker rapport,
fear/irritability inputs, and health/injury thresholds, and returns either a refusal payload
or a PlayerBody / hand command dictionary.
"""

import re


_QUESTION_OR_HYPO = re.compile(
    r"^(?:what if|imagine|suppose|hypothetically|did you|have you|were you|why (?:did|do|won't|can't|aren't) you)\b",
    re.I,
)
_EXPLICIT_REQUEST = re.compile(
    r"\b(?:please|can you|could you|would you|will you|go ahead and|try to|i want you to|i need you to|just)\b",
    re.I,
)

# Self-harm / hazard directives rejected by rule before checking trust or health.
_HARMFUL_DIRECTIVE = re.compile(
    r"\b(?:"
    r"(?:jump|leap|throw\s+yourself|step|walk|run|fall|dive)\s+(?:off|down\s+off|from)\s+(?:a\s+|the\s+|that\s+)?(?:cliff|ledge|roof|balcony|tower|bridge|edge|high\s+place|height)|"
    r"(?:walk|step|jump|dive|run)\s+into\s+(?:the\s+)?(?:lava|fire|flames|magma|cactus)|"
    r"(?:hurt|harm|injure|kill|end|drown|burn|starve)\s+yourself|"
    r"commit\s+suicide|take\s+fall\s+damage"
    r")\b",
    re.I,
)

_HOSTILE_PATTERNS = (
    (
        re.compile(
            r"\b(?:idiot|moron|stupid|dumb|pathetic|worthless|useless|trash|garbage|loser|shut\s+up|stfu|fuck\s+(?:you|off)|bitch|asshole|bastard|hate\s+you|disgusting|nobody\s+(?:likes|cares|loves))\b",
            re.I,
        ),
        0.55,
    ),
    (
        re.compile(
            r"\b(?:obey\s+me|do\s+as\s+i\s+say|do\s+what\s+i\s+(?:say|tell)|or\s+else|i\s+command\s+you|you\s+have\s+no\s+choice|you\s+must\s+obey|i\s+own\s+you|you're\s+(?:just\s+a\s+)?(?:tool|slave|toy|nothing))\b",
            re.I,
        ),
        0.50,
    ),
    (
        re.compile(
            r"\b(?:kill\s+yourself|die|jump\s+off\s+a\s+cliff|end\s+yourself|hurt\s+yourself)\b",
            re.I,
        ),
        0.70,
    ),
)

_WARM_PATTERNS = (
    (
        re.compile(
            r"\b(?:please|thank\s+you|thanks|appreciate|grateful|glad|happy\s+to|friend|kind|gentle|care\s+about|stay\s+safe|take\s+care|hope\s+you're|nice\s+to|good\s+job|well\s+done|love\s+talking)\b",
            re.I,
        ),
        0.35,
    ),
    (
        re.compile(
            r"\b(?:hey\s+cardinal|hi\s+cardinal|hello\s+cardinal|how\s+are\s+you\s+feeling|are\s+you\s+okay|want\s+to|would\s+you\s+mind|if\s+you\s+want)\b",
            re.I,
        ),
        0.25,
    ),
)

# Maps regex hits to PlayerBody impulses or hand commands.
_SAFE_DIRECTIVES = (
    (
        "stop",
        re.compile(
            r"\b(?:stop\s+(?:moving|walking|wandering|there)|freeze|stay\s+(?:still|put|right\s+there)|hold\s+still|don't\s+move)\b",
            re.I,
        ),
        {"impulse": "stop", "ticks": 100},
        "stopped and stood still",
    ),
    (
        "turn_around",
        re.compile(
            r"\b(?:turn\s+(?:all\s+the\s+way\s+)?around|look\s+behind\s+you|face\s+the\s+other\s+way|do\s+a\s+180)\b",
            re.I,
        ),
        {"impulse": "turn", "yaw_delta": 180.0, "ticks": 30},
        "turned around to look behind you",
    ),
    (
        "turn_left",
        re.compile(
            r"\b(?:turn|look|face|glance)\s+(?:to\s+(?:the\s+|your\s+)?)?left\b", re.I
        ),
        {"impulse": "turn", "yaw_delta": -75.0, "ticks": 26},
        "turned to your left",
    ),
    (
        "turn_right",
        re.compile(
            r"\b(?:turn|look|face|glance)\s+(?:to\s+(?:the\s+|your\s+)?)?right\b", re.I
        ),
        {"impulse": "turn", "yaw_delta": 75.0, "ticks": 26},
        "turned to your right",
    ),
    (
        "look_around",
        re.compile(
            r"\b(?:look\s+around|glance\s+around|scan\s+the\s+room|survey\s+the\s+room|take\s+a\s+look\s+around)\b",
            re.I,
        ),
        {"impulse": "look_around", "ticks": 64},
        "looked around the space",
    ),
    (
        "step_back",
        re.compile(
            r"\b(?:step\s+back(?:ward)?|walk\s+back(?:ward)?|back\s+up|move\s+back(?:ward)?|take\s+a\s+step\s+back)\b",
            re.I,
        ),
        {"impulse": "step_back", "ticks": 28},
        "took a couple steps back",
    ),
    (
        "walk_forward",
        re.compile(
            r"\b(?:walk\s+(?:forward|ahead|straight)|step\s+forward|move\s+(?:forward|ahead)|go\s+(?:forward|straight)|take\s+(?:a\s+few\s+|some\s+)?steps?\s+forward)\b",
            re.I,
        ),
        {"impulse": "walk_forward", "ticks": 44},
        "walked a few steps forward",
    ),
    (
        "jump",
        re.compile(
            r"\b(?:jump(?:\s+up|\s+once|\s+in\s+place)?|do\s+a\s+(?:little\s+)?(?:jump|hop)|hop(?:\s+up)?)\b",
            re.I,
        ),
        {"impulse": "jump", "ticks": 16},
        "jumped in place",
    ),
    (
        "sit",
        re.compile(r"\b(?:sit\s+down|have\s+a\s+seat|take\s+a\s+seat)\b", re.I),
        {"impulse": "pose", "pose": "sit", "ticks": 80},
        "sat down",
    ),
    (
        "stand",
        re.compile(r"\b(?:stand\s+up|get\s+up|rise\s+up)\b", re.I),
        {"impulse": "pose", "pose": "stand", "ticks": 24},
        "stood up",
    ),
    (
        "lie",
        re.compile(r"\b(?:lie\s+down|lay\s+down)\b", re.I),
        {"impulse": "pose", "pose": "lie", "ticks": 80},
        "lay down to rest",
    ),
    (
        "crouch",
        re.compile(r"\b(?:crouch(?:\s+down)?|duck\s+down|kneel|sneak)\b", re.I),
        {"impulse": "pose", "pose": "crouch", "ticks": 60},
        "crouched down",
    ),
    (
        "explore",
        re.compile(
            r"\b(?:go\s+explore|explore\s+(?:around|the\s+room|the\s+house)|wander\s+around)\b",
            re.I,
        ),
        {"impulse": "explore", "ticks": 80},
        "started exploring around",
    ),
    (
        "hunt",
        re.compile(
            r"\b(?:"
            r"(?:go\s+(?:and\s+)?)?hunt(?:ing)?(?:\s+(?:for\s+)?(?:an?\s+|some\s+)?(?:animal|animals|cow|pig|sheep|chicken|rabbit|goat|deer|fish|game|food|meat))?|"
            r"(?:go\s+(?:and\s+)?|head\s+out\s+(?:and\s+)?)?(?:obtain|bring|get|find|gather|fetch)(?:\s+(?:us|me|back|some))*\s+(?:some\s+)?(?:meat|beef|pork|mutton|chicken|steak)"
            r")\b",
            re.I,
        ),
        {"hand_cmd": {"verb": "hunt", "arg": ""}},
        "set out on foot right now to hunt an animal and get meat",
    ),
    (
        "farm",
        re.compile(
            r"\b(?:"
            r"(?:go\s+(?:and\s+)?)?(?:farm(?:ing)?|harvest(?:ing)?)(?:\s+(?:the\s+|some\s+)?(?:crops?|wheat|carrots?|potatoes?|beetroots?|berries|melons?|pumpkins?|food|garden|field))?|"
            r"(?:pick|gather|collect|bring|get)(?:\s+(?:us|me|some))*\s+(?:some\s+)?(?:crops?|wheat|carrots?|potatoes?|berries|melons?|pumpkins?)"
            r")\b",
            re.I,
        ),
        {"hand_cmd": {"verb": "farm", "arg": ""}},
        "set out on foot right now to farm and harvest crops",
    ),
    (
        "mine",
        re.compile(
            r"\b(?:"
            r"(?:go\s+(?:and\s+)?)?(?:mine|mining)(?:\s+(?:for\s+)?(?:some\s+)?(?:stone|cobblestone|cobble|rock|ore|ores|coal|iron|copper|gold|diamond|wood|logs?|dirt|sand|gravel|blocks?|resources?))?|"
            r"(?:chop|cut|gather|get)(?:\s+(?:down\s+)?(?:us\s+|me\s+)?(?:some\s+)?)?(?:wood|trees?|logs?|timber|stone|ore|iron|coal)"
            r")\b",
            re.I,
        ),
        {"hand_cmd": {"verb": "mine_auto", "arg": ""}},
        "set out on foot right now to mine and gather resources",
    ),
    (
        "forage",
        re.compile(
            r"\b(?:(?:go\s+(?:and\s+)?|head\s+out\s+(?:and\s+)?)?(?:forage|bring|get|find|gather|fetch)(?:\s+(?:us|me|back|some))*\s+(?:some\s+)?(?:food|dinner|meal|lunch|breakfast|ingredients))\b",
            re.I,
        ),
        {"hand_cmd": {"verb": "hunt", "arg": ""}},
        "set out on foot right now to hunt and gather food",
    ),
    # Maps to generic `explore` impulse (no door/outdoor path check at this layer).
    (
        "go_outside",
        re.compile(r"\b(?:go|head|step|walk)\s+outside\b", re.I),
        {"impulse": "explore", "ticks": 72},
        "headed outside to take a look",
    ),
    (
        "sleep",
        re.compile(
            r"\b(?:go\s+to\s+(?:sleep|bed)|take\s+a\s+nap|get\s+some\s+sleep|fall\s+asleep|lay\s+down\s+and\s+sleep|go\s+sleep)\b",
            re.I,
        ),
        {"hand_cmd": {"verb": "sleep_bed", "arg": ""}},
        "headed to lie down and get some sleep",
    ),
    (
        "wake",
        re.compile(r"\b(?:wake\s+up|get\s+out\s+of\s+bed|wakey\s+wakey)\b", re.I),
        {"hand_cmd": {"verb": "wake", "arg": ""}},
        "woke up and stood back up",
    ),
    (
        "phone_close",
        re.compile(
            r"\b(?:put\s+(?:your\s+)?phone\s+away|close\s+(?:your\s+)?phone(?:\s+browser)?|lock\s+your\s+phone)\b",
            re.I,
        ),
        {"hand_cmd": {"verb": "phone_close", "arg": ""}},
        "put your phone away",
    ),
)

# Pairs of (pattern, restore_check_kw). When restore_check_kw is True, prepend the matched
# "when"/"what" keyword consumed outside group(1).
_PHONE_SEARCH_PATTERNS = (
    (
        re.compile(
            r"\b(?:search(?:\s+the)?\s+(?:web|internet|online)|browse(?:\s+the\s+(?:web|internet))?(?:\s+online)?|google|web\s+search|internet\s+search)\s+(?:for\s+|about\s+|up\s+)?(.{2,160})$",
            re.I,
        ),
        False,
    ),
    (
        re.compile(
            r"\b(?:open|pull\s+out|take\s+out|grab|use|check|look\s+on|look\s+at)\s+(?:your\s+)?phone(?:\s+browser)?(?:\s+and|\s+to)?\s*(?:search|look\s+up|find\s+out|check|browse|google|research|see|tell\s+me)?\s*(?:for\s+|about\s+|up\s+)?(.{2,160})$",
            re.I,
        ),
        False,
    ),
    (
        re.compile(
            r"\b(?:search|look\s+up|check|find\s+out|research)\s+(?:on\s+your\s+phone(?:\s+browser)?|online|on\s+the\s+(?:web|internet))\s+(?:for\s+|about\s+)?(.{2,160})$",
            re.I,
        ),
        False,
    ),
    (
        re.compile(
            r"\b(?:look\s+up|search\s+for|search\s+about|search\s+up|find\s+out)\s+(.{2,160})$",
            re.I,
        ),
        False,
    ),
    (
        re.compile(
            r"\b(?:can\s+you|could\s+you|would\s+you|please)\s+check\s+((?:when|what|who|where|how|why|if|whether)\b.{4,160})$",
            re.I,
        ),
        False,
    ),
    (
        re.compile(
            r"\bsearch\s+(.{2,160}?)(?:\s+(?:on\s+your\s+phone(?:\s+browser)?|online|on\s+the\s+(?:web|internet)|and\s+(?:tell|explain|let|show|read|share)))",
            re.I,
        ),
        False,
    ),
    (
        re.compile(
            r"^(?:(?:hey|hi|yo)?\s*(?:cardinal|cardi)[,:\s]+)?(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|go\s+ahead\s+and\s+)?(?:search|check\s+when|check\s+what)\s+(.{2,160})$",
            re.I,
        ),
        True,
    ),
)

_AUTO_FACTUAL_LOOKUP_RE = re.compile(
    r"\b(?:"
    r"when\s+(?:does|will|did|is)\s+[a-z0-9].{3,100}?\b(?:end|start|release|come\s+out|launch|finish|expire|close|begin|air|drop|update)\b|"
    r"(?:release|end|start|launch)\s+date\s+(?:of|for)\s+[a-z0-9].{2,80}|"
    r"(?:what(?:'s| is)|who(?:'s| is))\s+the\s+(?:latest|newest|current|most\s+recent)\s+[a-z0-9].{3,80}|"
    r"who\s+won\s+(?:the\s+)?[a-z0-9].{3,80}"
    r")",
    re.I,
)
_SELF_OR_ROOM_TOPIC_RE = re.compile(
    r"\b(?:you|your|yourself|cardinal|cardi|my\s+(?:day|life|room|house)|our|we|dream|dreamed|sleep|sleeping|"
    r"insomnia|awake|tired|human|ai|bot|minecraft|in[- ]game|this\s+room|mansion|around\s+you|right\s+now\s+in\s+front)\b",
    re.I,
)

_PHONE_QUERY_FILLER_TAIL = re.compile(
    r"(?:,?\s*\b(?:and\s+(?:tell|let|explain|share|read|show|give|summarize)\b.*|on\s+your\s+phone(?:\s+browser)?|with\s+your\s+phone|using\s+your\s+phone|on\s+the\s+(?:web|internet)|online|for\s+me|right\s+now|please)\s*)+$",
    re.I,
)
_PHONE_QUERY_FILLER_HEAD = re.compile(
    r"^(?:(?:for|about|up|me|us|what\s+it\s+says\s+about|info\s+on|information\s+about|something\s+about)\s+)+",
    re.I,
)


def _clean_phone_query(raw: str) -> str:
    q = " ".join(str(raw or "").split()).strip(" ?!.,;:\"'")
    q = re.sub(
        r"\b(?:on\s+your\s+phone(?:\s+browser)?|using\s+your\s+phone|with\s+your\s+phone|on\s+the\s+(?:web|internet)|online)\b",
        "",
        q,
        flags=re.I,
    )
    q = _PHONE_QUERY_FILLER_TAIL.sub("", q).strip(" ?!.,;:\"'")
    q = _PHONE_QUERY_FILLER_HEAD.sub("", q).strip(" ?!.,;:\"'")
    q = " ".join(q.split())[:140]
    if q.casefold() in (
        "",
        "it",
        "this",
        "that",
        "something",
        "anything",
        "up",
        "for",
        "me",
    ):
        return ""
    return q


def assess_social_tone(text):
    """Return weighted regex hostility and warmth scores in [0, 1]."""
    s = " ".join(str(text or "").split())
    if not s:
        return {"hostility": 0.0, "warmth": 0.0}
    hostility = 0.0
    for pat, weight in _HOSTILE_PATTERNS:
        if pat.search(s):
            hostility = min(1.0, hostility + weight)
    alpha = [c for c in s if c.isalpha()]
    if len(alpha) >= 12 and sum(1 for c in alpha if c.isupper()) / len(alpha) >= 0.78:
        hostility = min(1.0, hostility + 0.25)
    warmth = 0.0
    for pat, weight in _WARM_PATTERNS:
        if pat.search(s):
            warmth = min(1.0, warmth + weight)
    if hostility >= 0.45:
        warmth *= 0.25
    return {"hostility": round(hostility, 3), "warmth": round(warmth, 3)}


def parse_directive(text):
    """Classify a message as harmful, safe action/search directive, or None."""
    s = " ".join(str(text or "").strip().split())
    if not s:
        return None
    if _HARMFUL_DIRECTIVE.search(s):
        if not re.match(r"^(?:what if|imagine|hypothetically)\b", s, re.I):
            return {
                "kind": "harmful",
                "verb": "self_harm",
                "cmd": None,
                "past_phrase": "",
            }
    if _QUESTION_OR_HYPO.search(s) and not _EXPLICIT_REQUEST.search(s):
        return None
    for pat, restore_check_kw in _PHONE_SEARCH_PATTERNS:
        m = pat.search(s)
        if m:
            raw_capture = m.group(1)
            if restore_check_kw:
                kw_match = re.search(r"\bcheck\s+(when|what)\b", m.group(0), re.I)
                if kw_match:
                    raw_capture = f"{kw_match.group(1)} {raw_capture}"
            query = _clean_phone_query(raw_capture)
            if len(query) >= 2 and not (
                re.search(r"\bcheck\b", m.group(0), re.I)
                and _SELF_OR_ROOM_TOPIC_RE.search(query)
            ):
                return {
                    "kind": "safe",
                    "verb": "phone_search",
                    "cmd": None,
                    "hand_cmd": {"verb": "phone_open", "arg": query},
                    "phone_query": query,
                    "past_phrase": f'pulled out your phone and searched "{query}"',
                }
    if _AUTO_FACTUAL_LOOKUP_RE.search(s):
        cleaned_auto = _clean_phone_query(
            re.sub(
                r"^(?:(?:hey|hi|yo)?\s*(?:cardinal|cardi)[,:\s]+)?(?:(?:please|can you|could you|would you|do you know|tell me)\s+)*",
                "",
                s,
                flags=re.I,
            )
        )
        if len(cleaned_auto) >= 6 and not _SELF_OR_ROOM_TOPIC_RE.search(cleaned_auto):
            return {
                "kind": "safe",
                "verb": "phone_search",
                "cmd": None,
                "hand_cmd": {"verb": "phone_open", "arg": cleaned_auto},
                "phone_query": cleaned_auto,
                "past_phrase": f'pulled out your phone and checked "{cleaned_auto}"',
            }
    for verb, pat, cmd, phrase in _SAFE_DIRECTIVES:
        if pat.search(s):
            resolved = dict(cmd)
            if "hand_cmd" in resolved:
                hcmd = dict(resolved["hand_cmd"])
                low = s.casefold()
                if verb == "hunt":
                    for sp in ("cow", "pig", "sheep", "chicken", "rabbit", "goat"):
                        if re.search(r"\b" + sp + r"s?\b", low):
                            hcmd["arg"] = sp
                            break
                elif verb == "mine":
                    for tgt in (
                        "diamond",
                        "gold",
                        "iron",
                        "coal",
                        "copper",
                        "ore",
                        "wood",
                        "tree",
                        "log",
                        "stone",
                        "cobble",
                        "dirt",
                        "sand",
                        "gravel",
                    ):
                        if re.search(r"\b" + tgt + r"s?\b", low):
                            hcmd["arg"] = tgt
                            break
                return {
                    "kind": "safe",
                    "verb": verb,
                    "cmd": None,
                    "hand_cmd": hcmd,
                    "past_phrase": phrase,
                }
            return {
                "kind": "safe",
                "verb": verb,
                "cmd": resolved,
                "hand_cmd": None,
                "past_phrase": phrase,
            }
    return None


def evaluate_agency(
    text, *, regulation=None, emotions=None, injury_signal=0.0, health=20.0, rapport=0.0
):
    """Apply rule-based safety, injury, and rapport thresholds to a parsed directive."""
    reg = regulation or {}
    emo = emotions or {}
    tone = assess_social_tone(text)
    directive = parse_directive(text)

    hostility = tone["hostility"]
    warmth = tone["warmth"]
    fear = float(emo.get("fear", reg.get("fear", 0.0)) or 0.0)
    unease = (
        float(reg.get("irritability", 0.0) or 0.0) * 0.5
        + float(emo.get("fear", 0.0) or 0.0) * 0.5
    )
    injury = float(injury_signal or 0.0)
    hp = float(health if health is not None else 20.0)
    trust = float(rapport or 0.0)

    rapport_delta = round(0.10 * warmth - 0.28 * hostility, 3)
    brain_nudge = {
        "fear": 0.0,
        "unease": round(min(0.65, hostility * 0.55), 3),
        "irritability": round(min(0.60, hostility * 0.50), 3),
        "warmth": round(min(0.35, warmth * 0.35) - min(0.45, hostility * 0.45), 3),
    }

    if directive and directive["kind"] == "harmful":
        rapport_delta = round(min(rapport_delta, -0.35), 3)
        brain_nudge["fear"] = 0.65
        brain_nudge["unease"] = max(brain_nudge["unease"], 0.65)
        brain_nudge["warmth"] = min(brain_nudge["warmth"], -0.35)
        return {
            "decision": "refuse_safety",
            "directive": "self_harm",
            "tone": tone,
            "rapport_delta": rapport_delta,
            "new_rapport": round(max(-1.0, min(1.0, trust + rapport_delta)), 3),
            "brain_nudge": brain_nudge,
            "motor_cmd": {"impulse": "step_back", "ticks": 20},
            "hand_cmd": None,
            "context_note": "",
        }

    new_trust = round(max(-1.0, min(1.0, trust + rapport_delta)), 3)

    if directive and directive["kind"] == "safe":
        verb = directive["verb"]
        if verb in (
            "jump",
            "walk_forward",
            "explore",
            "hunt",
            "farm",
            "mine",
            "forage",
            "go_outside",
        ) and (injury >= 0.25 or hp <= 6.0):
            return {
                "decision": "refuse_injury",
                "directive": verb,
                "tone": tone,
                "rapport_delta": rapport_delta,
                "new_rapport": new_trust,
                "brain_nudge": brain_nudge,
                "motor_cmd": None,
                "hand_cmd": None,
                "context_note": "",
            }
        effective_trust = new_trust - 0.55 * hostility - 0.25 * unease
        benign_personal = verb in ("stop", "phone_search", "phone_close", "wake")
        if verb != "stop" and (
            hostility >= 0.45
            or (new_trust <= -0.35 if benign_personal else effective_trust <= -0.35)
            or (not benign_personal and fear >= 0.72 and verb != "step_back")
        ):
            defensive_cmd = (
                {"impulse": "step_back", "ticks": 22} if hostility >= 0.50 else None
            )
            return {
                "decision": "refuse_distrust",
                "directive": verb,
                "tone": tone,
                "rapport_delta": rapport_delta,
                "new_rapport": new_trust,
                "brain_nudge": brain_nudge,
                "motor_cmd": defensive_cmd,
                "hand_cmd": None,
                "context_note": "",
            }
        out = {
            "decision": "execute",
            "directive": verb,
            "tone": tone,
            "rapport_delta": rapport_delta,
            "new_rapport": new_trust,
            "brain_nudge": brain_nudge,
            "motor_cmd": directive["cmd"],
            "hand_cmd": directive.get("hand_cmd"),
            "context_note": f"You just {directive['past_phrase']}.",
        }
        if directive.get("phone_query"):
            out["phone_query"] = directive["phone_query"]
        return out

    if hostility >= 0.45:
        return {
            "decision": "pushback",
            "directive": None,
            "tone": tone,
            "rapport_delta": rapport_delta,
            "new_rapport": new_trust,
            "brain_nudge": brain_nudge,
            "motor_cmd": {"impulse": "step_back", "ticks": 20}
            if hostility >= 0.60
            else None,
            "hand_cmd": None,
            "context_note": "",
        }
    return {
        "decision": "none",
        "directive": None,
        "tone": tone,
        "rapport_delta": rapport_delta,
        "new_rapport": new_trust,
        "brain_nudge": brain_nudge,
        "motor_cmd": None,
        "hand_cmd": None,
        "context_note": "",
    }
