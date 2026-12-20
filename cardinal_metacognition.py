"""Heuristic turn-complexity scorer and short scratchpad prompt/validator.

Uses weighted regex cues plus optional runtime state floats to decide whether to run a
short private scratchpad pass before generating a reply, then validates the draft against
repetition, missing-evidence contradictions, and optional blocked scene terms.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class CognitiveAssessment:
    load: float
    conflict: float
    should_deliberate: bool
    reasons: tuple[str, ...]


_EPISTEMIC_CUES = re.compile(
    r"\b(identical|unmarked|unlabeled|tags? fell off|without opening|sealed|welded|soldered|"
    r"locked|opaque|no window|no note|never told|forgot which|forgot who|not inspected|nobody checked|"
    r"nobody confirmed|not confirmed|cannot see|can't see|unknown)\b",
    re.I,
)
_CAUSAL_CUES = re.compile(
    r"\b(same (?:time|second|moment|morning|evening)|simultaneous|distinguish|single (?:check|test)|"
    r"control group|confound|for certain|for sure|prove|burned out|tripped|breaker|caused|cause)\b",
    re.I,
)
_RULE_CUES = re.compile(
    r"\b(every|only|whenever|guarantees?|conclude|implies?|necessarily|must be|under this rule)\b",
    re.I,
)
_UPDATE_CUES = re.compile(
    r"\b(update|correction|replaced|swapped|traded|handed|passed|moved|changed|instead|took over)\b",
    re.I,
)
_QUANT_CUES = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\b(?:probability|chance|percent|ratio|rate|average|total|cost|price|speed|"
    r"distance|hours?|minutes?|ways|combinations|equation|solve|more than|less than|twice|half|triple)\b)",
    re.I,
)
_MULTI_PART = re.compile(
    r"\?[^?]{6,}\?|\band (?:where|who|what|which|how|can you|does it)\b", re.I
)
_PLANNING_CUES = re.compile(
    r"\b(strategy|plan ahead|tradeoff|trade-off|better to|compare|prioritize|priority|survive|"
    r"step by step|walk me through|what happens if|suppose|assuming|given that)\b",
    re.I,
)

# Default out-of-context entity filter for courtyard checkpoints.
_DEFAULT_BLOCKED_TERMS = ("trellis", "folio", "chisel")
_UNCERTAINTY_WORDS = re.compile(
    r"\b(cannot|can't|don't know|do not know|impossible|not enough|unknown|uncertain|"
    r"cannot be determined|not guaranteed|no way to|unable to|unsure|neither|cannot say|cannot tell)\b",
    re.I,
)


def assess_cognitive_load(
    question: str,
    history: list[str] | tuple[str, ...] = (),
    *,
    pathways: dict | None = None,
    regulation: dict | None = None,
    has_certificate: bool = False,
) -> CognitiveAssessment:
    """Compute a heuristic complexity score from text cues and optional state floats."""
    if not isinstance(question, str) or not question.strip():
        return CognitiveAssessment(0.0, 0.0, False, ())
    if has_certificate:
        return CognitiveAssessment(0.65, 0.05, False, ("certified_cortex",))

    q = question.strip()
    joined = (
        (" ".join(str(h) for h in history[-4:]) + " " + q).strip() if history else q
    )
    reasons: list[str] = []
    load = 0.0
    conflict = 0.0

    if len(q.split()) < 8 and not re.search(r"\d", q) and not _EPISTEMIC_CUES.search(q):
        return CognitiveAssessment(0.10, 0.0, False, ())

    if _EPISTEMIC_CUES.search(joined):
        load += 0.34
        conflict += 0.35
        reasons.append("epistemic_uncertainty")
    if _CAUSAL_CUES.search(q):
        load += 0.32
        conflict += 0.25
        reasons.append("causal_inference")
    if _RULE_CUES.search(q):
        load += 0.30
        conflict += 0.22
        reasons.append("rule_logic")
    if _UPDATE_CUES.search(joined) and (len(history) >= 1 or len(q.split()) >= 16):
        load += 0.32
        conflict += 0.20
        reasons.append("working_memory_update")
    if re.search(r"\d", q) and _QUANT_CUES.search(q):
        load += 0.36
        conflict += 0.18
        reasons.append("quantitative_reasoning")
    if _MULTI_PART.search(q):
        load += 0.18
        reasons.append("multi_part_query")
    if _PLANNING_CUES.search(q) and len(q.split()) >= 10:
        load += 0.26
        conflict += 0.12
        reasons.append("strategic_planning")
    if len(q.split()) >= 28:
        load += 0.12
        reasons.append("high_context_density")

    reg = regulation or {}
    pw = pathways or {}
    cur = float(reg.get("curiosity", 0.0) or 0.0)
    surp = float(reg.get("surprise", 0.0) or 0.0)
    sal = float(reg.get("cortical_salience", 0.0) or 0.0)
    exec_f = float(reg.get("executive_focus", 0.0) or 0.0)
    h01_cur = float((pw.get("curiosity") or {}).get("h01", 0.0) or 0.0)
    fly_startle = float((pw.get("startle") or {}).get("fly", 0.0) or 0.0)
    state_boost = min(
        0.20,
        0.14 * cur
        + 0.16 * surp
        + 0.12 * sal
        + 0.14 * exec_f
        + 0.35 * h01_cur
        + 0.20 * fly_startle,
    )
    if reasons:
        load += state_boost
        conflict += min(0.15, 0.25 * surp + 0.25 * fly_startle)

    load = round(min(1.0, load), 3)
    conflict = round(min(1.0, conflict), 3)
    should = bool(reasons) and (load >= 0.52 or (len(reasons) >= 2 and load >= 0.45))
    return CognitiveAssessment(load, conflict, should, tuple(reasons))


def build_deliberation_messages(
    dialogue_turns: list[dict], assessment: CognitiveAssessment
) -> list[dict]:
    """Build a compact scratchpad prompt from recent user/assistant turns."""
    focus_hints = []
    if "epistemic_uncertainty" in assessment.reasons:
        focus_hints.append(
            "Check whether a key detail is missing, unlabeled, hidden, forgotten, or unconfirmed—"
            "if so, CONCLUSION must state that it cannot be determined; do not guess."
        )
    if "working_memory_update" in assessment.reasons:
        focus_hints.append(
            "Track the latest entity/owner/location after each swap or update step by step."
        )
    if "rule_logic" in assessment.reasons:
        focus_hints.append(
            "Distinguish 'Every A is B' (B does not prove A) from 'Only A is B' (B guarantees A)."
        )
    if "causal_inference" in assessment.reasons:
        focus_hints.append(
            "Check for shared alternative causes, confounding variables, or a single discriminating test."
        )
    if "quantitative_reasoning" in assessment.reasons:
        focus_hints.append(
            "Compute exact numbers step by step, and flag if a required number is missing."
        )
    hint = (
        " ".join(focus_hints)
        if focus_hints
        else "Check all stated facts and missing information carefully."
    )

    sys_prompt = (
        "Private analytical scratchpad (not shown to the speaker). "
        "Reason in 2-4 crisp lines:\n"
        "FACTS: latest given facts and anything missing/unverified.\n"
        "CHECK: logic, calculation, or alternative cause.\n"
        "CONCLUSION: the answer in one plain sentence.\n" + hint
    )
    clean_turns = [
        dict(role=t["role"], content=t["content"])
        for t in dialogue_turns
        if t.get("role") in ("user", "assistant")
    ]
    return [{"role": "system", "content": sys_prompt}, *clean_turns[-6:]]


def verify_deliberation(
    thought: str,
    question: str,
    assessment: CognitiveAssessment,
    *,
    blocked_terms: tuple[str, ...] = _DEFAULT_BLOCKED_TERMS,
) -> tuple[str, float, bool]:
    """Validate a scratchpad draft for repetition, missing-evidence claims, and blocked terms."""
    text = " ".join((thought or "").split()).strip()
    if not text or len(text) < 12:
        return "", min(1.0, assessment.conflict + 0.25), False

    low = text.casefold()
    q_low = (question or "").casefold()
    extra_conflict = 0.0

    for term in blocked_terms:
        if re.search(rf"\b{re.escape(term)}\b", low) and not re.search(
            rf"\b{re.escape(term)}\b", q_low
        ):
            return "", min(1.0, assessment.conflict + 0.55), False

    words = low.split()
    if len(words) >= 18:
        bigrams = list(zip(words, words[1:]))
        unique_ratio = len(set(bigrams)) / max(1, len(bigrams))
        if unique_ratio < 0.52:
            return "", min(1.0, assessment.conflict + 0.45), False

    if re.search(
        r"\b(as an ai|ai assistant|language model|don't have a physical)\b", low
    ):
        extra_conflict += 0.20
        text = re.sub(
            r"[^.!?]*\b(?:as an ai|ai assistant|language model|do(?:n't| not) have a physical)[^.!?]*[.!?]?",
            "",
            text,
            flags=re.I,
        ).strip()

    m_conc = re.search(r"CONCLUSION:\s*(.+)$", text, re.I)
    m_check = re.search(r"CHECK:\s*(.+?)(?:\s+CONCLUSION:|$)", text, re.I)
    if m_conc:
        conc = m_conc.group(1).strip()
        chk = m_check.group(1).strip() if m_check else ""
        note = (
            f"{chk} Therefore: {conc}" if chk and len(chk) + len(conc) < 280 else conc
        )[:320]
    else:
        note = text[:300]

    if "epistemic_uncertainty" in assessment.reasons and _EPISTEMIC_CUES.search(q_low):
        conc_check = (m_conc.group(1).strip() if m_conc else note).casefold()
        if not _UNCERTAINTY_WORDS.search(conc_check) and re.search(
            r"\b(yes|is still|definitely|certainly|must be)\b", conc_check
        ):
            return "", min(1.0, assessment.conflict + 0.50), False

    if not note:
        return "", min(1.0, assessment.conflict + 0.25), False
    return note, round(min(1.0, assessment.conflict + extra_conflict), 3), True
