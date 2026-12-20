"""Carry a chosen conversational subject from a resident's plan to the words delivered."""

import json
import re
from hashlib import sha256

from quinella_encounters import activity_scopes


def subject_of(activity, listener):
    """Extract a conversational topic without turning a private thought into an invitation."""
    if not activity or not listener:
        return None
    name = re.escape(listener)
    lead = r"^(?:I (?:want to|will|plan to|would like to) |I'd like to |I'll )?"
    target = rf"(?:{name}|you|the (?:visitor|listener))"
    patterns = (
        ("ask", rf"ask\s+{target}\s+about\s+(.+)"),
        ("ask whether", rf"ask\s+{target}\s+(?:whether|if)\s+(.+)"),
        ("discuss", rf"(?:talk|speak|chat)\s+(?:to|with)\s+{target}\s+about\s+(.+)"),
        ("share", rf"(?:tell|remind)\s+{target}\s+(?:about|of|that)\s+(.+)"),
        ("discuss", rf"discuss\s+(.+?)\s+with\s+{target}"),
    )
    for mode, expression in patterns:
        match = re.fullmatch(lead + expression, activity.strip(" .!?"), re.I)
        if match:
            topic = match.group(1).strip(" .!?")
            if topic:
                return mode, topic
    return None


def names_subject(subject, words):
    expected = set(activity_scopes(subject))
    if expected:
        return expected.issubset(activity_scopes(words))
    from cardinal_preferences import content
    from embodied_policy import vector
    from torch.nn.functional import cosine_similarity

    common = {
        "something",
        "anything",
        "someone",
        "thing",
        "feeling",
        "feelings",
        "about",
        "talking",
        "discussing",
    }
    terms = content(subject) - common
    if not terms:
        return False
    overlap = terms & content(words)
    if len(overlap) >= min(2, len(terms)):
        return True
    return float(cosine_similarity(vector(words), vector(subject), dim=0)) >= 0.65


def asks_listener(line):
    return "?" in line or bool(
        re.match(
            r"^(?:please )?(?:tell me|let me know|how do you|what do you|would you|could you|do you)\b",
            line,
            re.I,
        )
    )


def asks_for_topic(line):
    return bool(
        re.search(
            r"\bwhat (?:exactly |specifically )?(?:did you (?:want|mean) to (?:ask|say|discuss)|"
            r"were you (?:going to ask|thinking (?:of|about))|(?:are you|were you) (?:asking|talking) about|"
            r"do you want to (?:ask|talk about|discuss)|are you thinking (?:of|about))\b|"
            r"\bwhat(?:'s| is) (?:actually |really )?on your mind\b",
            line.replace("’", "'"),
            re.I,
        )
    )


def recalls_question(line):
    return bool(
        re.search(
            r"\bwhat (?:exactly |specifically )?(?:did you (?:want|mean) to ask|were you (?:going to ask|asking))\b",
            line,
            re.I,
        )
    )


def reports_privacy(words):
    return bool(
        re.search(
            r"\b(?:(?:keep|kept|keeping|leave|left) (?:[\w'’ -]{1,36} )?(?:private|to myself|unsaid|unasked)|"
            r"(?:rather|prefer) not (?:to )?(?:ask|say|share|discuss|talk|get into|go into)|"
            r"(?:decided not to|didn['’]t want to) (?:ask|share|discuss|bring (?:it|that) up)|"
            r"(?:it['’]s|that['’]s) (?:a little |too )?personal)\b",
            words,
            re.I,
        )
    )


def recalled_subject(subject):
    """Quote the subject of a recorded intention without claiming the question was spoken."""
    mode, topic = subject
    if mode not in {"ask", "discuss"} or not topic or len(topic) > 240:
        return ""
    if topic.startswith("/") or any(char in topic for char in "\r\n{}"):
        return ""
    return topic[0].upper() + topic[1:].rstrip(".!?") + "."


def saved_question(resident, recipient, opening):
    """Join an acknowledged opening to the resident's original plan after a reconnect."""
    if not opening:
        return {}
    event, words = opening
    for receipt in reversed(resident.speech_receipts.values()):
        if (
            receipt.get("initiative_event") != event
            or receipt.get("recipient") != recipient
        ):
            continue
        listener, plan = receipt.get("initiated_with"), receipt.get("planned_activity")
        subject = subject_of(plan, listener)
        if not subject or receipt.get("sha256") != sha256(words.encode()).hexdigest():
            break
        mode, topic = subject
        named = names_subject(topic, words) and (
            not mode.startswith("ask") or asks_listener(words)
        )
        return dict(
            activity=plan,
            listener=listener,
            recipient=recipient,
            words=words,
            state="delivered" if named else "draft missed topic",
            topic_named=named,
            speech_act="question about willingness"
            if mode == "ask whether"
            else "discussion",
        )
    return {}


def topic_speech(
    subject,
    *,
    listener,
    generate,
    recent=(),
    feedback=None,
    reporting=False,
    select=None,
):
    """Only model-authored speech can leave this function; uncertainty and silence remain observable."""
    from cardinal_dialogue import repeated_answer

    mode, topic = subject
    evidence = feedback if feedback is not None else {}
    evidence.update(
        topic=topic,
        topic_named=False,
        speech_act="question about willingness"
        if mode == "ask whether"
        else "discussion",
    )
    task = (
        "Answer the listener who asked what you wanted to discuss. Name the particular subject in your own words."
        if reporting
        else "Ask the listener their own views on the specified subject, in one short, direct question."
        if mode == "ask"
        else "Ask the listener directly whether they would like the specified activity."
        if mode == "ask whether"
        else "Bring up the specified subject with the listener in one natural spoken sentence."
    )
    instruction = (
        task + " Name the subject specifically, using its name or a precise synonym. "
        "Speak to the listener. Return only your sentence. You may return null to keep the thought private."
    )
    slot = re.compile(r"\[TOPIC\]|\{TOPIC\}|\bTOPIC\b")
    for attempt in range(2):
        evidence["attempts"] = attempt + 1
        separate_wording = (
            attempt > 0 and mode == "ask" and not reporting and select is not None
        )
        details = dict(listener=listener, subject=topic)
        if separate_wording:
            instruction = (
                "Compose a short question asking the listener for their view. Use the single word TOPIC "
                "as the place for its subject. Return just your question or null for silence."
            )
            details["subject"] = "TOPIC"
        messages = [
            dict(role="system", content=instruction),
            dict(role="user", content=json.dumps(details, ensure_ascii=False)),
        ]
        raw = generate(messages, attempt)
        words = raw.strip() if isinstance(raw, str) else ""
        if words.startswith(("{", '"')):
            try:
                parsed = json.loads(words)
                if isinstance(parsed, dict):
                    parsed = parsed["say"] if set(parsed) == {"say"} else ""
                words = "null" if parsed is None else parsed
            except (ValueError, TypeError):
                words = ""
        words = " ".join(words.split()) if isinstance(words, str) else ""
        if words.casefold() in {"null", "silence", "silent", "(silence)"}:
            evidence["outcome"] = "kept private"
            return ""
        if re.match(
            r"^i(?:['’]d| would) rather (?:not (?:say|discuss|share|talk)|keep (?:it|that|this) (?:private|to myself))\b",
            words,
            re.I,
        ):
            evidence["outcome"] = "kept private"
            return words if reporting else ""
        # The planner supplied the noun phrase. On retry the resident can write its
        # surrounding words without spending another decode on the same phrase.
        slotted = attempt > 0 and len(slot.findall(words)) == 1
        if slotted:
            words = slot.sub(lambda _: topic, words)
        if (
            len(words) <= 320
            and not words.startswith("/")
            and not any(c in words for c in "{}")
            and names_subject(topic, words)
            and (reporting or not mode.startswith("ask") or asks_listener(words))
        ):
            if repeated_answer(
                words, [prior for prior in recent if names_subject(topic, prior)]
            ):
                evidence["outcome"] = "already said"
                return ""
            if separate_wording:
                decision_prompt = [
                    dict(
                        role="system",
                        content="Decide whether you personally want to say the exact question aloud to this listener now. You can keep it private.",
                    ),
                    dict(
                        role="user",
                        content=json.dumps(
                            dict(
                                listener=listener,
                                chosen_subject=topic,
                                exact_question=words,
                            ),
                            ensure_ascii=False,
                        ),
                    ),
                ]
                decision = select(decision_prompt, ["keep private", "speak"])
                evidence["wording_decision"] = decision
                if decision != "speak":
                    evidence["outcome"] = (
                        "kept private"
                        if decision == "keep private"
                        else "no wording decision"
                    )
                    return ""
            evidence.update(
                topic_named=True,
                outcome="worded",
                wording="model phrasing with chosen subject"
                if slotted
                else "model sentence",
            )
            return words
        evidence["outcome"] = "draft missed topic" if words else "no usable wording"
        instruction = (
            task
            + " Write your own sentence, using the single uppercase word TOPIC where the supplied subject goes. "
            "The listener will hear the subject in that position. Return only the sentence or null for silence."
        )
    return ""


def record_final_subject(subject, words, evidence):
    """The final spoken text may come from normal conversational recall after a missed draft."""
    result = dict(
        evidence or {}, topic=subject, topic_named=names_subject(subject, words)
    )
    if result["topic_named"] and result.get("outcome") not in {
        "worded",
        "recalled delivered question",
        "recalled intended subject",
    }:
        result["outcome"] = "named in conversation"
    result["verified_on"] = "final words"
    return result
