"""Ground a resident's recollection in what the current audience could actually hear."""

import re

from torch.nn.functional import cosine_similarity
from embodied_policy import vector


def utterance_cue(line):
    text = line.strip(" ?!.,").casefold().replace("’", "'")
    text = re.sub(r"^(?:(?:but|so|wait|hey|well)[ ,]+)+", "", text)
    if re.search(
        r"\b(?:don'?t lie|not telling (?:me )?the truth|contradict(?:ed|ing) yourself|not what you said|weren'?t being honest|be honest|are you lying|you(?:'re|re| are) lying)\b",
        text,
    ):
        return "challenge", ""
    match = re.match(
        r"^(?:(?:didn'?t|did) you|you(?: just| earlier| previously)?) (?:say|said|mention|mentioned|tell me|told me)(?: that)?\s+(.+)",
        text,
    )
    if match:
        return "attribution", match[1]
    match = re.match(
        r"^(?:what (?:did|have) you (?:say|said|mention|mentioned)(?: earlier| before)? (?:about|regarding) |(?:you'?re|you are|you were|are you|were you)\s+)(.+)",
        text,
    )
    if (
        match
        and len(text.split()) <= 18
        and not re.search(
            r"\b(?:or|because|why|going to|able to|supposed to)\b", match[1]
        )
    ):
        return "reference", match[1]
    return None


def terms(words):
    neutral = {
        "i",
        "m",
        "ve",
        "re",
        "you",
        "your",
        "yours",
        "my",
        "mine",
        "it",
        "is",
        "was",
        "were",
        "am",
        "are",
        "have",
        "had",
        "feel",
        "feeling",
        "felt",
        "the",
        "a",
        "an",
        "that",
        "really",
        "very",
        "still",
        "just",
        "earlier",
        "now",
        "said",
        "would",
        "could",
        "like",
        "to",
        "do",
        "s",
        "t",
        "don",
        "didn",
        "not",
        "never",
        "about",
    }
    return {w for w in re.findall(r"[^\W_]+", words.casefold()) if w not in neutral}


def negated(words):
    return bool(
        re.search(
            r"\b(?:not|never|no longer|(?:don|didn|wasn|weren|isn|aren|can|couldn|wouldn)['’]?t)\b",
            words,
            re.I,
        )
    )


def heard_record(resident, delivery):
    # A generated reply can be saved before Paper acknowledges its broadcast.
    # Apply the delivery ledger first. Only then join to the exact recorded words.
    import hashlib

    needed = {r["event"] for r in delivery if not (r.get("words") or r["opening"])}
    answers = {}
    for i, receipt in reversed(resident.speech_receipts.items()) if needed else ():
        event = receipt.get("chat_event")
        if event not in needed or not 0 <= i < len(resident.dialogue):
            continue
        who, words = resident.dialogue[i]
        if who == "You" and hashlib.sha256(words.encode()).hexdigest() == receipt.get(
            "sha256"
        ):
            answers[event] = words
            needed.remove(event)
        if not needed:
            break
    return [
        {**r, "words": words}
        for r in delivery
        if (words := r.get("words") or r["opening"] or answers.get(r["event"]))
    ]


def evidence_for(line, record):
    cue = utterance_cue(line)
    if not cue:
        return None
    kind, topic = cue
    if kind == "challenge" or not terms(topic):
        # A correction like "be honest" refers back to the disputed statement.
        for previous in reversed(record):
            if not previous["question"]:
                continue
            prior = utterance_cue(previous["question"])
            if prior and prior[0] != "challenge" and terms(prior[1]):
                topic = prior[1]
                break
            if not prior:
                return None
    query = terms(topic)
    if not query:
        return None
    if kind == "reference" and re.search(r"\b(?:me|my|mine|us|our)\b", topic, re.I):
        return None
    # The visitor's "I" is the resident's "you" in an earlier quotation.
    owner = (
        "visitor" if re.match(r"^(?:i|i['’]m|my|mine|we|our)\b", topic, re.I) else None
    )
    if (
        re.match(r"^(?:you|you['’]re|your|yours)\b", topic, re.I)
        or kind == "reference"
        and not line.lstrip().casefold().startswith("what")
    ):
        owner = "resident"
    choices = []
    query_vector = vector(topic)
    for index, row in enumerate(record):
        words = row["words"]
        if len(words) > 500 or not terms(words) or negated(topic) != negated(words):
            continue
        if owner == "visitor" and re.match(
            r"^(?:i|i['’]m|my|mine|we|our)\b", words, re.I
        ):
            continue
        if owner == "resident" and re.match(
            r"^(?:you|you['’]re|your|yours)\b", words, re.I
        ):
            continue
        overlap = len(query & terms(words)) / len(query)
        # Skip recent denials and questions when seeking a claim the resident made.
        if words.rstrip().endswith("?"):
            continue
        semantic = float(cosine_similarity(query_vector, vector(words), dim=0))
        if not (overlap >= 0.5 and semantic >= 0.28 or semantic >= 0.78):
            continue
        choices.append((0.45 * overlap + 0.55 * semantic, index, row))
    if not choices:
        return None
    _, index, match = max(choices, key=lambda candidate: candidate[:2])
    after = [
        r for r in record[index + 1 :] if r["question"] and utterance_cue(r["question"])
    ]
    return dict(
        kind=kind,
        quote=match["words"],
        event=match["event"],
        seq=match["seq"],
        later=after[-1]["words"] if after else "",
    )


def recall_speech(stream, question, budget, control, evidence, generate):
    import json

    quote = evidence["quote"]
    prior = evidence["later"]
    from cardinal_conversation_memory import extra_question
    from cardinal_memory_voice import wording

    if not extra_question(question) and not re.search(
        r"\b(?:why|explain|how come|what else)\b", question, re.I
    ):
        if words := wording(evidence, control["seed"]):
            control["recall_rendering"] = "learned spoken memory"
            return words
    facts = {"your earlier words": quote}
    if prior:
        facts["your later answer"] = prior
    prompt = [
        dict(
            role="system",
            content="You are "
            + control["resident_name"]
            + ". You're talking to someone who heard you. "
            "Use your own words. Acknowledge your earlier remark in one short sentence. "
            + (
                "The person remembers it correctly. Take responsibility for the conflicting answer you gave them. "
                if prior
                else ""
            )
            + "Your conversation record: "
            + json.dumps(facts, ensure_ascii=False),
        ),
        dict(role="user", content=question),
    ]
    settings = {
        **control,
        "use_checkpoint_memory": False,
        "recent": [],
        "allow_repeat": True,
        "compact_native": False,
        "temperature": 0.2,
        "stream_short_sentences": True,
        "first_utterance": True,
    }
    settings.pop("observation_reference_messages", None)
    plain = quote.rstrip(".!?")
    for attempt in range(2 if prior else 1):
        if attempt:
            # Ask the same checkpoint to verbalize a pair of indexed utterances.
            # Resolve its references only after it has expressed who said what.
            prompt = [
                dict(
                    role="system",
                    content="Write one conversational first-person correction for a speaker who contradicted themself. Use EARLIER_WORDS as the literal placeholder for their first quotation and LATER_WORDS for their second. Your entire output is the speaker's reply.",
                ),
                dict(
                    role="user",
                    content=json.dumps(
                        dict(earlier=quote, later=prior, listener=question),
                        ensure_ascii=False,
                    ),
                ),
            ]
            settings["seed"] = (settings["seed"] + 2381) % (2**32)
        try:
            answer = "".join(
                generate(stream, prompt, min(budget, 40), settings)
            ).strip()
        except (ValueError, RuntimeError, OSError):
            answer = ""
        if control.get("trace_recall"):
            control.setdefault("recall_candidates", []).append(answer)
        if (
            attempt
            and (references := re.findall(r"\b(?:EARLIER_WORDS|LATER_WORDS)\b", answer))
            and references == ["EARLIER_WORDS", "LATER_WORDS"]
            and re.search(r"\bI\b", answer, re.I)
        ):
            answer = answer.replace("EARLIER_WORDS", "“" + quote + "”").replace(
                "LATER_WORDS", "“" + prior + "”"
            )
        denial = re.search(
            r"\b(?:never|didn['’]?t|did not|wouldn['’]?t) (?:say|mention|tell|call)\b|\b(?:as an ai|i(?:['’]m| am) (?:an? |just )?(?:assistant|language model))\b",
            answer,
            re.I,
        )
        clauses = re.split(
            r"[.!?;,]|\b(?:but|although|even though)\b", answer, flags=re.I
        )
        polarity_backed = plain.casefold() in answer.casefold() or any(
            negated(part) == negated(quote) and bool(terms(quote) & terms(part))
            for part in clauses
        )
        owns_error = bool(
            re.search(
                r"\b(?:you(?:['’]re| are) right|my (?:mistake|fault)|i (?:was wrong|misspoke|contradicted myself|did say|said)|i(?:['’]m| am) sorry|shouldn['’]?t have|i take that back)\b",
                answer,
                re.I,
            )
        )
        past = bool(
            re.search(
                r"\b(?:said|told|mentioned|earlier|before|was|were|had felt|meant|did say)\b",
                answer,
                re.I,
            )
        )
        if (
            answer
            and not denial
            and ((polarity_backed and past) or prior and owns_error)
        ):
            control["recall_rendering"] = "grounded spoken memory"
            if prior and owns_error and not polarity_backed:
                return answer.rstrip() + " “" + quote + "”"
            return answer
    # The auditable fallback is the speaker's actual utterance with quotation marks.
    control["recall_rendering"] = "quoted spoken memory"
    return "“" + quote + "”" + (" / “" + prior + "”" if prior else "")
