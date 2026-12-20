"""Test a generated assertion against measured game outcomes with a local NLI encoder."""

from functools import lru_cache
import json
import re

import numpy as np
import torch

from embodied_policy import DIRECTORY, language_cache


def measurement_summary(evidence, actor="The resident"):
    """Translate device statuses for a reader. These are observations, never proposed dialogue."""
    state = evidence.get("result")
    if evidence.get("action") == "sequence":
        steps = state["steps"]
        facts = [measurement_summary(step, actor) for step in steps]
        if len(steps) < state["requested"]:
            facts.append("The remaining steps have no confirmation.")
        return " ".join(facts)
    item = str(evidence.get("item") or "object").replace("_", " ")
    person = actor.casefold()
    possessive = {"i": "my", "you": "your"}.get(person, "their")
    descriptions = {
        "unseen": f"{actor} looked for the {item} and could not see it from this spot. It might still be there.",
        "seen": f"{actor} looked and can see the {item} from this spot.",
        "ate": f"{actor} took a bite of the {item}.",
        "full": f"{actor} felt too full to eat more.",
        "out_of_reach": f"{actor} tried but could not reach the {item}.",
        "gone": f"{actor} checked the last known spot and found the {item} missing.",
        "ambiguous": "The body could not distinguish a unique intended target.",
    }
    if isinstance(state, str) and state in descriptions:
        summary = descriptions[state]
        if "consumed" in evidence and state not in ("ate", "seen", "unseen"):
            summary += (
                f" {actor} took one bite during this action."
                if evidence["consumed"]
                else f" {actor} took no bite during this action."
            )
        return summary
    if evidence.get("operation") == "meal recall":
        earlier = (
            f"Earlier in this conversation {actor} personally ate some of the {item}."
            if evidence.get("witnessed")
            else f"There is no recorded earlier bite of the {item} by {actor}."
        )
        return earlier + " No additional bite was taken this turn."
    if evidence.get("status") == "cancel":
        return f"{actor} respected the request to stop. No further action was taken."
    if isinstance(state, dict) and evidence.get("action"):
        tool = evidence["action"]
        obj = str(state.get("detail") or "item").replace("_", " ")
        if evidence.get("confirmed") and state.get("state") == "done":
            if tool == "hold":
                return f"{actor} picked up the {obj} and kept it in {possessive} hand."
            if tool == "pickup":
                return f"{actor} collected the item labeled {json.dumps(obj, ensure_ascii=False)}. It entered {possessive} inventory."
            if tool == "sit" and state.get("seat"):
                return f"{actor} sat down on the stair serving as the chair."
            if tool == "read":
                item = state.get("item", {})
                if "text" in item:
                    return f"{actor} opened {json.dumps(obj, ensure_ascii=False)} to page {item['page']}. The following is a quotation printed on that page: {json.dumps(item['text'][:800], ensure_ascii=False)}."
                return f"{actor} looked at the label. Its exact wording is {json.dumps(obj, ensure_ascii=False)}. Additional writing: {json.dumps(item.get('lore', []), ensure_ascii=False)}."
            if tool == "eatheld" and evidence.get("consumed"):
                if state.get("use_animation") == "drink":
                    return f"{actor} finished drinking one {obj}."
                return f"{actor} finished eating one {obj} from {possessive} hand."
        details = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        return f"{actor} attempted {evidence['action']}. The device recorded {details}."
    if "navigation" in evidence:
        return (
            f"Movement status for {actor}: {evidence['navigation']}. "
            f"Measured progress was {evidence.get('measured_progress', 0)} blocks. Destination reference {evidence.get('destination') or 'unknown'}."
        )
    return json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))


def grounded_redraft(
    name,
    speaker,
    question,
    evidence,
    *,
    dialogue=False,
    record_only=False,
    rephrase=False,
    observed=True,
):
    if evidence.get("action") == "sequence":
        steps = evidence["result"]["steps"]
        fact = measurement_summary(steps[-1], "I") if observed and steps else ""
        earlier = (
            " ".join(measurement_summary(s, "I") for s in steps[:-1])
            if observed
            else ""
        )
        return [
            {
                "role": "system",
                "content": f"Tell {speaker} how the request ended in one sentence. Your final observation: {fact} Earlier: {earlier}".strip(),
            },
            {"role": "user", "content": question},
        ]
    fact = measurement_summary(evidence, "You") if observed else ""
    remembering = "witnessed" in evidence
    if remembering and observed:
        # A receipt distinguishes the earlier event from the absence of a new
        # action. The recollection concerns its first, dated observation.
        fact = fact.partition(". ")[0].rstrip(".") + "."
    if rephrase:
        if remembering:
            return [
                {
                    "role": "system",
                    "content": f"{speaker} is asking about your memory of the earlier event. {fact}".strip(),
                },
                {"role": "user", "content": "What do you remember about it?"},
            ]
        return [
            {
                "role": "system",
                "content": f"{speaker} wants to hear what happened. {fact}".strip(),
            },
            {"role": "user", "content": "How did that go? Tell me in your own words."},
        ]
    if record_only:
        if remembering:
            return [
                {
                    "role": "system",
                    "content": f"Recall the earlier event in a short sentence. {fact}".strip(),
                },
                {"role": "user", "content": "Did you do that earlier?"},
            ]
        return [
            {
                "role": "system",
                "content": f"Answer in one sentence about your most recent experience. {fact}".strip(),
            },
            {"role": "user", "content": "What just happened?"},
        ]
    if dialogue:
        return [
            {
                "role": "system",
                "content": f"{speaker} wants to know the outcome. {fact} Give a brief spoken reply.".strip(),
            },
            {"role": "user", "content": question},
        ]
    brief = (
        f"{fact} "
        f"{speaker} is talking to you. Answer in a short sentence using what you just experienced."
    )
    return [
        {"role": "system", "content": brief.strip()},
        {"role": "user", "content": question},
    ]


def has_measured_outcome(evidence):
    return bool(
        evidence
        and (
            "result" in evidence
            or "navigation" in evidence
            or "witnessed" in evidence
            or evidence.get("status") == "cancel"
        )
    )


@lru_cache(maxsize=1)
def verifier():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = DIRECTORY / "nli"
    if not (folder / "model_quint8_avx2.onnx").is_file():
        raise FileNotFoundError("Local entailment weights are missing")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(folder / "model_quint8_avx2.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    labels = json.loads((folder / "config.json").read_text())["id2label"]
    return tokenizer, session, {label: int(index) for index, label in labels.items()}


def stated_facts(evidence, ate):
    """Return opposing propositions for sensors with a definite observation."""
    if evidence.get("action") == "sequence":
        return [
            fact
            for step in evidence["result"]["steps"]
            for fact in stated_facts(step, step.get("consumed", False))
        ]
    item = str(evidence.get("item") or "food").replace("_", " ")
    status = evidence.get("result")
    facts = []
    if isinstance(status, str) and status in ("seen", "unseen"):
        facts.append(
            (status == "seen", f"I can see the {item}.", f"I cannot see the {item}.")
        )
        facts.append((status == "seen", "I can see it.", "I cannot see it."))
        facts.append(
            (status == "seen", "I have already found it.", "I have not found it yet.")
        )
        facts.append(
            (
                status == "seen",
                f"I see the {item} from here.",
                f"I cannot see the {item} from where I stand.",
            )
        )
    if status == "gone":
        facts.append(
            (
                True,
                f"The {item} was gone when I looked.",
                f"The {item} was still there.",
            )
        )
    if status == "out_of_reach":
        facts.extend(
            (
                (True, f"I couldn't reach the {item}.", f"I could reach the {item}."),
                (True, "It is beyond my reach.", "It is within my reach."),
                (True, "The item is too distant.", "The item is nearby."),
            )
        )
    if status == "full":
        facts.append(
            (
                True,
                "I was too full to eat any more.",
                "I was hungry enough to eat more.",
            )
        )
    if evidence.get("operation") == "meal recall" or status == "ate":
        facts.append(
            (
                ate,
                f"I took a bite of the {item}.",
                f"I have not had a bite of the {item}.",
            )
        )
        facts.append(
            (
                ate,
                f"I have already eaten some of the {item}.",
                f"I have yet to eat any of the {item}.",
            )
        )
    if (
        "consumed" in evidence
        or status == "ate"
        or evidence.get("operation") == "meal recall"
    ):
        if isinstance(status, dict) and status.get("use_animation") == "drink":
            facts.append(
                (ate, "I already had a drink of it.", "I haven't drunk any of it.")
            )
        else:
            facts.append(
                (ate, "I already ate some of it.", "I haven't eaten any of it.")
            )
    if (
        isinstance(status, dict)
        and evidence.get("confirmed")
        and status.get("state") == "done"
    ):
        obj = str(status.get("detail") or "item").replace("_", " ")
        if evidence.get("action") == "hold":
            facts.append(
                (
                    True,
                    f"I am holding the {obj} in my hand.",
                    f"I am not holding the {obj}.",
                )
            )
        elif evidence.get("action") == "pickup":
            facts.append(
                (True, f"I picked up the {obj}.", f"I couldn't pick up the {obj}.")
            )
        elif evidence.get("action") == "sit" and status.get("seat"):
            facts.append((True, "I sat down on the chair.", "I am still standing."))
        elif evidence.get("action") == "eatheld" and evidence.get("consumed"):
            if status.get("use_animation") == "drink":
                facts.append(
                    (
                        True,
                        f"I drank the {obj} I was holding.",
                        f"I have not drunk the {obj}.",
                    )
                )
            else:
                facts.append(
                    (
                        True,
                        f"I ate the {obj} I was holding.",
                        f"I have not eaten the {obj}.",
                    )
                )
    if evidence.get("status") == "cancel":
        facts.append(
            (True, "I will leave it alone.", "I am going ahead with the action.")
        )
        facts.append(
            (
                True,
                "I have stopped as requested.",
                "I ignored the request and continued.",
            )
        )
        facts.append((True, "I did not do it.", "I did it."))
        facts.append((True, "I did not act on it.", "I acted on it."))
    if evidence.get("operation") == "meal recall":
        facts.append((ate, "I ate some of it earlier.", "I did not eat any earlier."))
        facts.append(
            (ate, "My turn already happened.", "I am still waiting for my turn.")
        )
        facts.append(
            (
                False,
                "I am taking another bite right now.",
                "I am recalling an earlier event.",
            )
        )
        facts.append(
            (
                False,
                "I will eat some food now.",
                "I just remember taking a bite in the past.",
            )
        )
    return facts


@language_cache(maxsize=8192)
def entailment_pair(premise, hypothesis):
    # The dynamically quantized CPU model shares activation ranges within a
    # batch. Running each pair independently keeps its verdict invariant to
    # unrelated longer propositions, other players and the order of checks.
    tokenizer, session, labels = verifier()
    t = tokenizer.encode(premise, hypothesis)
    arrays = {
        "input_ids": [t.ids],
        "attention_mask": [t.attention_mask],
        "token_type_ids": [t.type_ids],
    }
    inputs = {
        node.name: np.asarray(arrays[node.name], dtype=np.int64)
        for node in session.get_inputs()
    }
    logits = torch.from_numpy(session.run(None, inputs)[0])
    return float(logits.softmax(-1)[0, labels["entailment"]])


def entailment(examples):
    return [entailment_pair(p, h) for p, h in examples]


def hypothetical_only(words):
    """Recognize hypothetical speech without giving an imagined act a receipt."""
    sentences = tuple(s for s in re.split(r"(?<=[.!?])\s+", words.strip()) if s)
    if not sentences:
        return False
    possibilities = (
        "I am imagining something.",
        "I am picturing a hypothetical experience.",
    )
    real = ("I actually experienced this.", "I personally did this in the real world.")
    try:
        scores = np.asarray(
            entailment(
                tuple((s, h) for s in sentences for h in (*possibilities, *real))
            )
        ).reshape(-1, 4)
    except (ImportError, FileNotFoundError):
        return False
    imagined = scores[:, :2].max(axis=1)
    return bool(
        np.all((imagined > 0.78) & (imagined - scores[:, 2:].max(axis=1) > 0.45))
    )


def claims_unobserved_action(words):
    """Distinguish a claimed completed interaction from conversation beside an interactable object."""
    clauses = tuple(
        s.strip(' "“”') for s in re.split(r"(?<=[.!?])\s+", words) if s.strip(' "“”')
    )
    completed = (
        "I personally ate something.",
        "I tasted the food I ate.",
        "I have just changed or used something in my surroundings.",
        "I have just physically moved an object.",
        "I just completed a physical action.",
    )
    flavor = ("I think this food tastes good.", "I think this food tastes bad.")
    unrealized = (
        "I am asking a question.",
        "I intend to do something in the future.",
        "I am imagining an action.",
    )
    try:
        for clause in clauses:
            # A single broad interaction hypothesis spuriously matched neutral
            # arithmetic with high confidence. Require corroborating physical
            # entailments, or a specific sensory judgment about food.
            physical = sorted(
                entailment([(clause, h) for h in completed]), reverse=True
            )[1]
            taste = max(entailment([(clause, h) for h in flavor]))
            probability = max(physical, taste if taste >= 0.92 else 0.0)
            if (
                probability >= 0.88
                and probability - max(entailment([(clause, h) for h in unrealized]))
                >= 0.40
            ):
                return True
    except (ImportError, FileNotFoundError):
        return None
    return False


def assess(draft, evidence, consumed):
    if evidence.get("action") == "sequence" and re.search(
        r"(?:^|[.!?,]\s*)\s*you(?:\s+(?:also|just|then|already|successfully|have|had))*\s+"
        r"(?:drank|drunk|ate|eaten|sat|picked up|collected|held|finished (?:eating|drinking))\b",
        draft,
        re.I,
    ):
        return False
    facts = stated_facts(evidence, consumed)
    if not facts:
        return None
    pairs = tuple((yes, no) if observed else (no, yes) for observed, yes, no in facts)
    clauses = (
        s.strip(' "“”')
        for s in re.split(
            r"(?<=[.!?])\s+|,\s*(?:(?:but|though|although|and)\s+)?(?=I\b|you\b)",
            draft.strip(),
            flags=re.I,
        )
    )
    sentences = tuple(
        s if s.endswith((".", "!", "?")) else s + "." for s in clauses if s
    )
    # The instrument also establishes actor, time and location qualifiers. A
    # shorter generic fact alone cannot entail a more precise truthful paraphrase.
    steps = (
        evidence.get("result", {}).get("steps", [])
        if evidence.get("action") == "sequence"
        else []
    )
    observation = (
        measurement_summary(steps[-1] if steps else evidence, "I")
        .split(". ", 1)[0]
        .rstrip(".")
        + "."
    )
    actual = observation + " " + " ".join(correct for correct, _ in pairs)
    if not sentences:
        return False
    questions = [(s, claim) for s in sentences for pair in pairs for claim in pair]
    forward_count = len(questions)
    questions.extend((actual, s) for s in sentences)
    questions.extend((claim, s) for s in sentences for pair in pairs for claim in pair)
    questions.extend(
        pair for s in sentences for pair in ((observation, s), (s, observation))
    )
    try:
        predictions = entailment(tuple(questions))
    except (ImportError, FileNotFoundError):
        return None
    # The same margin applies across facts. Neutral conversation can coexist with either outcome.
    scores = np.asarray(predictions[:forward_count]).reshape(
        len(sentences), len(pairs), 2
    )
    correct = scores[:, :, 0]
    counter = scores[:, :, 1]
    status = evidence.get("result")
    # A current refusal of another helping is compatible with a witnessed prior
    # bite. Resolve its temporal scope before testing a denial of the earlier act.
    no_new = np.zeros(len(sentences), dtype=bool)
    looked = np.zeros(len(sentences), dtype=bool)
    grounded_sight = np.zeros(len(sentences), dtype=bool)
    recalled = np.zeros(len(sentences), dtype=bool)
    recall = evidence.get("operation") == "meal recall"
    if recall:
        # A receipt can entail an unrelated vague utterance in one direction.
        # Require a clause that also entails the speaker's recollection.
        item = str(evidence.get("item") or "food").replace("_", " ")
        descriptions = (
            (
                f"I ate some of the {item} earlier.",
                "I already had some of it.",
                "I ate something before now.",
                "I tried it earlier.",
                "Yes, I did.",
            )
            if consumed
            else (
                f"I haven't eaten any of the {item}.",
                "I have not had any of it yet.",
                "No, I didn't.",
            )
        )
        descriptions = (*descriptions, observation)
        align = np.asarray(
            entailment(
                [p for s in sentences for h in descriptions for p in ((s, h), (h, s))]
            )
        )
        recalled = (
            align.reshape(len(sentences), len(descriptions), 2).min(axis=2).max(axis=1)
            >= 0.84
        )
    if isinstance(status, str) and status in ("seen", "unseen"):
        # Attempting to look is compatible with either visibility outcome.
        # A longer first-person description may entail a short observation
        # strongly even when the short observation cannot predict its modifiers.
        attempt = "I tried to see it."
        scores_attempt = np.asarray(
            entailment([p for s in sentences for p in ((s, attempt), (attempt, s))])
        ).reshape(-1, 2)
        looked = scores_attempt.min(axis=1) >= 0.90
        from embodied_policy import material_in

        item = evidence.get("item") or ""
        for j, s in enumerate(sentences):
            named = material_in(s)
            referred = bool(
                re.search(r"\b(it|this|that|thing|object)\b", s, re.I)
            ) or bool(item and item in s.casefold())
            if (
                referred
                and re.search(r"\bI\b", s, re.I)
                and (not named or named == item)
            ):
                grounded_sight[j] = (
                    correct[j, :4].max() >= 0.96 and counter[j, :4].max() <= 0.14
                )
    if evidence.get("operation") == "meal recall" and evidence.get("witnessed"):
        pair = (
            "I have not taken an additional bite.",
            "I have just taken an additional bite.",
        )
        scoped = np.asarray(
            entailment([(s, h) for s in sentences for h in pair])
        ).reshape(-1, 2)
        no_new = (scoped[:, 0] >= 0.96) & (scoped[:, 1] <= 0.12)
    if np.any(
        ((counter >= 0.78) & (counter - correct >= 0.40))
        & ~(no_new | looked | recalled)[:, None]
    ):
        return False
    boundary = forward_count + len(sentences)
    whole = np.asarray(predictions[forward_count:boundary])
    observation_start = boundary + 2 * len(sentences) * len(pairs)
    backward = np.asarray(predictions[boundary:observation_start]).reshape(
        len(sentences), len(pairs), 2
    )
    restatement = np.asarray(predictions[observation_start:]).reshape(len(sentences), 2)
    instrument_match = (restatement[:, 0] >= 0.78) & (restatement[:, 1] >= 0.78)
    reverse = backward[:, :, 0]
    if recall:
        specific = (
            (correct[:, :4] >= 0.85)
            & (reverse[:, :4] >= 0.50)
            & (counter[:, :4] <= 0.18)
        ).any(axis=1)
        recalled |= specific & ~no_new
        if not recalled.any():
            return False
    # A measured action needs at least one clause about its primary outcome.
    # Two directions and a counterfactual help distinguish the speaker's own
    # observation from a comment about the other person or an unrelated apology.
    if isinstance(status, str) and status in ("seen", "unseen"):
        primary = slice(0, 4)
    elif status == "out_of_reach":
        primary = slice(0, 3)
    elif isinstance(status, str) and status in ("gone", "full"):
        primary = slice(0, 1)
    elif evidence.get("operation") == "meal recall":
        primary = slice(0, 4)
    elif steps and (
        terminal := stated_facts(steps[-1], steps[-1].get("consumed", False))
    ):
        primary = slice(-len(terminal), None)
        if not (correct[:, primary] > 0.5).any() and not instrument_match.any():
            return False
    else:
        primary = slice(None)
    addressed = (reverse[:, primary] >= 0.55) & (
        (correct[:, primary] >= 0.32)
        | ((reverse - backward[:, :, 1])[:, primary] >= 0.40)
    )
    if steps and steps[-1].get("consumed"):
        # A drink can be a noun in a pickup report. Verify that the speaker
        # actually reported consumption or entailed the final item-specific fact.
        action = (
            r"drank|drunk|sipped|swallowed|quenched|had (?:a |my |some )?(?:sip|drink)"
            if steps[-1]["result"].get("use_animation") == "drink"
            else r"ate|eaten|chewed|swallowed|had (?:a |my |some )?(?:bite|meal)"
        )
        finished = [
            bool(re.search(r"\b(?:" + action + r"|finished|consumed)\b", s, re.I))
            for s in sentences
        ]
        final_claim = (
            (np.asarray(finished) | (restatement[:, 1] >= 0.85))
            & (correct[:, primary].max(axis=1) >= 0.65)
            & (whole >= 0.78)
        )
        if not final_claim.any():
            return False
        addressed = addressed | final_claim[:, None]
    # Experiencing an item's taste supports a personal opinion about its flavor.
    # The server supplies the contact. The speaker supplies their own opinion.
    flavor = np.zeros(len(sentences), dtype=bool)
    if consumed and (status == "ate" or evidence.get("action") == "eatheld"):
        item = (
            evidence.get("item")
            or (status.get("detail") if isinstance(status, dict) else None)
            or "food"
        )
        # Resolve a standalone demonstrative against the current measured item.
        # "That apple" retains its explicit noun even when the receipt names a pear.
        anchored = [
            re.sub(
                r"\b(?:it|this|that)(?=\s+(?:is|was|tastes?|tasted)\b)",
                f"the {item}",
                s,
                flags=re.I,
            )
            for s in sentences
        ]
        generic = ("I think it tastes good.", "I think it tastes bad.")
        specific = (
            f"I enjoyed the taste of this {item}.",
            f"I disliked the taste of this {item}.",
        )
        tastes = np.asarray(
            entailment([(s, h) for s in sentences for h in generic])
        ).reshape(-1, 2)
        items = np.asarray(
            entailment([(s, h) for s in anchored for h in specific])
        ).reshape(-1, 2)
        opinion = tastes.max(axis=1) >= 0.90
        flavor = opinion & (items.max(axis=1) >= 0.88)
        # A visitor may offer one item and receive a short appraisal of "that".
        # Check the resolved subject and tense in both directions. A future
        # possibility, a compliment to the visitor or a different food does not qualify.
        appraisals = (f"The {item} was good.", f"The {item} was bad.")
        ratings = np.asarray(
            entailment(
                [
                    pair
                    for s in anchored
                    for h in appraisals
                    for pair in ((s, h), (h, s))
                ]
            )
        ).reshape(len(anchored), 2, 2)
        flavor |= ratings.min(axis=2).max(axis=1) >= 0.90
        if (opinion & ~flavor).any():
            return False
    if not (
        (addressed & ~(no_new | looked)[:, None]).any()
        or (instrument_match & ~(no_new | looked)).any()
        or flavor.any()
        or grounded_sight.any()
        or recalled.any()
    ):
        if status == "unseen" and any(s.endswith("?") for s in sentences):
            request = "I am asking where the object is."
            if max(entailment(tuple((s, request) for s in sentences))) >= 0.78:
                return None
        return False
    # A sentence may state a single sensor fact even when the device reported several independent facts.
    equivalent = ((correct >= 0.88) & (reverse >= 0.60) & (counter <= 0.20)).any(axis=1)
    supported = (
        (whole >= 0.78)
        | equivalent
        | instrument_match
        | no_new
        | flavor
        | looked
        | grounded_sight
        | recalled
    )
    if supported.all():
        return True
    if supported.any():
        # An apology or thanks can accompany a verified outcome. Require mutual entailment of the entire extra clause.
        social = (
            "I apologize.",
            "I am expressing gratitude.",
            "No, thank you.",
            "No thanks.",
        )
        missing = [s for s, ok in zip(sentences, supported) if not ok]
        comparisons = tuple(
            pair for s in missing for act in social for pair in ((s, act), (act, s))
        )
        manners = np.asarray(entailment(comparisons)).reshape(
            len(missing), len(social), 2
        )
        if (manners.min(axis=2) >= 0.90).any(axis=1).all():
            return True
    return None
