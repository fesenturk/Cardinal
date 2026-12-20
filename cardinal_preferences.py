"""Ground a resident's answer to an offered choice in the current conversation."""

import re
from dataclasses import dataclass
from functools import lru_cache


PREFIX = re.compile(
    r"^(?:(?:which|what) (?:one |option )?(?:would you (?:rather|choose|prefer|take|pick)|do you (?:want|prefer|like)(?: better)?)|"
    r"(?:would|do) you (?:rather|prefer|choose|want|like)(?: to)?|are you(?: (?:more of )?an?)?|"
    r"(?:will|would) you(?: like to)?|should (?:we|i)|would you say)\b[ ,:–-]*",
    re.I,
)
FOLLOW = re.compile(
    r"^(?:(?:so|but|well|okay|and)[ ,]+)*(?:(?:which|what) (?:one|option|role)(?:$|(?: (?:do|would) you (?:prefer|choose|want|like)| for you| is your (?:pick|preference))\b)|which (?:do|would) you (?:prefer|choose)\b|(?:do )?you (?:have a preference|prefer which)\b)",
    re.I,
)
WHY = re.compile(
    r"^(?:(?:and|but|so)[ ,]+)?(?:why(?: (?:that(?: one| choice)?|this(?: one)?|so|is that|do you (?:prefer|like|want|choose) (?:that|it|that one)))?|what makes you (?:prefer|like|choose) (?:that|it|that one))[ ?!.,]*$",
    re.I,
)
NAMED_REASON = re.compile(
    r"^(?:what makes (.+?) (?:feel|sound|seem) .+? to you|why (?:do|did|would) you (?:like|choose|prefer|pick) (.+?))[?!.]*$",
    re.I,
)
INVITATION = re.compile(
    r"^(?:(?:so|hey|well)[ ,]+)*(?:(?:(?:can|could|shall|should|may) we|(?:do|would) you (?:want|like) (?:us|me) to)\s+\S|(?:do|would) you (?:want|like) to\b.*\b(?:together|with me)\b)",
    re.I,
)
FACTUAL = re.compile(
    r"^(?:are you (?:wearing|holding|carrying|looking at|seeing|hearing|standing|sitting|feeling|currently|in|at|on)\b|(?:can|do|did) you (?:see|hear|remember|know)\b|(?:can|could) we (?:see|hear|tell|use|find|reach|fit|store|afford)\b)",
    re.I,
)
STANCE = re.compile(
    r"\b(?:both|either|neither|no (?:strong |real |particular )?preference|don['’]t (?:have (?:a|any) preference|mind (?:which|either)|have a favou?rite)|(?:haven['’]t|have not) (?:chosen|decided)|(?:undecided|indifferent)|rather not (?:choose|say)|(?:keep|keeping) (?:that|my preference) (?:to myself|private))\b",
    re.I,
)
ORDINAL = re.compile(
    r"\b(?:the |my pick is (?:the )?)(first|second|third|fourth|former|latter)(?: (?:one|option|choice))?\b",
    re.I,
)
POLAR = re.compile(
    r"^(?:(?:well|honestly|right now)[, ]+)?(?:yes|yeah|yep|sure|absolutely|no|nope|not now|not yet|maybe|undecided|i(?:['’]d| would) (?:love|like|rather not) to|i(?:['’]m| am) (?:up for|not (?:up for|interested in|ready for))|i (?:do|don['’]t|would|wouldn['’]t)(?=[.,!]|$))\b",
    re.I,
)
STOP = set(
    "a an the to do you me my your i we us our would will could can should rather want like prefer please for of it or and be are am that one more with then at in is better than".split()
)
ORDINALS = ("first", "second", "third", "fourth")
ASKS_WHY = re.compile(
    r"\b(?:and (?:tell me |explain )?why|and (?:give|explain) (?:your|the) reason)\b",
    re.I,
)


@dataclass(frozen=True)
class Choice:
    kind: str
    question: str
    options: tuple = ()
    previous: tuple = ()
    prior_selection: str = ""
    reason_subject: str = ""


DELIMITED_CHOICE = re.compile(
    r"^(?:which|what)(?: one| option)? would you\b[^,:!?]{1,150}[:,]\s*(?=.+\sor\s)",
    re.I,
)


def direct_choice(line):
    text = line.strip(" \t\n?.!,").replace("’", "'")
    if (
        not text
        or FACTUAL.match(text)
        or re.search(r"\b(?:say|repeat|quote|translate)\b.*[:\"“]", text, re.I)
    ):
        return None
    final = re.split(r"(?<=[.!])\s+", text)[-1]
    if final != text and (
        DELIMITED_CHOICE.match(final)
        or PREFIX.match(final)
        or FOLLOW.match(final)
        or INVITATION.match(final)
    ):
        if FACTUAL.match(final) or re.search(r'["“”]', text):
            return None
        text = final
    text = ASKS_WHY.split(text, maxsplit=1)[0].rstrip(" ,?")
    if re.search(r"\s+or\s+", text, re.I):
        head = DELIMITED_CHOICE.match(text) or PREFIX.match(text)
        # A bare pair of short alternatives is a common spoken question. A
        # command, a third-person fact or a negative statement isn't a preference.
        bare = bool(
            line.rstrip().endswith("?")
            and not re.search(
                r"^(?:who|what|where|when|why|how|which|is|was|does|did|are|do|can|could|will|should|please|pick|take|bring|put|use|give|tell|look|go|sit|i|you|we|he|she|it|they)\b",
                text,
                re.I,
            )
        )
        if head or bare:
            body = text[head.end() :] if head else text
            # In a wh-question an undelimited "would you rather" can be followed
            # by the task verb. The comma then introduces the list of choices.
            if head and re.fullmatch(
                r"(?:which|what)(?: one| option)? would you rather",
                head[0].strip(),
                re.I,
            ):
                split = re.split(r"[:,]", body, maxsplit=1)
                if len(split) == 2 and re.search(r"\sor\s", split[1], re.I):
                    body = split[1].lstrip()
            # Optional delimiters belong to neither alternative.
            parts = re.split(r",?\s+or\s+", body, flags=re.I)
            if len(parts) == 2 and "," in parts[0]:
                parts = [*parts[0].split(","), parts[1]]
            options = tuple(p.strip(" ,:?!") for p in parts)
            if head and options:
                naming = re.fullmatch(
                    r"(?:call|name|nickname) (?:it|him|her|them) (.+)", options[0], re.I
                )
                if naming:
                    options = (naming[1], *options[1:])
            # A single verb before a list of noun phrases governs the entire
            # list ("carry a torch or a lamp"). Keep verbs unique to alternatives.
            article = r"(?:an?|the|some|my|your|our|this|that)\s+"
            if (
                head
                and len(options) > 1
                and all(re.match(article, option, re.I) for option in options[1:])
            ):
                first = re.fullmatch(r"[a-z]+\s+(" + article + r".+)", options[0], re.I)
                if first:
                    options = (first[1], *options[1:])
            if (
                2 <= len(options) <= len(ORDINALS)
                and all(0 < len(x) <= 150 for x in options)
                and (head or max(len(x.split()) for x in options) <= 3)
            ):
                if {x.casefold() for x in options} != {"yes", "no"} and all(
                    content(x) for x in options
                ):
                    return Choice("alternatives", line, options)
    if FOLLOW.match(text):
        return Choice("reference", line)
    if INVITATION.match(text):
        return Choice("invitation", line)
    if WHY.match(text):
        return Choice("reason", line)
    if NAMED_REASON.fullmatch(text):
        return Choice("reason", line)
    return None


def content(words):
    return set(re.findall(r"[\w]+", words.casefold())) - STOP


def prior_choice(current, history):
    """Resolve only an unbroken chain of this speaker's verified exchanges."""
    if not current:
        return None
    if current.kind == "invitation":
        return current
    last_restated = None
    for index in range(len(history) - 1, -1, -1):
        question, answer = history[index]
        previous = direct_choice(question)
        if not previous:
            break
        if previous.kind in {"reference", "reason"}:
            if previous.kind == "reference" and last_restated is None:
                last_restated = answer
            continue
        mapping = (
            option_mapping(previous.options, current.options)
            if current.options
            else list(range(len(previous.options)))
        )
        if previous.kind == "alternatives" and (
            current.kind in {"reference", "reason"} or mapping is not None
        ):
            selection = answer_selection(last_restated or answer, previous)
            reason_subject = ""
            if current.kind == "reason" and (
                named := NAMED_REASON.fullmatch(current.question.strip())
            ):
                subject = next(part for part in named.groups() if part)
                mentioned = option_mentions(subject, previous.options)
                if len(mentioned) != 1 or mentioned[0] not in option_mentions(
                    last_restated or answer, previous.options
                ):
                    return None
                reason_subject = previous.options[mentioned[0]]
            if (
                selection in ballot(previous)[: len(previous.options)]
                and current.options
            ):
                selection = ballot(current)[mapping[ballot(previous).index(selection)]]
            context = (
                (history[index],)
                if index == len(history) - 1
                else (history[index], history[-1])
            )
            return Choice(
                "reason" if current.kind == "reason" else "alternatives",
                current.question,
                current.options or previous.options,
                context,
                selection or "",
                reason_subject,
            )
        if previous.kind == "invitation" and current.kind == "reason":
            return Choice("reason", current.question, (), tuple(history[-2:]))
        break
    if current.kind == "reason":
        return None
    return current


def option_mentions(answer, options):
    groups = [content(o) for o in options]
    words = content(answer)
    return [
        i
        for i, group in enumerate(groups)
        if words & (group - set().union(*(g for j, g in enumerate(groups) if j != i)))
    ]


def option_mapping(previous, current):
    """Match each alternative across a paraphrase/reordering only if the mapping is unique."""
    if len(previous) != len(current) or not previous:
        return None
    if previous == current:
        return list(range(len(current)))
    matches = [option_mentions(option, current) for option in previous]
    if not all(len(row) == 1 for row in matches):
        return None
    order = [row[0] for row in matches]
    return order if len(set(order)) == len(order) else None


def assigned_actor(words, speaker):
    """For mirrored roles, identify who performs the shared verb from each viewpoint."""
    roles = {
        "i": speaker,
        "me": speaker,
        "you": ("visitor" if speaker == "resident" else "resident"),
    }
    match = re.search(
        r"\b(?:want|prefer|like|rather have) (me|you) to\b|\b(i|you)(?:['’](?:ll|d)|\s+(?:will|would|can|could|take|go))?\b",
        words,
        re.I,
    )
    if not match:
        return None
    # In 'do you want me to lead' the object of 'want' is the actor of 'lead'.
    inner = re.search(r"\b(?:want|prefer|like|have) (me|you) (?:to )?\w+", words, re.I)
    return roles[
        (inner.group(1) if inner else (match.group(1) or match.group(2))).casefold()
    ]


def option_actors(choice):
    implicit = (
        "visitor" if re.match(r"\s*should i\b", choice.question, re.I) else "resident"
    )
    return [assigned_actor(o, "visitor") or implicit for o in choice.options]


@lru_cache(maxsize=256)
def endorses_option(sentence, option):
    """Mentioning a visitor's preference or seeing an object does not express one's own choice."""
    from embodied_evidence import entailment_pair

    if re.findall(r"\w+", sentence.casefold()) == re.findall(r"\w+", option.casefold()):
        return True
    return entailment_pair(sentence, f"I prefer {option}.") >= 0.72


def answer_selection(answer, choice):
    plain = answer.strip()
    if (
        not plain
        or plain.endswith("?")
        or plain.casefold().strip(".!?") == choice.question.casefold().strip(".!?")
    ):
        return None
    if choice.kind == "invitation":
        if not POLAR.search(plain):
            return None
        if re.search(
            r"\b(?:maybe|undecided|unsure|no preference|don['’]t know)\b", plain, re.I
        ):
            return "undecided"
        if re.search(r"\b(?:not (?:now|yet|ready)|later|another time)\b", plain, re.I):
            return "not now"
        if re.match(r"^(?:yes|yeah|yep|sure|absolutely)\b", plain, re.I):
            return (
                None
                if re.search(
                    r"\bbut i (?:won['’]t|don['’]t want to|wouldn['’]t)\b", plain, re.I
                )
                else "yes"
            )
        if re.search(r"\b(?:no|nope|not|don['’]t|wouldn['’]t)\b", plain, re.I):
            return "no"
        if indirect := re.match(
            r"^i(?:['’]d| would) (?:love|like) to\b(.*)", plain, re.I
        ):
            continuation = content(indirect.group(1)) - {"sure", "absolutely"}
            topic = content(choice.question) - {"have", "together", "shall", "may"}
            if continuation and not continuation & topic:
                return None
        return "yes"
    if match := ORDINAL.search(plain):
        index = {
            "former": 0,
            "latter": len(choice.options) - 1,
            **{o: i for i, o in enumerate(ORDINALS)},
        }[match.group(1).casefold()]
        if index < len(choice.options):
            return ballot(choice)[index]
    if match := STANCE.search(plain):
        term = match.group().casefold()
        if term == "neither" or (
            term == "either"
            and re.search(
                r"\b(?:not|don't|don't like|wouldn't choose)\s+(?:want\s+)?either\b",
                plain,
                re.I,
            )
        ):
            return "neither one"
        if term in {"both", "either"}:
            return "either one"
        if term.startswith(("rather not", "keep")):
            return "rather not say"
        return "no preference"
    # A comparison can mention both alternatives while clearly preferring the first.
    positive = re.split(
        r"\s+(?:over|rather than|instead of)|,\s*not\s+", plain, maxsplit=1, flags=re.I
    )[0]
    mentioned = option_mentions(positive, choice.options)
    actors = option_actors(choice)
    actor = assigned_actor(positive, "resident")
    if re.search(r"\b(?:not|never|don['’]t|wouldn['’]t)\b", positive, re.I):
        return None
    if len(mentioned) == 1:
        index = mentioned[0]
        if actor and len(set(actors)) > 1 and actor != actors[index]:
            return None
        # An offered noun phrase is a complete spoken preference on its own.
        # English often omits a shared verb and article in such an answer.
        opening = re.split(r"[,;.!?]", positive, maxsplit=1)[0].strip()
        words = re.findall(r"[^\W_]+", opening.casefold())
        offered = re.findall(r"[^\W_]+", choice.options[index].casefold())
        if (
            words
            and len(words) <= len(offered)
            and words == offered[-len(words) :]
            and content(opening)
        ):
            return ballot(choice)[index]
        if endorses_option(positive, choice.options[index]):
            return ballot(choice)[index]
    if choice.options and all(content(positive) & content(o) for o in choice.options):
        if actor and actors.count(actor) == 1:
            return ballot(choice)[actors.index(actor)]
    return None


def ballot(choice):
    if choice.kind == "invitation":
        return ["yes", "no", "not now", "undecided"]
    # Actor-dependent clauses live in the original question. An ordinal keeps
    # the speaker and listener from being reversed when the vote is verbalized.
    roles_differ = len(set(option_actors(choice))) > 1
    options = [
        o
        if not roles_differ
        and len(o.split()) <= 4
        and option_mentions(o, choice.options) == [i]
        and not re.search(r"\b(?:i|we|me|my|you|your|us)\b", o, re.I)
        else f"the {ORDINALS[i]} option"
        for i, o in enumerate(choice.options)
    ]
    return [*options, "either one", "neither one", "no preference", "rather not say"]


def select_reply(choose, prompt, options):
    """Check a fallback vote with different label positions and retain its provenance."""
    canonical = sorted(dict.fromkeys(options), key=str.casefold)
    votes = []

    def vote(order):
        result = choose(prompt, order)
        if result not in order:
            raise ValueError("The checkpoint returned an invalid preference selection")
        votes.append(result)
        return result

    first = vote(canonical)
    second = vote(canonical[::-1])
    if first == second:
        return first, votes, "agreement"
    half = len(canonical) // 2
    third = vote(canonical[half:] + canonical[:half])
    if third in (first, second):
        return third, votes, "majority"
    # All three were the checkpoint's own nominees. Make a final, traceable
    # decision among those candidates instead of settling a tie by list order.
    final = vote(sorted(votes, key=str.casefold))
    return final, votes, "runoff"


def reason_target(choice):
    if choice.reason_subject:
        return choice.reason_subject
    for q, _ in choice.previous:
        offer = direct_choice(q)
        if offer and offer.kind == "alternatives":
            for i, label in enumerate(ballot(offer)[: len(offer.options)]):
                if label == choice.prior_selection:
                    return offer.options[i]
    return ""


def uncertain_reason(words):
    return bool(
        re.search(
            r"\b(?:don['’]t know (?:exactly )?why|(?:can't|can’t|cannot) (?:say why|explain (?:exactly )?why|put (?:it|my finger on it)|identify (?:a |the )?(?:specific )?reason)|"
            r"(?:no|not (?:a|one)|don['’]t have (?:a|any)|can['’]t (?:give|name|think of) (?:a|one)) (?:specific |particular |clear |single )?reason|"
            r"hard to (?:explain|say why))\b",
            words,
            re.I,
        )
    )


def gives_reason(words, choice):
    if not words or words.endswith("?"):
        return False
    if uncertain_reason(words):
        return False
    # 'I chose X because X is my preference' adds no cause. Judge the causal
    # clause itself so repeating the option in the introduction cannot pass.
    reason = re.split(r"\b(?:because|the reason is(?: that)?)\b", words, flags=re.I)[
        -1
    ].strip(" ,.!")
    previous = set().union(*(content(s) for pair in choice.previous for s in pair))
    filler = set(
        "because why something anything choice choose chosen chose choosing either both neither prefer preferred preference decided decision feel feeling really just option options answer pick picked say reason think not don t m d better honestly want settle on favor favourite favorite certain difference between matters hard tell personal personally simply own know myself what makes mine was".split()
    )
    if not content(reason) - previous - filler:
        return False
    if (
        choice.reason_subject
        and len(content(reason) - previous - filler) >= 2
        and re.search(
            r"\b(?:reminds me of|makes me (?:picture|think of)|brings .+ to mind|i (?:picture|imagine|remember))\b",
            reason,
            re.I,
        )
    ):
        mentioned = option_mentions(words, choice.options)
        if not mentioned or choice.options.index(choice.reason_subject) in mentioned:
            return True
    from embodied_policy import vector
    from torch.nn.functional import cosine_similarity

    topics = [*choice.options]
    if not topics and choice.previous:
        topics.append(choice.previous[0][0])
    if choice.prior_selection == "rather not say":
        topics.append("I keep this personal. I prefer some privacy with this person.")
    if not topics:
        return False
    scores = [
        float(cosine_similarity(vector(reason), vector(topic), dim=0))
        for topic in topics
    ]
    target = reason_target(choice)
    if target and not content(target) & content(words):
        return max(scores) >= 0.35
    return max(scores) >= 0.17


def choice_speech(stream, choose, budget, controls, generate, preview=None):
    choice = controls["choice"]
    query = choice.question
    system = f"You live here and are talking with {controls['choice_listener']}. "
    if controls.get("choice_setting"):
        system += controls["choice_setting"] + " "
    if choice.kind == "reason":
        instruction = "Explain in your own words why you gave your last answer. Give a concrete reason that fits what you said."
    elif choice.kind == "reference":
        instruction = "You have no earlier pair of alternatives from this speaker. Ask them which alternatives they mean."
    elif choice.kind == "invitation":
        instruction = "Say whether you want to accept this invitation, decline, wait, or are unsure. Give your own answer first."
    else:
        instruction = "Start with your preferred option in your own words."
        if len(set(option_actors(choice))) > 1:
            instruction += " Keep the two people's roles straight."
    system += instruction + " Speak naturally and briefly."
    explain = bool(ASKS_WHY.search(query))
    if explain:
        system += " Give one reason for your choice too."
    if choice.options and choice.previous:
        system += (
            " Alternatives in the visitor's order: " + " | ".join(choice.options) + "."
        )
    if choice.prior_selection:
        system += (
            " In the preceding exchange your answer was: "
            + choice.prior_selection
            + "."
        )
    history = [
        dict(role=role, content=value)
        for q, a in choice.previous
        for role, value in (("user", q), ("assistant", a))
    ]
    request = dict(role="user", content=query)
    context = controls["choice_measure"]
    limit = controls["choice_limit"]

    def prompt(instruction):
        turns = [dict(role="system", content=instruction), *history, request]
        if choice.kind != "reason" and (
            background := controls.get("choice_background")
        ):
            enriched = {
                "role": "system",
                "content": instruction + " Background for your decision: " + background,
            }
            if context([enriched, *turns[1:]]) <= limit - 68:
                turns[0] = enriched
        while len(turns) > 2 and context(turns) > limit - 68:
            del turns[1:3]
        return turns

    settings = {
        **controls,
        "compact_native": False,
        "recent": [],
        "allow_repeat": True,
        "temperature": 0.36,
        "waiting_speakers": False,
        "stream_short_sentences": True,
    }
    if choice.kind in {"alternatives", "invitation"}:
        # The current brain vector, listener and delivered exchanges already identify
        # this decision. Unrelated checkpoint episodes can displace the offered terms.
        settings["use_checkpoint_memory"] = False
        if choice.kind == "alternatives":
            settings["offered_openings"] = ballot(choice)
    # Do not serialize routing objects into resident_speech on the model API.
    for key in tuple(settings):
        if key.startswith(("choice", "observation_")):
            settings.pop(key)

    def draft(turns):
        def first_choice(words):
            if not preview or choice.kind != "alternatives" or not choice.options:
                return
            # An intact offered label can be previewed as soon as it has been
            # spoken. Keep unbound fragments and statements about the visitor private.
            lead = words.strip().casefold().strip(".,!?")
            for label in choice.options:
                own = bool(
                    re.match(r"^i\b|^i['’](?:m|d|ll)\b", lead)
                    and re.search(
                        r"\b(?:choose|choosing|prefer|pick|picking|take|taking|leaning toward)\b",
                        lead,
                    )
                    and len(set(option_actors(choice))) == 1
                    and not re.search(
                        r"\b(?:not|never|n't|your|you|both|either)\b", lead
                    )
                )
                noun = re.sub(r"^(?:the|an?)\s+", "", label.casefold())
                complete = lead == label.casefold() or (
                    own
                    and lead.endswith(" " + noun)
                    and option_mentions(noun, choice.options)
                    == [choice.options.index(label)]
                )
                if complete and (
                    not choice.prior_selection
                    or answer_selection(words, choice) == choice.prior_selection
                ):
                    preview(words.strip())
                    return

        stream_words = generate(
            stream,
            turns,
            min(budget, 42 if explain else 32),
            settings,
            on_preview=first_choice,
        )
        words = ""
        try:
            for piece in stream_words:
                words += piece
                if (
                    not explain
                    and choice.kind in {"alternatives", "invitation"}
                    and answer_selection(piece.strip(), choice)
                ):
                    return piece.strip()
                if (
                    not explain
                    and choice.kind == "reason"
                    and gives_reason(words.strip(), choice)
                ):
                    break
        finally:
            stream_words.close()
        return words.strip()

    initial = prompt(system)
    receipt = dict(
        kind=choice.kind,
        alternatives=list(choice.options),
        used_history=bool(history),
        method="generation",
    )
    controls["choice_receipt"] = receipt
    if choice.kind == "reason":
        earlier = next(
            (
                turn
                for turn in choice.previous
                if (prior := direct_choice(turn[0]))
                and prior.kind in {"alternatives", "invitation"}
            ),
            choice.previous[-1],
        )
        target = reason_target(choice)
        offered = " or ".join(choice.options) or earlier[0]
        detail = "Which concrete difference mattered to your decision?"
        if choice.reason_subject:
            detail = "The visitor asks: " + query
        elif target:
            detail = "Which quality or effect of that option makes you prefer it?"
        elif choice.prior_selection in {"either one", "no preference"}:
            detail = "What do these options have in common that makes either acceptable to you? Name the options in your explanation."
        elif choice.prior_selection == "neither one":
            detail = "What makes both options unappealing to you? Mention a quality of the options."
        elif choice.prior_selection == "rather not say":
            detail = "What makes this preference personal to you?"
        reason_prompt = [
            dict(
                role="system",
                content="Describe one concrete feature or effect of your choice that matters to you. Mention the choice and that detail in one first-person sentence.",
            ),
            dict(
                role="user",
                content=f'The visitor offered {offered}. You answered: "{earlier[1]}". {detail}',
            ),
        ]
        if choice.reason_subject:
            reason_prompt = [
                dict(
                    role="system",
                    content="Tell the person what came to mind when you used those words. Give one concrete association or detail.",
                ),
                *history,
                request,
            ]
            settings["offered_openings"] = [choice.reason_subject, "It", "The"]
        settings["use_checkpoint_memory"] = False
        answer = draft(reason_prompt)
        if not gives_reason(answer, choice) and not uncertain_reason(answer):
            # Restore the actual reference inside the follow-up. Numeric regulation
            # stays active; this independent retry doesn't retrieve another episode.
            instruction = "You are explaining a real answer you gave. Give a specific, relevant reason or say plainly if you cannot identify one."
            answer = draft(
                [
                    dict(role="system", content=instruction),
                    dict(
                        role="user",
                        content=f'About {offered}, you said "{earlier[1]}". {detail}',
                    ),
                ]
            )
            receipt["method"] = "generated explanation retry"
        receipt["gave_reason"] = gives_reason(answer, choice)
        # A plainly acknowledged lack of a reason is preferable to publishing
        # an unrelated claim as an explanation. Let the checkpoint word it.
        if not receipt["gave_reason"] and not uncertain_reason(answer):
            answer = draft(
                [
                    dict(
                        role="system",
                        content="You cannot identify a specific reason for your preference. Say that plainly to the person who asked why, in your own short sentence.",
                    ),
                    dict(role="user", content=query),
                ]
            )
            receipt["gave_reason"] = gives_reason(answer, choice)
            receipt["method"] = "acknowledging uncertainty"
        receipt["explanation"] = (
            "uncertain"
            if uncertain_reason(answer)
            else ("specific" if receipt["gave_reason"] else "unresolved")
        )
        return answer
    if choice.kind == "reference":
        return draft(initial)
    # A repeat uses the answer this resident communicated. For a fresh question,
    # let the model speak freely before offering a ballot (whose labels can bias it).
    options = ballot(choice)
    if choice.prior_selection in options and not explain:
        selected = choice.prior_selection
        receipt.update(method="previous checkpoint selection", selected=selected)
        return punctuate(selected)
    answer = draft(initial)
    selection = answer_selection(answer, choice)
    if selection and (
        not choice.prior_selection or selection == choice.prior_selection
    ):
        receipt["selected"] = selection
        return answer
    if choice.prior_selection in options:
        selected = choice.prior_selection
    else:
        try:
            selected, votes, rule = select_reply(choose, initial, options)
        except ValueError:
            # Some swappable text endpoints can speak a choice but fail to return
            # a valid option number. Keep their actual answer if the retry settles it.
            settings["use_checkpoint_memory"] = False
            answer = draft(
                prompt(system + " State your own answer directly in a short sentence.")
            )
            if not (selection := answer_selection(answer, choice)):
                raise
            receipt.update(method="generated selection retry", selected=selection)
            return answer
        receipt.update(ballot_votes=votes, ballot_rule=rule)
    receipt.update(
        method="previous checkpoint selection"
        if choice.prior_selection in options
        else "checkpoint selection",
        selected=selected,
    )
    surface = punctuate(selected)
    if explain:
        if preview:
            preview(surface)
        reason = draft(
            prompt(
                system
                + " Your choice was "
                + selected
                + ". Explain just the reason for it."
            )
        )
        if gives_reason(reason, choice) and answer_selection(reason, choice) in {
            None,
            selected,
        }:
            receipt["gave_reason"] = True
            return surface + " " + reason
    return surface


def punctuate(label):
    words = label[:1].upper() + label[1:]
    return words if words.endswith((".", "!", "?")) else words + "."
