"""Words a resident can say within earshot of other Minecraft players."""

import json
import re

from cardinal_dialogue import (
    complete_opening,
    repeated_answer,
    repeats_subject,
    stale_opening,
    topic_terms,
)
from cardinal_regulation import regulating


def roleplay_coordination(frame, channel):
    if channel in ("looc", "ooc"):
        return True
    return channel == "whisper" and (
        not frame.get("account_name") or frame.get("chat_mode") in ("social", "replies")
    )


def addressed_message(line, name, frame):
    """Remove a leading vocative only when punctuation or an @ marks the addressee."""
    persona = frame.get("roleplay_persona") or {}
    names = [
        value
        for value in (name, frame.get("account_name"), persona.get("name"))
        if value
    ]
    if not names:
        return line
    identifiers = "|".join(
        re.escape(value) for value in sorted(names, key=len, reverse=True)
    )
    match = re.match(
        r"^\s*(?:@(?:"
        + identifiers
        + r")\b[\s,:;!—–-]+|(?:"
        + identifiers
        + r")\s*[,!:—–]\s*)(\S.*)$",
        line,
        re.I | re.S,
    )
    return match[1] if match else line


def roleplay_convention(frame, resident_name=None, *, channel=None):
    if roleplay_coordination(frame, channel):
        return ""
    if frame.get("roleplay_profile") in ("lotc", "fables"):
        persona = frame.get("roleplay_persona") or {}
        known_as = persona.get("name")
        identity = f"Your name is {resident_name}. " if resident_name else ""
        trip = frame.get("journey") or {}
        if trip.get("destination") and trip.get("remaining") is not None:
            if trip.get("arrival") or trip.get("state") == "arrived":
                identity += f"You have visited {trip['destination']} in {trip.get('realm', 'the realm')}. "
            else:
                identity += f"You're here to reach {trip['destination']} in {trip.get('realm', 'the realm')}. "
        if (
            known_as
            and resident_name
            and known_as.casefold() != resident_name.casefold()
        ):
            identity += f"People here may address you by the local name {known_as}. "
        race = persona.get("race", "")
        # These are cultural groups within humanity in the LoTC lore.
        # https://wiki.lordofthecraft.net/index.php?title=Human
        human = frame["roleplay_profile"] == "lotc" and race.casefold() in {
            "highlander",
            "heartlander",
            "farfolk",
            "adunian",
        }
        heritage = (
            (
                f"You are human, of {race} heritage. "
                if human
                else f"Your local heritage is {race}. "
            )
            if race
            else ""
        )
        return (
            identity
            + heritage
            + "For questions about your life or the world, use what you know from your "
            "own plans, memories and observations. Be brief and say when a detail is unknown. "
            "Other people choose their own actions and reactions."
        )
    return ""


def surroundings(frame):
    facts = {
        key: frame[key]
        for key in (
            "place",
            "day",
            "precipitation",
            "sheltered",
            "wet",
            "underfoot",
            "ahead",
        )
        if frame.get(key) is not None
    }
    if "precipitation" not in facts and "rain" in frame:
        facts["rain"] = frame["rain"]
    if frame.get("surroundings"):
        facts["nearby"] = list(frame["surroundings"])[:6]
    held = frame.get("player_action", {}).get("held")
    motion = frame.get("own_movement", {}).get("action")
    if held:
        facts["holding"] = held
    if motion:
        facts["doing"] = motion
    return json.dumps(facts, ensure_ascii=False)


def unobserved_material(words, frame):
    """Check claims of nearby Minecraft materials against the current public senses."""
    if not any(frame.get(k) for k in ("underfoot", "ahead", "surroundings")):
        return False
    try:
        from embodied_policy import material_in
        from embodied_evidence import entailment_pair

        material = material_in(words).replace("_", " ")
        if not material:
            return False
        observed = surroundings(frame).replace("_", " ").casefold()
        if re.search(r"\b" + re.escape(material) + r"\b", observed):
            return False
        present = entailment_pair(
            words, material.capitalize() + " is here in my immediate surroundings."
        )
        reference = (
            r"\b(?:this|these|that|those|the same)\s+" + re.escape(material) + r"\b"
        )
        local_reference = re.search(reference, words, re.I) and re.search(
            r"\b(?:here|beside me|beside us|underfoot)\b", words, re.I
        )
        # A present-tense demonstrative already locates its subject in the shared scene.
        # Past events, wishes and questions can legitimately mention something absent.
        present_subject = re.search(
            r"(?:^|[.!?]\s+)"
            + reference
            + r"(?:\s+(?:is|are|looks?|sounds?|feels?)\b|['’]s\s)",
            words,
            re.I,
        )
        referred_here = bool(local_reference or present_subject)
        if present < 0.985 and (not referred_here or "?" in words):
            return False
        desired = entailment_pair(words, "I would like to find " + material + ".")
        return present - desired > 0.20 or (
            referred_here and desired < 0.25 and "?" not in words
        )
    except (ImportError, FileNotFoundError):
        # Portable setups without the optional local verifier still receive the measured scene.
        return False


def echoes_phrase(words):
    tokens = re.findall(r"\w+", words.casefold())
    links = {
        "against",
        "across",
        "and",
        "beside",
        "on",
        "over",
        "through",
        "to",
        "under",
        "with",
    }
    for size in range(2, len(tokens) // 2 + 1):
        for start in range(len(tokens) - 2 * size + 1):
            end = start + size
            phrase = tokens[start:end]
            if tokens[end : end + size] == phrase or (
                tokens[end] in links and tokens[end + 1 : end + 1 + size] == phrase
            ):
                return True
    return False


def spoken_scene(frame, question=None, *, current_facts_only=False, background=()):
    """Short factual context shared by ordinary replies and spontaneous speech."""
    facts = json.loads(surroundings(frame))
    parts = []
    field_labels = {}
    if "day" in facts:
        parts.append("It's daytime." if facts["day"] else "It's nighttime.")
    for key, phrase in (
        ("place", "You're in"),
        ("underfoot", "You're standing on"),
        ("ahead", "You're facing"),
        ("holding", "You're holding"),
        ("doing", "Your current activity is"),
    ):
        value = facts.get(key)
        if isinstance(value, str) and value not in ("", "air", "none", "observe"):
            parts.append(phrase + " " + value.replace("_", " ") + ".")
    if nearby := facts.get("nearby"):
        parts.append(
            "Nearby: "
            + ", ".join(str(item).replace("_", " ") for item in nearby[:4])
            + "."
        )
    if rain := facts.get("precipitation"):
        parts.append(
            {
                "none": "The weather is dry.",
                "rain": "It is raining here right now.",
            }.get(rain, "The weather is " + str(rain) + ".")
        )
    elif "rain" in facts:
        parts.append(
            "It is raining here right now." if facts["rain"] else "The weather is dry."
        )
    if facts.get("sheltered"):
        parts.append("You're under cover.")
    if facts.get("wet"):
        parts.append("You're wet.")
    if current_facts_only:
        trip = frame.get("journey") or {}
        if trip.get("destination") and trip.get("remaining") is not None:
            destination = trip["destination"] + (
                " in " + trip["realm"] if trip.get("realm") else ""
            )
            arrived = trip.get("arrival") or trip.get("state") == "arrived"
            fact = (
                ("I have reached " if arrived else "I am travelling to ")
                + destination
                + "."
            )
            parts.append(fact)
            field_labels[fact] = (
                "My arrival, the place I reached."
                if arrived
                else "My travel destination, where I am going."
            )
    if question:
        eye = (frame.get("neuro", {}).get("open_imagination") or {}).get(
            "resident_eye"
        ) or {}
        focus = (eye.get("interpretation") or {}).get("fixation")
        if focus and focus["score"] >= 0.25:
            parts.append("The center of your view resembles " + focus["subject"] + ".")
    if question and parts:
        try:
            from embodied_policy import vector

            if current_facts_only:
                from torch.nn.functional import cosine_similarity

                relevant = []
                for clause in re.split(
                    r"(?<=[?!])\s+|\s+and\s+(?=(?:where|when|what|which|who|how|why)\b)",
                    question,
                    flags=re.I,
                ):
                    query = vector(clause)
                    scores = {
                        item: float(cosine_similarity(query, vector(item), dim=0))
                        for item in parts
                    }
                    for item, label in field_labels.items():
                        scores[item] = max(
                            scores[item],
                            float(cosine_similarity(query, vector(label), dim=0)),
                        )
                    fact = max(scores, key=scores.get)
                    score = scores[fact]
                    overheard = max(
                        (
                            float(cosine_similarity(query, vector(item), dim=0))
                            for item in background
                        ),
                        default=0.0,
                    )
                    if overheard >= max(0.30, score):
                        return ""
                    if score >= 0.30 and fact not in relevant:
                        relevant.append(fact)
                return " ".join(relevant)
            query = vector(question)
            ranked = sorted(
                ((float(query @ vector(fact)), fact) for fact in parts), reverse=True
            )
            parts = [fact for score, fact in ranked[:2] if score >= 0.30]
        except (ImportError, FileNotFoundError):
            if current_facts_only:
                return ""
    return " ".join(parts)


def shared_reply(
    name,
    speaker,
    line,
    frame,
    scope,
    history,
    opener,
    evidence,
    measure,
    limit,
    *,
    nearby=(),
):
    from cardinal_conversation_memory import (
        select_history,
        recalled_name,
        recalled_fact,
        turn_focus,
        extra_question,
        shareable_plan,
    )

    coordination = roleplay_coordination(frame, scope["channel"])
    if coordination:
        line = addressed_message(line, name, frame)
    value = recalled_name(line, history)
    fact = None if value or evidence else recalled_fact(line, history)
    if (value or fact) and not extra_question(line):
        return [dict(role="user", content=line)], dict(
            seed=int(frame["tick"]) % 2**32,
            temperature=0.28,
            recent=[],
            use_checkpoint_memory=False,
            player_body=True,
            casual=True,
            allow_repeat=True,
            compact_native=False,
            conversation_draft=True,
            recalled_name=value,
            recalled_fact=fact,
            observed_names=[value] if value else [],
        )
    if coordination:
        from embodied_policy import context_independence

        turns = []
        if context_independence(line) < 0.88:
            context = "You and the player you're talking to are both in Minecraft. Answer the player directly."
            source = turn_focus(line)
            if source == "self":
                context += f" Your character here is {name}."
                if account := frame.get("account_name"):
                    context += f" Your Minecraft username is {account}."
            trip = frame.get("journey") or {}
            if source == "intention" and trip.get("destination"):
                context += f" Your current trip is to {trip['destination']}. Travel status is {trip.get('state', 'unknown')}."
            turns.append(dict(role="system", content=context))
            for question, answer in select_history(line, history):
                turns.extend(
                    (
                        dict(role="user", content=question),
                        dict(role="assistant", content=answer),
                    )
                )
        turns.append(dict(role="user", content=line))
        while len(turns) > 2 and measure(turns) > limit - 96:
            del turns[1:3]
        return turns, dict(
            seed=int(frame["tick"]) % 2**32,
            temperature=0.1,
            recent=[a for _, a in history[-4:]],
            resident_name=name,
            player_body=True,
            compact_native=False,
            use_checkpoint_memory=False,
            casual=True,
            allow_repeat=False,
            conversation_draft=True,
        )
    source = turn_focus(line)
    identity = f"You're {name}. " if source in (None, "self") else ""
    partner = "the person beside you" if frame.get("roleplay_profile") else speaker
    context = (
        identity
        + f"You're chatting with {partner}. Answer their latest message directly in ordinary spoken language."
    )
    if source == "intention" and (plan := shareable_plan(frame)):
        context += " Your current plan is " + json.dumps(plan, ensure_ascii=False) + "."
    if convention := roleplay_convention(frame, name, channel=scope["channel"]):
        context += " " + convention
    if scope["channel"] == "public" and len(frame.get("avatars") or ()) > 1:
        context += " In public chat."
    question = "?" in line or re.match(
        r"^\s*(?:who|what|when|where|why|how|which|can|could|would|will|are|is|did|do|does)\b",
        line,
        re.I,
    )
    grounded = ""
    if (
        convention
        and question
        and not (history or opener or evidence)
        and source not in ("feeling", "intention", "self")
    ):
        grounded = spoken_scene(frame, line, current_facts_only=True, background=nearby)
    facts = grounded or spoken_scene(frame, line)
    if grounded:
        context = (
            "You're speaking with someone. Give them a short, ordinary reply that answers the whole question. "
            "Facts you know firsthand: "
            + grounded
            + " You can offer advice or an opinion. Speak only from these facts about events that happened."
        )
    elif facts:
        context += "\n" + facts
    if opener:
        context += "\nYou just said to this player " + json.dumps(
            opener, ensure_ascii=False
        )
    if evidence:
        context += "\nObserved outcome " + json.dumps(evidence, ensure_ascii=False)
    turns = [dict(role="system", content=context)]
    recalled = select_history(line, history)
    for question, answer in recalled:
        turns.extend(
            (
                dict(role="user", content=question),
                dict(role="assistant", content=answer),
            )
        )
    turns.append(dict(role="user", content=line))
    while len(turns) > 2 and measure(turns) > limit - 96:
        del turns[1:3]
    # A player's own words also drive the checkpoint's learned attention. Other
    # people's speech belongs in attributed background, never in that turn.
    for start in range(0 if grounded else len(nearby)):
        quoted = json.dumps(nearby[start:], ensure_ascii=False)
        background = dict(
            role="system",
            content=turns[0]["content"]
            + "\nEarlier public conversation (background): "
            + quoted,
        )
        if measure([background, *turns[1:]]) <= limit - 96:
            turns[0] = background
            break
    settings = dict(
        seed=int(frame["tick"]) % 2**32,
        temperature=0.55,
        recent=[a for _, a in history[-4:]],
        resident_name=name,
        compact_native=False,
        use_checkpoint_memory=not recalled and source in (None, "self"),
        player_body=True,
        casual=True,
        allow_repeat=False,
        conversation_draft=True,
    )
    if frame.get("roleplay_profile") == "lotc":
        settings["roleplay_emotes"] = not question
    if grounded:
        settings["grounded_shared_reply"] = True
    if source == "feeling":
        emotions = frame.get("neuro", {}).get("emotions") or frame.get("neuro", {}).get(
            "regulation", {}
        )
        observed = {
            k: emotions[k]
            for k in ("joy", "sadness", "fear", "irritability", "curiosity", "warmth")
            if isinstance(emotions.get(k), (int, float))
        }
        if observed and max(observed.values()) >= 0.22:
            feeling = max(observed, key=observed.get)
            note = f" Your strongest current feeling is {feeling}."
            if (
                measure(
                    [{**turns[0], "content": turns[0]["content"] + note}, *turns[1:]]
                )
                <= limit - 64
            ):
                turns[0]["content"] += note
    labels = [
        frame.get("underfoot"),
        frame.get("ahead"),
        frame.get("place"),
        frame.get("player_action", {}).get("held"),
        *frame.get("surroundings", ()),
    ]
    settings["observed_names"] = list(
        dict.fromkeys(
            label.replace("_", " ")
            for label in labels
            if isinstance(label, str) and label and label.replace("_", " ") in facts
        )
    )[:8]
    if settings["observed_names"]:
        settings["temperature"] = 0.28
    if value:
        settings["recalled_name"] = value
        settings["observed_names"] = [value, *settings["observed_names"]][:8]
        turns[0]["content"] += (
            "\nThe speaker's recorded name for it is "
            + json.dumps(value, ensure_ascii=False)
            + "."
        )
    from cardinal_preferences import direct_choice, ballot

    offer = direct_choice(line)
    if offer and offer.kind == "alternatives":
        settings["offered_openings"] = ballot(offer)
    return turns, settings


def voluntary_remark(
    frame, name, listener, recent, generate, select=None, *, feedback=None
):
    """One model completion can either open a conversation, think aloud or stay silent."""
    heard_before = list(recent)[-12:]
    recent = heard_before[-5:]
    checks = []
    if feedback is not None:
        feedback["draft_checks"] = checks
    facts = json.loads(surroundings(frame))
    cues = []
    objects = {}
    for key, phrase in (
        ("ahead", "In front of you"),
        ("holding", "In your hand"),
        ("doing", "You are busy with"),
        ("underfoot", "Under your feet"),
        ("place", "You are at"),
    ):
        value = facts.get(key)
        if (
            isinstance(value, str)
            and value
            and value not in ("air", "none", "observe", "idle")
        ):
            value = value.replace("_", " ")
            cues.append(phrase + " " + value + ".")
            if key in ("ahead", "underfoot", "holding"):
                objects[cues[-1]] = value
    for item in facts.get("nearby", ()):
        if isinstance(item, str) and item and item != "air":
            value = item.replace("_", " ")
            cues.append("Nearby you can see " + value + ".")
            objects[cues[-1]] = value
    if facts.get("precipitation") not in (None, "none"):
        cues.append("Outside there is " + str(facts["precipitation"]) + ".")
    elif facts.get("rain"):
        cues.append("It's raining.")
    if "day" in facts:
        cues.append("It's daytime." if facts["day"] else "It's nighttime.")
    if facts.get("sheltered"):
        cues.append("You're under cover.")
    alone = not listener and not frame.get("within_earshot", frame.get("players", 0))
    emotion = frame.get("neuro", {}).get("emotions", {})
    feelings = [
        (v, k)
        for k, v in emotion.items()
        if isinstance(v, (int, float))
        and v > 0.25
        and k in ("curiosity", "warmth", "joy", "sadness", "fear", "surprise")
    ]
    if (
        not listener
        and not frame.get("account_name")
        and not frame.get("within_earshot", frame.get("players", 0))
    ):
        ideas = frame.get("neuro", {}).get("activity_proposals") or []
        if ideas and isinstance(ideas[-1], dict) and ideas[-1].get("activity"):
            cues.append(
                "You were considering " + str(ideas[-1]["activity"])[:160] + "."
            )
    task_state = frame.get("fieldwork", {})
    if task_state.get("observed") and task_state.get("choice"):
        cues.insert(
            0,
            "You just observed "
            + str(task_state["observed"])
            + ". You chose to "
            + str(task_state["choice"])
            + ".",
        )
    cues = list(dict.fromkeys(cues))
    mentioned = [topic_terms(line) for line in recent]
    cues.sort(key=lambda cue: sum(len(topic_terms(cue) & terms) for terms in mentioned))

    def setting(attempt):
        context = roleplay_convention(frame, name) or f"You are {name}."
        if listener:
            context += (
                " You're speaking to the person beside you."
                if frame.get("roleplay_profile")
                else f" You're speaking directly to {listener}."
            )
        elif alone:
            context += " You're on your own. Any words you say are to yourself."
        if feelings:
            context += " You feel " + max(feelings)[1] + "."
        if cues:
            context += " " + cues[min(attempt, len(cues) - 1)]
        context += " You may stay quiet (WAIT)."
        return dict(role="system", content=context)

    settings = dict(
        seed=int(frame["tick"]) % 2**32,
        temperature=0.65,
        recent=recent,
        compact_native=False,
        use_checkpoint_memory=False,
        first_utterance=True,
    )
    outgoing = frame.get("sociability", 0) >= 0.5
    with regulating(frame):
        if select:
            decision = [setting(0), dict(role="user", content="Speak now or wait?")]
            if (select(decision, ["speak", "wait"]) or "").strip().casefold().rstrip(
                "."
            ) != "speak":
                return ""
        if listener:
            purposes = (
                "Invite the person beside you to try something together.",
                "Ask them one specific question they'd enjoy answering.",
                "Tell them something about this place that could start a conversation.",
            )
        else:
            purposes = (
                "Say what catches your eye here and why.",
                "Say what you'd like to do with something you can see here.",
                "React to your surroundings in an everyday, first-person aside.",
            )
        start = len(recent) + int(frame["tick"]) // 20
        cortex = frame.get("neuro", {}).get("human_microcircuit", {}).get("outputs", {})
        if cortex:
            channels = (
                ("warmth", "curiosity", "vision")
                if listener
                else ("vision", "curiosity", "startle")
            )
            activity = [float(cortex.get(k, 0.0)) for k in channels]
            if max(activity) - min(activity) > 0.015:
                start = max(range(len(channels)), key=activity.__getitem__)
        alternative = ""
        best_relevance = -1.0
        for attempt in range(2):
            purpose = (start + attempt) % len(purposes)
            task = purposes[purpose]
            subject = objects.get(cues[min(attempt, len(cues) - 1)]) if cues else None
            observed_topic = (
                subject if outgoing and (not listener or purpose == 2) else None
            )
            ask = outgoing and listener and purpose in (0, 1)
            if observed_topic:
                task = f"What strikes you about the {observed_topic} here? Name the detail as you speak."
                settings = {**settings, "observed_names": [observed_topic]}
            elif ask:
                task = (
                    "Invite your listener to do one specific thing with you."
                    if purpose == 0
                    else "Ask your listener something about their own interests."
                )
            if alone:
                task += " Give a personal thought in the first person."
                if checks and checks[-1] == "wrong addressee":
                    task += " The last draft addressed a listener. You're alone."
            task += " Give just the words you'd say, in one short, complete line."
            messages = [setting(attempt), dict(role="user", content=task)]
            draft = generate(messages, 40, social=settings)
            words = " ".join((draft or "").strip().strip('"').split())
            if not words or words.casefold().strip(".") in {
                "wait",
                "quiet",
                "silence",
                "silent",
                "null",
                "speak",
            }:
                checks.append("silence")
                return alternative
            # A vocative addresses the listener. A resident introducing themself is valid.
            swapped = (
                listener
                and listener.casefold() != name.casefold()
                and re.search(
                    r"(?:^|,\s*)" + re.escape(name) + r"\s*(?=[,!?]|[.]*$)", words, re.I
                )
            )
            if listener:
                partner = re.escape(listener)
                swapped = swapped or re.search(
                    rf"\b(?:you\s+(?:and|or)\s+{partner}|{partner}\s+(?:and|or)\s+you)\b",
                    words,
                    re.I,
                )
            words = complete_opening(words)
            addresses_someone = alone and re.search(
                r"\b(?:you|your|yours|yourself)\b", words, re.I
            )
            # A statement can open a conversation too. Evaluate what the model said instead of
            # holding up a new listener until the model supplies a particular punctuation mark.
            social_line = bool(
                listener
                and (
                    re.search(
                        r"\b(?:you|your|we|let's|let’s|shall|join)\b", words, re.I
                    )
                    or re.search(r"\b" + re.escape(name) + r"\b", words, re.I)
                    or "?" in words
                )
            )
            relevance = 1.0
            if (
                observed_topic
                and not social_line
                and not (topic_terms(observed_topic) & topic_terms(words))
            ):
                try:
                    from embodied_policy import vector
                    from torch.nn.functional import cosine_similarity

                    relevance = float(
                        cosine_similarity(vector(observed_topic), vector(words), dim=0)
                    )
                except (ImportError, FileNotFoundError):
                    relevance = 0.0
            # A bare pointer needs a shared gesture to identify its referent. These are
            # unsolicited turns, so nobody has just asked which object the resident means.
            bare_pointer = re.fullmatch(
                r"(?:this|that|these|those)(?:\s+(?:right|over|here|there))*[.!]?",
                words,
                re.I,
            )
            if not words or len(words) > 260 or words.startswith("/") or bare_pointer:
                checks.append("incomplete utterance")
            elif addresses_someone or swapped:
                checks.append("wrong addressee")
            elif (
                stale_opening(words, recent)
                or echoes_phrase(words)
                or repeated_answer(words, heard_before)
                or repeats_subject(words, heard_before)
            ):
                checks.append("repetition")
            elif unobserved_material(words, frame):
                checks.append("unsupported observation")
            else:
                if relevance >= 0.4:
                    checks.append("accepted")
                    return words
                checks.append("alternative subject")
                # An aside can be a personal reaction. Prefer a more specific draft while preserving
                # a valid original when the model finds neither subject especially interesting.
                if relevance > best_relevance:
                    alternative, best_relevance = words, relevance
            if attempt == 0:
                settings = {
                    **settings,
                    "seed": (settings["seed"] + 7919) % 2**32,
                    "recent": [*recent[-4:], words],
                }
                settings.pop("observed_names", None)
    return alternative
