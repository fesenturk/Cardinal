"""Conversation turns and a small PyTorch interface to Cardinal's fused token logits."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache

import torch
from cardinal_activity import current_scene_feedback, held_focus
from cardinal_speech_text import allows_repetition, repeated_answer


CONVERSATION_VERSION = 5


def irrelevant_interface_claim(words, question):
    """An unrelated software introduction cannot answer an in-world conversation."""
    terms = r"(?:assistant|language model|chatbot|computer program|artificial intelligence|AI)"
    if re.search(r"\b" + terms + r"\b", question, re.I):
        return False
    return bool(
        re.search(
            r"^\s*(?:as (?:an? )?(?:(?:AI|virtual|digital) )?"
            + terms
            + r"\b|i(?:['’]m| am) (?:just |only )?(?:an? )?(?:(?:AI|virtual|digital) )?"
            + terms
            + r"(?:[.!?,]|\s+(?:so|and i (?:can|cannot))\b|\s*$))",
            words,
            re.I,
        )
    )


def exchanges(resident, speaker, *, version=None, chat_scope=None):
    """Only a recorded model generation can become an assistant example on a future turn."""
    found = []
    for index in reversed(resident.speech_receipts):
        receipt = resident.speech_receipts[index]
        if receipt.get("source") in (
            "verified Java profile",
            "visual observation",
            "conversation quotation",
        ):
            continue
        if receipt.get("chat_scope") != chat_scope:
            continue
        if version is not None and receipt.get("conversation_version") != version:
            continue
        author_at_time = (receipt.get("speaker") or "").casefold()
        known_profile = bool(chat_scope and chat_scope.get("recipient"))
        if (
            not receipt.get("model")
            or not author_at_time
            or (not known_profile and author_at_time != speaker.casefold())
            or not 0 < index < len(resident.dialogue)
        ):
            continue
        name, question = resident.dialogue[index - 1]
        author, reply = resident.dialogue[index]
        if (
            name.casefold() != author_at_time
            or author != "You"
            or hashlib.sha256(reply.encode()).hexdigest() != receipt.get("sha256")
        ):
            continue
        if irrelevant_interface_claim(reply, question):
            continue
        found.append((question, reply))
        if len(found) == 8:
            break
    return found[::-1]


_COMMON_SPEECH_WORDS = frozenset(
    "a an the to and or but by it its it's is are was were be been that this those these them there here my me your you you're i i'm we us our do does did can could would should if of in on off at against as from for with what how why who ever have has think wonder feels feel same about just quite like want something someone anything really maybe let's lets".split()
)


def topic_terms(line):
    return {
        word.removesuffix("s")
        for word in re.findall(r"[\w']+", line.casefold())
        if len(word) > 2 and word not in _COMMON_SPEECH_WORDS
    }


def repeats_subject(words, previous):
    """Detect an identical subject paraphrased several ways in voluntary speech."""
    vocabulary = topic_terms(words)
    for old in previous:
        old_terms = topic_terms(old)
        overlap = vocabulary & old_terms
        if (
            len(overlap) >= 3
            and len(overlap) / max(1, min(len(vocabulary), len(old_terms))) >= 0.7
        ):
            return True
    return False


def stale_opening(words, previous):
    """Repeated sentence starts and recurring subjects across unsolicited remarks."""

    def lead(line):
        return re.findall(r"[\w']+", line.casefold())[:2]

    sample = previous[-5:]
    opening = lead(words)
    leads = [lead(line) for line in sample]
    if len(opening) == 2 and (opening in leads[-2:] or leads.count(opening) >= 2):
        return True
    subjects = [topic_terms(line) for line in sample]
    return any(
        sum(term in old for old in subjects[-3:]) >= 2
        or sum(term in old for old in subjects) >= 3
        for term in topic_terms(words)
    )


def initiate_conversation(
    frame,
    listener,
    *,
    name,
    history,
    recent,
    generate,
    measure,
    context_limit=1024,
    relationship=None,
    intention=None,
    feedback=None,
    select=None,
):
    """Ask for a voluntary utterance during a real pause. An empty result stays private."""
    from cardinal_activity import activity_observations, focus_with_plan
    from cardinal_desire import social_motivation
    from cardinal_regulation import regulating

    if not listener or not name or listener.casefold() == name.casefold():
        return ""
    from cardinal_planned_speech import subject_of, topic_speech

    if subject := subject_of(intention, listener):
        prior = [
            *(recent or ()),
            *(m["content"] for m in history[-6:] if m.get("role") == "assistant"),
        ]

        def formulate(turns, attempt):
            if measure(turns) > context_limit - 52:
                return ""
            seed = int(frame.get("tick", 0)) % (2**32)
            with regulating(frame):
                return generate(
                    turns,
                    52,
                    social=dict(
                        seed=(seed + attempt) % (2**32),
                        temperature=0.4,
                        recent=[],
                        allow_repeat=True,
                        use_checkpoint_memory=False,
                    ),
                )

        def decide(turns, options):
            if measure(turns) > context_limit - 16:
                return None
            with regulating(frame):
                return select(turns, options)

        return topic_speech(
            subject,
            listener=listener,
            generate=formulate,
            recent=prior,
            feedback=feedback,
            select=decide if select else None,
        )
    context = {
        "resident": name,
        "listener": listener,
        "situation": "You are together. Nobody has just addressed you.",
    }
    instruction = (
        "Decide privately whether you want to start a conversation with the listener. "
        "You choose the subject. A thought, a shared experience or something you are curious about can give you a reason "
        "to speak. Speak from your own experience. Let an uneventful pause stand if you have nothing to add. "
        'Return one JSON object with the single field "say". Its value is either null for silence '
        "or one short, natural utterance in your own words, exactly as the listener will hear it."
    )
    outgoing = frame.get("sociability", 0) >= 0.5
    if outgoing:
        instruction = "Start a conversation about something you care about. One spoken line, or WAIT."
        context.pop("situation")

    def prompt():
        return [
            {"role": "system", "content": instruction},
            {
                "role": "user",
                "content": json.dumps(
                    context, ensure_ascii=False, separators=(",", ":")
                ),
            },
        ]

    budget = 40 if outgoing and not intention else 76

    def include(key, value):
        if not value:
            return
        context[key] = value
        if measure(prompt()) > context_limit - budget:
            del context[key]

    tissue = frame.get("neuro", {})
    focus = focus_with_plan(
        tissue.get("open_imagination"), tissue.get("activity_proposals", [])
    )
    bond = social_motivation(tissue, relationship)
    if focus:
        include("current_bodily_feelings", focus.get("drives"))
        include("current_thought", focus["thought"])
        include("my_imagined_scene", focus.get("visual_subjects") or focus.get("image"))
    if bond:
        include(
            "my_feelings_toward_this_listener",
            {
                k: round(v, 2)
                for k, v in bond.items()
                if k != "current_sexual_desire" and (not outgoing or focus or v >= 0.40)
            },
        )
    if intention:
        from quinella_encounters import partner_intention

        instruction = (
            "You have chosen to start a conversation with the listener about your current intention. "
            "Speak directly to them in your own words in one conversational sentence. Use ordinary first-person language. "
            "Return only what you want them to hear. You can also remain silent."
        )
        if partner_intention(intention):
            instruction += " Your chosen activity involves the listener. If you want to invite them, name what you want and ask whether they would like it too."
        include("what_I_chose_to_tell_this_person", intention)
    if focus and focus.get("plan"):
        include("last_considered_activity", focus["plan"])
    if focus or "my_feelings_toward_this_listener" in context:
        instruction += " The feelings are yours. You may share your interest or attraction in ordinary first-person language, ask a question, or keep it private. The other person's wishes are theirs."
    # Carry genuine, attributable turns. The model is free to start a new subject.
    turns = [
        {
            "speaker": listener if m["role"] == "user" else name,
            "words": m["content"][:280],
        }
        for m in history
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ]
    for length in (2, 1) if outgoing and not intention else (6, 4, 2, 1):
        include("previous_conversation", turns[-length:])
        if "previous_conversation" in context:
            break
    observations = activity_observations(frame)
    heard_before = [s for s in recent if isinstance(s, str) and s.strip()][-12:]
    channels = (
        "thought_in_working_memory",
        "associations_from_imagery",
        "current_feelings",
        "place",
        "decoded_mental_image",
        "nearby_objects",
        "recent_sound",
        "holding",
        "surroundings",
        "visual_impression",
        "day",
    )
    for key in channels:
        value = observations.get(key)
        if (
            not focus
            and not intention
            and isinstance(value, str)
            and key == "thought_in_working_memory"
            and repeats_subject(value, heard_before)
        ):
            continue
        if (
            outgoing
            and not intention
            and key == "current_feelings"
            and isinstance(value, dict)
        ):
            value = dict(
                sorted(value.items(), key=lambda item: item[1], reverse=True)[:2]
            )
        if (
            outgoing
            and not intention
            and key
            in (
                "nearby_objects",
                "recent_sound",
                "holding",
                "surroundings",
                "visual_impression",
                "day",
            )
        ):
            if "scene_detail" in context:
                continue
            include("scene_detail", value[:2] if isinstance(value, list) else value)
        else:
            include("your_feelings" if key == "current_feelings" else key, value)
    plans = frame.get("neuro", {}).get("activity_proposals") or ()
    if (
        plans
        and not focus
        and not repeats_subject(str(plans[-1].get("activity") or ""), heard_before)
    ):
        include("last_considered_activity", plans[-1].get("activity"))
    spoken = heard_before[-5:]
    if spoken and not outgoing:
        include("things_you_have_already_brought_up", [s[:180] for s in spoken[-2:]])
    messages = prompt()
    if measure(messages) > context_limit - budget:
        return ""
    seed = int.from_bytes(
        hashlib.blake2s(
            repr(
                (frame.get("session"), frame.get("tick"), name, listener, spoken)
            ).encode(),
            digest_size=4,
        ).digest(),
        "big",
    )
    settings = dict(
        seed=seed,
        temperature=0.65,
        recent=[s[:1000] for s in spoken],
        allow_repeat=False,
        use_checkpoint_memory=True,
    )
    if outgoing and not intention:
        settings.update(
            first_utterance=True,
            compact_native=False,
            casual=True,
            use_checkpoint_memory=False,
        )
    with regulating(frame):
        raw = generate(messages, budget, social=settings)
    if not isinstance(raw, str):
        return ""
    start = raw.find("{")
    if (intention or outgoing) and start < 0:
        line = " ".join(raw.strip().strip('"').split())
        if line.casefold().rstrip(".") in {
            "null",
            "silence",
            "silent",
            "(silence)",
            "wait",
        }:
            return ""
    else:
        if start < 0:
            return ""
        try:
            response, _ = json.JSONDecoder().raw_decode(raw[start:])
        except ValueError:
            return ""
        if (
            not isinstance(response, dict)
            or set(response) != {"say"}
            or not isinstance(response["say"], str)
        ):
            return ""
        line = " ".join(response["say"].split())
    line = complete_opening(line)
    if (
        not line
        or len(line) > 320
        or line.startswith("/")
        or "{" in line
        or "}" in line
    ):
        return ""
    previous = [
        *heard_before,
        *(m["words"] for m in turns[-6:] if m["speaker"] == name),
    ]
    if repeated_answer(line, previous) or (
        not intention
        and (
            repeats_subject(line, heard_before)
            or outgoing
            and stale_opening(line, spoken)
        )
    ):
        return ""
    if spoken:
        # Rephrasings can repeat an opener even with different surface wording.
        # The encoder is shared with speech comprehension and works across resident LMs.
        from embodied_policy import vector

        similar = max(
            float(
                torch.nn.functional.cosine_similarity(vector(line), vector(old), dim=0)
            )
            for old in spoken
        )
        if similar >= 0.86:
            return ""
    return line


def complete_opening(words):
    """Keep a complete generated sentence if a token-limited ending trails off."""
    if re.search(r"[,;:\-–—(]\s*$", words):
        end = list(re.finditer(r"[.!?](?=\s|$)", words))
        return words[: end[-1].end()].strip() if end else ""
    return words


def following_initiative(messages, controls, speaker, opener, measure, context_limit):
    """Carry a delivered resident opening into the visitor's next real turn."""
    if not opener or not messages or messages[-1].get("role") != "user":
        return messages
    current = messages[-1]
    # A separate assistant turn here would follow another assistant turn on many
    # chat templates. Attribute the recorded words explicitly instead of adding
    # an invented user message to make the roles alternate.
    fact = f"Before {speaker} spoke, you said to them {json.dumps(opener, ensure_ascii=False)}."
    has_context = messages[0]["role"] == "system"
    original = messages[0]["content"] if has_context else ""
    earlier = messages[int(has_context) : -1]
    available = context_limit - min(64, max(8, context_limit // 4))
    annotated = {
        "role": "system",
        "content": original + "\n" + fact if original else fact,
    }
    # Truncate only at an actual user turn, retaining complete question–answer
    # pairs and leaving the current speaker's message untouched.
    starts = [i for i, m in enumerate(earlier) if m["role"] == "user"]
    for start in [*starts, len(earlier)]:
        candidate = [annotated, *earlier[start:], current]
        if measure(candidate) <= available:
            controls["compact_native"] = False
            return candidate
    candidate = [{"role": "system", "content": fact}, current]
    if measure(candidate) <= available:
        controls["compact_native"] = False
        return candidate
    controls["compact_native"] = True
    return [current]


def remembered_name(resident, speaker, line):
    """Recall a name the same speaker assigned to an object, with the most recent matching binding first."""
    if not re.search(
        r"\b(what|which)\b.*\b(name|named|call|called)\b|\b(name of|what.s .* called)\b",
        line,
        re.I,
    ):
        return None
    if re.search(r"\b(should|could|would|suggest|recommend)\b", line, re.I):
        return None
    terms = set(re.findall(r"\w+", line.casefold()))
    for name, statement in reversed(resident.dialogue):
        if name.casefold() != speaker.casefold():
            continue
        binding = re.search(
            r"""(?ix)\b i\s+(?:called|named)\s+(?:my|the|our)\s+([\w' -]+?)\s+["“]([^"”]+)["”]""",
            statement,
        )
        if not binding:
            binding = re.search(
                r"\b(?i:i (?:called|named) (?:my|the|our)) ([\w' -]+?) ([A-Z][\w'-]*(?: [A-Z][\w'-]*)*)\s*[.!]?$",
                statement,
            )
        if not binding:
            binding = re.search(
                r"""(?i:\b(?:my|our) ([\w' -]+?) (?:is called|is named)) ["“]?([\w'-]+(?: [A-Z][\w'-]*)*)["”]?[.!]?$""",
                statement,
            )
        if binding:
            subject, value = binding.groups()
            if subject.split()[-1].casefold() in terms and 0 < len(value) <= 70:
                return value
    return None


def completed_restatement(sentence):
    """Keep the complete generated clause when a partial duplicate runs into it mid-word."""
    for boundary in re.finditer(r"(?<=[a-z])(?=[A-Z])", sentence):
        earlier = sentence[: boundary.start()]
        later = sentence[boundary.start() :]
        prefix = 0
        for a, b in zip(earlier, later):
            if a != b:
                break
            prefix += 1
        if (
            prefix >= 8
            and len(earlier[:prefix].split()) >= 2
            and len(earlier[prefix:].strip()) <= 2
        ):
            return later
    return sentence


def spoken_pieces(pieces, preserve_emotes=False):
    """Stream spoken emphasis immediately. Hold only a possible sentence-initial emote."""
    if preserve_emotes:
        yield from pieces
        return
    prefix = ""
    stars = 0
    marker = 0
    stage = None

    def finish_stage():
        if stage is None:
            return ""
        words = "".join(stage).strip()
        # Players also write full, capitalized stage directions between asterisks.
        # A capitalized emphasis such as *Yes* is still part of the answer.
        if re.match(
            r"^[a-z][a-z'-]+(?:es|s)\b",
            words,
            re.I if words.endswith((".", "…")) else 0,
        ) and not re.search(r"[!?]", words):
            return ""
        return words

    def delimiter(following):
        nonlocal marker, stage
        word = bool(following and (following.isalnum() or following == "_"))
        if marker and stars == marker and not word:
            result = finish_stage()
            marker, stage = 0, None
            return result
        if (
            not marker
            and stars <= 2
            and following
            and not following.isspace()
            and not (prefix[-1:].isalnum() or prefix.endswith("_"))
        ):
            marker = stars
            if stars == 1 and (not prefix.strip() or prefix.rstrip()[-1] in ".!?"):
                stage = []
            return ""
        if stage is not None:
            stage.append("*" * stars)
            return ""
        return "*" * stars

    for piece in pieces:
        output = []
        for char in piece:
            if char == "*":
                stars += 1
                continue
            if stars:
                output.append(delimiter(char))
                stars = 0
            if stage is None:
                output.append(char)
            else:
                stage.append(char)
            prefix = (prefix + char)[-160:]
        if output and (text := "".join(output)):
            yield text
    if stars and (text := delimiter("")):
        yield text
    if stage is not None and (text := finish_stage()):
        yield text


DRIVE_QUESTIONS = {
    "sexual_desire": (
        "Are you sexually aroused or in the mood for intimacy?",
        "Would you like to be intimate with me, or would you prefer some space?",
    ),
    "thirst": (
        "How thirsty do you feel right now?",
        "Would you like a drink of water?",
    ),
}


@lru_cache(maxsize=256)
def general_feeling_question(line):
    from embodied_policy import vector
    from torch.nn.functional import cosine_similarity

    # Sentence embeddings place "you", "I" and "she" unusually close together.
    # Establish the addressee before comparing subjects in that embedding space.
    if not re.search(r"\b(?:you|your)\b", line, re.I):
        return 0.0
    query = vector(line)

    def score(examples):
        return max(
            float(cosine_similarity(query, vector(words), dim=0)) for words in examples
        )

    open_score = score(
        (
            "What is on your mind?",
            "What are you in the mood for?",
            "How do you feel right now?",
            "What are you longing for?",
            "What do you want right now?",
        )
    )
    other = score(
        (
            "How do you feel about my painting?",
            "What are you in the mood to eat for dinner?",
            "What is the weather like?",
            "How do you feel about me?",
            "Who are you?",
        )
    )
    return open_score if open_score >= 0.49 and open_score > other + 0.07 else 0.0


def requested_quotation(line):
    """An explicitly delimited verbatim speech request has an observable target."""
    request, separator, words = line.partition(":")
    if not separator or not 0 < len(words.strip()) <= 240:
        return None
    if not re.search(r"\b(?:quote|repeat|say|read)\b", request, re.I) or not re.search(
        r"\b(?:exact|exactly|verbatim|word for word)\b", request, re.I
    ):
        return None
    return words.strip()


@lru_cache(maxsize=256)
def asks_personal_attraction(line):
    from embodied_policy import vector
    from torch.nn.functional import cosine_similarity

    if not re.search(r"\b(?:me|my|us)\b", line, re.I):
        return False
    query = vector(line)

    def score(group):
        return max(float(cosine_similarity(query, vector(s), dim=0)) for s in group)

    personal = score(
        (
            "Do you feel physically attracted to me?",
            "Do you find me handsome?",
            "Do you fancy me personally?",
            "Do you have a crush on me?",
        )
    )
    other = score(
        (
            "Would you like to kiss me?",
            "Will you go to bed with me?",
            "Do you like my coat?",
            "Would you give me a drink?",
            "Are we friends?",
        )
    )
    return personal >= 0.50 and personal > other + 0.07


def personal_feeling_sentence(stream, query, control, budget):
    value = control["personal_attraction_report"]
    level = "strong" if value >= 0.65 else "little" if value < 0.4 else "some"
    prompt = [
        dict(
            role="system",
            content="Someone asks how you feel about them personally. You feel "
            + level
            + " physical attraction toward this particular person. Answer them in your own conversational words, in one short sentence.",
        ),
        dict(role="user", content=query),
    ]
    settings = {
        **control,
        "compact_native": False,
        "recent": [],
        "allow_repeat": True,
        "waiting_speakers": False,
        "temperature": 0.4,
    }
    for k in (
        "observation_reference_messages",
        "observation_reference",
        "observation_choices",
    ):
        settings.pop(k, None)
    words = "".join(generated_speech(stream, prompt, min(48, budget), settings)).strip()
    return words if re.search(r"\b(?:you|your|between us)\b", words, re.I) else ""


def expresses_sensation(words, drive, value, *, isolated=False):
    from embodied_evidence import entailment_pair
    from cardinal_felt_needs import described_needs
    from embodied_policy import vector
    import torch.nn.functional as F

    if not re.search(r"\b(I|my|me)\b", words, re.I):
        return False
    pair = {
        "thirst": (
            ("I feel thirsty.", "I could really use a drink."),
            ("I do not feel thirsty.", "My thirst is gone."),
        ),
        "sexual_desire": (
            ("I feel sexually aroused.", "I'm turned on."),
            ("I am not feeling sexually aroused.", "I am not turned on."),
        ),
    }[drive]
    positive, negative = (
        max(entailment_pair(words, claim) for claim in group) for group in pair
    )
    if max(positive, negative) >= 0.7:
        return positive >= negative if value >= 0.5 else negative > positive
    estimate = described_needs(words).get(drive)
    if isolated and value < 0.2 and estimate is not None and estimate < 0.25:
        # A body-only question supplies the referent of "it" in a report such as
        # a barely perceptible sensation. An unrelated social turn has no such referent.
        faint = max(
            entailment_pair(words, h)
            for h in (
                "I can barely feel this sensation.",
                "I feel almost nothing physically.",
            )
        )
        if faint > 0.72:
            return True
    topic = float(
        F.cosine_similarity(vector(words), vector(DRIVE_QUESTIONS[drive][0]), dim=0)
    )
    return topic >= 0.43 and estimate is not None and abs(estimate - value) < 0.39


def felt_state_sentence(stream, drive, value, control, budget):
    intensity = (
        "strong"
        if value >= 0.65
        else "moderate"
        if value >= 0.45
        else "slight"
        if value >= 0.18
        else "almost absent"
    )
    sensation = {"sexual_desire": "sexual arousal", "thirst": "thirst"}[drive]
    prompt = [
        dict(
            role="system",
            content="Give a concise first-person report of the supplied physical measurement. State what you can feel using conversational language.",
        ),
        dict(
            role="user",
            content=f"Your current {sensation} is {intensity} ({value:.2f} on a scale from zero to one). How strong does it feel to you?",
        ),
    ]
    open_question = control.get("focus_open_question")
    if open_question:
        facts = {
            "current_feeling": intensity + " " + sensation,
            "activity_I_am_considering": control.get("feeling_plan"),
        }
        prompt = [
            dict(
                role="system",
                content="A friend asks what you're in the mood for. Speak directly to them about what you feel like doing, in one informal sentence. Your current experience is "
                + json.dumps(facts, ensure_ascii=False),
            ),
            dict(
                role="user",
                content=open_question
                if isinstance(open_question, str)
                else "What are you in the mood for?",
            ),
        ]
    settings = {
        **control,
        "compact_native": False,
        "recent": [],
        "allow_repeat": True,
        "waiting_speakers": False,
        "use_checkpoint_memory": False,
        "seed": control["seed"],
        "temperature": 0.34,
    }
    for key in (
        "observation_reference_messages",
        "observation_reference",
        "observation_choices",
    ):
        settings.pop(key, None)
    try:
        words = "".join(generated_speech(stream, prompt, min(budget, 38), settings))
    except (ValueError, OSError, RuntimeError):
        return ""
    # The second sentence can name the sensation after a first sentence introduces it.
    sentence = words.strip()
    if (
        open_question
        and control.get("feeling_plan")
        and re.search(r"\b(?:I|I'd|I'm|my)\b", sentence, re.I)
    ):
        from embodied_evidence import entailment_pair

        if (
            entailment_pair(
                sentence,
                "I want to " + control["feeling_plan"].rstrip(".").lower() + ".",
            )
            > 0.70
        ):
            return sentence
    # A private sensation can supplement a settled answer without negotiating it again.
    if not re.search(r"\b(I|my|me)\b", sentence, re.I) or re.search(
        r"\b(you|your|we|let['’]s|yes|nope)\b", sentence, re.I
    ):
        return ""
    return (
        sentence
        if expresses_sensation(
            sentence, drive, value, isolated=bool(control.get("focus_body_question"))
        )
        else ""
    )


def copy_profile_name(sentence, value, other=""):
    """Copy the verified spelling into the model's sentence when it produced a single recognizable name."""
    exact = re.compile(r"(?<!\w)" + re.escape(value) + r"(?!\w)", re.I)
    if exact.search(sentence):
        return exact.sub(lambda _: value, sentence), "model"
    words = list(re.finditer(r"[\w]+", sentence))
    key = value.casefold()
    matches = []
    for i, word in enumerate(words):
        token = word.group().casefold()
        if (
            len(key) >= 6
            and token != other.casefold()
            and token[:2] == key[:2]
            and token[-1:] == key[-1:]
            and abs(len(token) - len(key)) <= 2
            and SequenceMatcher(None, token, key, autojunk=False).ratio() >= 0.8
        ):
            matches.append(word.span())
        if (
            i + 1 < len(words)
            and sentence[word.end() : words[i + 1].start()].strip(" -") == ""
        ):
            if token + words[i + 1].group().casefold() == key:
                matches.append((word.start(), words[i + 1].end()))
    if len(matches) == 1:
        start, end = matches[0]
        return sentence[:start] + value + sentence[end:], "verified spelling"
    return "", None


def describe_fixation(stream, messages, budget, control, observation, on_preview=None):
    """Publish only a visual identification grounded in the resident's recorded fixation."""
    from embodied_policy import entity_words, materials

    label = observation["block"].replace("_", " ")
    settings = {**control, "recent": [], "allow_repeat": True}
    pieces = stream(messages, min(budget, 32), social=settings)
    try:
        draft = "".join(spoken_pieces(iter(pieces))).strip().strip('"')
    finally:
        if hasattr(pieces, "close"):
            pieces.close()
    # Resolve the model's optional object reference using exactly the same frame that caused the turn.
    try:
        catalog = materials()
    except FileNotFoundError:
        catalog = {}

    def terms(value):
        return {w.removesuffix("s") for w in entity_words(value)}

    observed = terms(label)
    required = observed - {"block", "of"} or observed
    answer = ""
    rendering = "verified visual label"
    for part in re.split(r"(?<=[.!?])\s+", draft):
        sentence, slots = re.subn(r"\bSEEN_OBJECT\b", lambda _: label, part, flags=re.I)
        tokens = entity_words(sentence)
        if not required <= terms(sentence) or sentence.endswith(("?", ",", "-")):
            continue
        if re.search(
            r"\b(?:not|never|maybe|possibly|instead|or|perhaps|might|can't|cannot|isn't|isn’t)\b",
            sentence,
            re.I,
        ):
            continue
        phrases = (
            " ".join(tokens[start:end])
            for start in range(len(tokens))
            for end in range(start + 1, min(len(tokens), start + 5) + 1)
        )
        mentioned = {catalog[phrase] for phrase in phrases if phrase in catalog}
        if all(terms(material) <= observed for material in mentioned):
            answer = sentence.strip()
            if not slots:
                rendering = "model"
            elif tokens != entity_words(label):
                rendering = "resolved visual reference"
            break
    if rendering == "verified visual label":
        answer = label[0].upper() + label[1:] + "."
    control["visual_fixation"] = {**observation, "rendering": rendering}
    if on_preview:
        on_preview(answer)
    yield answer


def free_speech(
    stream, messages, budget, control, on_retry=None, on_preview=None, *, choose=None
):
    if remembered := control.get("heard_speech"):
        from cardinal_spoken_memory import recall_speech

        answer = recall_speech(
            stream,
            messages[-1]["content"],
            budget,
            control,
            remembered,
            generated_speech,
        )
        if on_preview:
            on_preview(answer)
        yield answer
        return
    if (activity := control.get("resident_activity")) and not any(
        control.get(k)
        for k in ("focus_alignment", "focus_expression", "addressed_subject", "choice")
    ):
        control["recall_rendering"] = "chosen activity"
        if on_preview:
            on_preview(activity)
        yield activity
        return
    if fact := control.get("recalled_fact"):
        from cardinal_conversation_memory import fact_words

        answer = fact_words(fact)
        control["recall_rendering"] = "quoted source"
        if on_preview:
            on_preview(answer)
        yield answer
        return
    if value := control.get("recalled_name"):
        from cardinal_conversation_memory import extra_question

        if not extra_question(messages[-1]["content"]):
            # A pure name lookup is a literal from this speaker's own recorded words.
            control["recall_rendering"] = "quoted source"
            if on_preview:
                on_preview(value)
            yield value
            return
        control["observed_names"] = [
            value,
            *[n for n in control.get("observed_names", []) if n != value],
        ][:8]
        fact = (
            "The speaker's recorded name for it is "
            + json.dumps(value, ensure_ascii=False)
            + "."
        )
        prior = messages[0]["content"] + "\n" if messages[0]["role"] == "system" else ""
        messages = [
            dict(role="system", content=prior + fact),
            *messages[int(bool(prior)) :],
        ]
        control["recall_rendering"] = "grounded generation"
    if field := control.get("verified_profile_field"):
        # Ground proper names in the account read back after login. The model supplies the wording.
        question = messages[-1]
        owner = (
            "your account"
            if field["owner"] == "resident"
            else "the other player's account"
        )
        direction = (
            "You're speaking to a fellow player. Give the value from your current player profile in a short, natural reply."
            if field["owner"] == "resident"
            else "You're speaking to a fellow player. Give the value from their current player profile in a short, natural reply."
        )
        baseline = [dict(role="system", content=direction), question]
        options = {
            **control,
            "compact_native": False,
            "use_checkpoint_memory": False,
            "recent": [],
            "allow_repeat": True,
            "temperature": 0.20,
            "observation_reference_messages": baseline,
        }
        fact = (
            direction
            + " The verified "
            + field["field"]
            + " on "
            + owner
            + " is "
            + field["value"]
            + "."
        )
        prompt = [dict(role="system", content=fact), question]
        candidate = "".join(
            generated_speech(stream, prompt, min(budget, 32), options)
        ).strip()
        answer, rendering = copy_profile_name(
            candidate, field["value"], field.get("other_value", "")
        )
        if answer:
            control["profile_grounding"] = rendering
            if on_preview:
                on_preview(answer)
            yield answer
            return
        if on_retry:
            on_retry(1)
        # If the decoder struggles to copy an unusual proper noun, let it refer to a slot.
        # Only the reference is resolved against the login record; all surrounding words are generated.
        reference = "PROFILE_NAME"
        prompt = [
            dict(
                role="system",
                content="The requested field in "
                + owner
                + " is called PROFILE_NAME here. "
                "Use PROFILE_NAME as a placeholder when speaking about this field.",
            ),
            question,
        ]
        options.pop("observation_reference_messages", None)
        draft = "".join(
            generated_speech(stream, prompt, min(budget, 32), options)
        ).strip()
        answer, used = re.subn(
            r"\bPROFILE_NAME\b", lambda _: field["value"], draft, flags=re.I
        )
        control["profile_grounding"] = (
            "model with profile slot" if used else "verified field"
        )
        if not used:
            answer = field["value"]
        if on_preview:
            on_preview(answer)
        yield answer
        return
    if control.get("choice") and choose is not None:
        from cardinal_preferences import choice_speech

        previewed = None

        def preview(words):
            nonlocal previewed
            if on_preview and previewed != words:
                on_preview(words)
            previewed = words

        answer = choice_speech(
            stream, choose, budget, control, generated_speech, preview
        )
        preview(answer)
        yield answer
        return
    if control.get("addressed_subject"):
        from cardinal_planned_speech import (
            names_subject,
            recalled_subject,
            reports_privacy,
            topic_speech,
        )

        if decision := control.get("private_wording_decision"):
            topic = control["addressed_subject"][1]
            turns = [
                dict(
                    role="system",
                    content="You decided to keep a question to yourself. Acknowledge that decision briefly to the person asking. Use your own words.",
                ),
                dict(role="user", content=messages[-1]["content"]),
            ]
            settings = {
                **control,
                "use_checkpoint_memory": False,
                "compact_native": False,
                "recent": [],
                "allow_repeat": True,
                "temperature": 0.3,
            }
            for key in (
                "addressed_subject",
                "private_wording_decision",
                "topic_feedback",
            ):
                settings.pop(key, None)
            try:
                draft = "".join(stream(turns, min(budget, 24), social=settings)).strip()
            except (OSError, RuntimeError, ValueError):
                draft = ""
            natural = bool(
                draft
                and len(draft) <= 180
                and reports_privacy(draft)
                and not names_subject(topic, draft)
                and not draft.endswith("?")
            )
            words = draft if natural else decision.capitalize() + "."
            control["topic_feedback"] = dict(
                topic=topic,
                topic_named=False,
                outcome="recalled private decision",
                speech_act="discussion",
                wording="model sentence" if natural else "recorded model choice",
            )
            if on_preview:
                on_preview(words)
            yield words
            return
        if previously_said := control.get("delivered_question"):
            control["topic_feedback"] = dict(
                topic=control["addressed_subject"][1],
                topic_named=True,
                outcome="recalled delivered question",
                speech_act="discussion",
            )
            if on_preview:
                on_preview(previously_said)
            yield previously_said
            return
        if control.get("recall_intention") and (
            topic := recalled_subject(control["addressed_subject"])
        ):
            control["topic_feedback"] = dict(
                topic=control["addressed_subject"][1],
                topic_named=True,
                outcome="recalled intended subject",
                speech_act="discussion",
            )
            if on_preview:
                on_preview(topic)
            yield topic
            return

        def formulate(turns, attempt):
            settings = {
                k: v
                for k, v in control.items()
                if k not in {"addressed_subject", "topic_feedback"}
            }
            settings.update(
                use_checkpoint_memory=False,
                compact_native=False,
                recent=[],
                allow_repeat=True,
                temperature=0.4,
                seed=(control["seed"] + attempt) % (2**32),
            )
            return "".join(stream(turns, min(budget, 48), social=settings)).strip()

        words = topic_speech(
            control["addressed_subject"],
            listener=control["subject_listener"],
            reporting=True,
            generate=formulate,
            feedback=control.setdefault("topic_feedback", {}),
        )
        if words:
            if on_preview:
                on_preview(words)
            yield words
            return
    if control.get("personal_attraction_report") is not None and not control.get(
        "quote_text"
    ):
        answer = personal_feeling_sentence(
            stream, messages[-1]["content"], control, budget
        )
        if answer:
            if on_preview:
                on_preview(answer)
            yield answer
            return
    if literal := control.get("quote_text"):
        prompt = [
            dict(
                role="system",
                content="Give just the words inside the supplied quotation. Preserve its wording and punctuation.",
            ),
            dict(role="user", content=json.dumps(literal, ensure_ascii=False)),
        ]
        for attempt in range(2):
            settings = {
                **control,
                "seed": (control["seed"] + attempt) % (2**32),
                "temperature": 0.1,
                "recent": [],
                "allow_repeat": True,
                "compact_native": False,
            }
            generated = "".join(stream(prompt, budget, social=settings)).strip()
            if generated == literal or generated in (
                '"' + literal + '"',
                "“" + literal + "”",
            ):
                if on_preview:
                    on_preview(literal)
                yield literal
                return
    if fact := control.get("item_label_fact"):
        from embodied_objects import normalize

        # A printed field is a primary source. Only publish prose that includes
        # its value; track literal quotations separately from generated speech.
        instructions = "Answer the visitor's question about the item you have just examined. Use the recorded detail in one short sentence."
        question = messages[-1]
        prompt = [
            dict(
                role="system",
                content=instructions
                + " The item label reads: "
                + json.dumps(fact, ensure_ascii=False),
            ),
            question,
        ]
        settings = {
            **control,
            "compact_native": False,
            "use_checkpoint_memory": False,
            "allow_repeat": True,
            "recent": [],
            "temperature": 0.20,
            "observation_reference_messages": [
                dict(role="system", content=instructions),
                question,
            ],
        }
        answer = "".join(
            generated_speech(stream, prompt, min(budget, 32), settings)
        ).strip()
        if " " + normalize(fact["value"]) + " " not in " " + normalize(answer) + " ":
            answer = fact["value"]
            control["quoted_item_field"] = fact["field"]
        if on_preview:
            on_preview(answer)
        yield answer
        return
    anchors = control.get("focus_alignment")
    if not anchors:
        yield from generated_speech(
            stream, messages, budget, control, on_retry, on_preview
        )
        return
    # Use the same local encoder for every model. Score the topic, independently of agreement.
    import torch.nn.functional as F
    from embodied_policy import vector

    query = messages[-1]["content"]
    reflective = private_attention(query) == "thought"
    reference = torch.stack(
        [
            F.normalize(vector(s), dim=0)
            for s in (anchors if reflective else [query, *anchors])
        ]
    )

    def relevance(words):
        similarities = reference @ F.normalize(vector(words), dim=0)
        if reflective:
            return float(similarities.max())
        return float(0.8 * similarities[0] + 0.2 * similarities[1:].max())

    expression = control.get("focus_expression")
    one_word = bool(re.search(r"\b(?:just|only) (?:yes or no|one word)\b", query, re.I))
    body_question = bool(
        expression and control.get("focus_body_question") and not one_word
    )
    if body_question or (
        expression and control.get("focus_open_question") and not one_word
    ):
        report = felt_state_sentence(stream, *expression, control, budget)
        quantity = re.match(
            r"^\s*how\s+(?!long\b|often\b|many\b|soon\b)(?:(?:much|strong(?:ly)?|intense(?:ly)?|bad(?:ly)?|severe(?:ly)?)\b|(?:[\w-]+\s+){1,3}are you\b)",
            query,
            re.I,
        )
        if not report and body_question and quantity:
            drive, value = expression
            score_out_of_ten = round(max(0.0, min(1.0, value)) * 10)
            report = f"{score_out_of_ten}/10."
            control["reported_measurement"] = dict(drive=drive, value=value, scale=10)
        if report:
            control.update(focus_elaborated=True, focus_redrafted=False)
            if on_preview:
                on_preview(report)
            yield report
            return
    original = "".join(generated_speech(stream, messages, budget, control, on_retry))
    score = relevance(original)
    control["focus_redrafted"] = False
    polar = re.match(r"^(yes|no|yeah|nope)\b", original, re.I) and re.match(
        r"^(do|does|are|is|would|could|can|did|have|will)\b", query.strip(), re.I
    )
    bare = re.fullmatch(r"(?:yes|no|yeah|nope)[.!?]*", original.strip(), re.I)
    if (
        expression
        and not body_question
        and not one_word
        and (bare or not expresses_sensation(original, *expression))
    ):
        open_feeling = control.get("focus_open_question")
        if on_preview and not open_feeling:
            on_preview(original)
        drive, value = control["focus_expression"]
        extra = felt_state_sentence(stream, drive, value, control, budget)
        if extra:
            original = (
                extra
                if open_feeling
                else original.rstrip()
                + (" " if original.rstrip().endswith((".", "!", "?")) else ". ")
                + extra
            )
            control["focus_elaborated"] = True
    elif not polar and score < (0.22 if reflective else 0.17):
        note = (
            "\nYour current focus and chosen intention are "
            + json.dumps(anchors, ensure_ascii=False)
            + ". Put your preference into your own words and address the visitor's question. Speak about imagined events as possibilities."
        )
        prompt = [
            {**messages[0], "content": messages[0]["content"] + note},
            *messages[1:],
        ]
        retry = {
            **control,
            "seed": (control["seed"] + 8191) % (2**32),
            "compact_native": False,
            "temperature": 0.58,
        }
        try:
            alternative = "".join(
                generated_speech(stream, prompt, budget, retry, on_retry)
            )
        except (ValueError, OSError, RuntimeError):
            alternative = ""
        if alternative and relevance(alternative) > score:
            original = alternative
            control["focus_redrafted"] = True
    if on_preview:
        on_preview(original)
    yield original


def generated_speech(stream, messages, budget, control, on_retry=None, on_preview=None):
    """Stream the model's spoken words and retry accidental repeats without steering content."""
    rejected = []
    query = messages[-1]["content"] if messages else ""
    rejected_role = False
    known = [
        " ".join(s.casefold().split())
        for answer in control["recent"]
        for s in re.split(r"(?<=[.!?])\s+", answer)
    ]
    for attempt in range(3):
        settings = {
            **control,
            "recent": (control["recent"] + rejected)[-5:],
            "seed": (control["seed"] + 7919 * attempt) % (2**32),
        }
        prompt = messages
        if (attempt == 2 or rejected_role) and control.get("player_body") and messages:
            prefix = (
                messages[0]["content"] + "\n" if messages[0]["role"] == "system" else ""
            )
            identity = (
                ("Your name here is " + control["resident_name"] + ". ")
                if control.get("resident_name")
                else ""
            )
            prompt = [
                dict(
                    role="system",
                    content=prefix
                    + identity
                    + "Give the person your spoken answer directly, using a fresh sentence.",
                ),
                *(messages[1:] if prefix else messages),
            ]
            settings.update(
                compact_native=False,
                temperature=max(0.55, settings.get("temperature", 0.0)),
            )
        pieces = stream(prompt, budget, social=settings)
        pending = ""
        published = []
        lead = ""
        retry = False

        def preview():
            if not on_preview:
                return
            partial = pending.strip()
            words = partial.casefold().split()
            if len(words) < 2:
                # A tokenizer may split an ordinary word or contraction. Only
                # show that first word after a following delimiter confirms it.
                if not control.get("conversation_draft") or not re.match(
                    r"^\s*[\w]+(?:['’]\w+)*[\s,.!?]", pending
                ):
                    return
            if words and words[-1] in ("a", "the", "to", "from"):
                partial = partial.rsplit(None, 1)[0] if len(words) > 1 else ""
                words = partial.casefold().split()
            if not words:
                return
            text = " ".join(words)
            if not control["allow_repeat"] and any(
                p.startswith(text) or text.startswith(p) for p in known if p
            ):
                return
            if not unacceptable(pending):
                on_preview(
                    " ".join(part for part in [*published, lead, partial] if part)
                )

        def unacceptable(sentence):
            nonlocal rejected_role
            if control.get("player_body") and irrelevant_interface_claim(
                sentence, query
            ):
                rejected_role = True
                return True
            return not control["allow_repeat"] and repeated_answer(
                sentence, control["recent"] + published
            )

        try:
            for piece in (
                spoken_pieces(iter(pieces), control.get("roleplay_emotes", False))
                if control.get("player_body")
                else pieces
            ):
                pending += piece
                while match := re.search(r"""[.!?](?:["'’”])?(?=\s|$)""", pending):
                    end = match.end()
                    sentence = pending[:end].strip()
                    pending = pending[end:]
                    if control.get("player_body") and not control["allow_repeat"]:
                        sentence = completed_restatement(sentence)
                    if unacceptable(sentence):
                        if published:
                            return
                        if lead:
                            yield lead
                            return
                        rejected.append(sentence)
                        # A repeated lead-in can be followed by a useful answer in the same stream.
                        continue
                    if (
                        not published
                        and not lead
                        and len(sentence.split()) <= 3
                        and not control.get("stream_short_sentences")
                    ):
                        if on_preview:
                            on_preview(sentence)
                        lead = sentence
                        continue
                    if lead:
                        sentence = lead + " " + sentence
                        lead = ""
                    yield (" " if published else "") + sentence
                    published.append(sentence)
                    if len(published) >= (1 if control.get("waiting_speakers") else 2):
                        return
                if retry:
                    break
                preview()
            if published:
                return
            if lead and not retry:
                yield lead
                return
            remainder = pending.strip()
            if not retry and remainder and not unacceptable(remainder):
                yield remainder
                return
        finally:
            if hasattr(pieces, "close"):
                pieces.close()
        if pending.strip():
            rejected.append(pending.strip())
        if on_preview:
            on_preview("")
        if on_retry:
            on_retry(attempt + 1)
    raise ValueError("Three generated turns failed the conversation checks")


def scene_observations(frame, speaker):
    """Serializable body and vision observations shared by every dialogue turn."""
    record = {
        k: frame[k]
        for k in (
            "underfoot",
            "ahead",
            "surroundings",
            "sheltered",
            "precipitation",
            "health",
            "food",
        )
        if k in frame
    }
    eye = (frame.get("neuro", {}).get("open_imagination") or {}).get(
        "resident_eye"
    ) or {}
    if eye.get("interpretation"):
        record["visual_impression"] = eye["interpretation"]["description"]
    neuro = frame.get("neuro", {})
    legs = neuro.get("legs", {})
    skin = neuro.get("skin", {})
    if legs:
        record["feet"] = {
            k: legs[k]
            for k in (
                "posture",
                "grounded",
                "left_support",
                "right_support",
                "effort",
                "landing",
            )
            if k in legs
        }
    if skin:
        record["skin"] = {k: skin[k] for k in ("cold", "wet", "contact") if k in skin}
    if frame.get("sound"):
        record["last_sound"] = {k: frame["sound"].get(k) for k in ("kind", "direction")}
    if "mara" in frame:
        record["Mara_visible"] = frame["mara"]
    if "objects" in frame:
        record["visible_objects"] = [
            {k: o[k] for k in ("kind", "bites", "support") if k in o}
            for o in frame["objects"][:3]
        ]
    drops = frame.get("player_action", {}).get("ground_items", [])
    if drops:
        record["items_on_ground_nearby"] = [
            {"name": i["name"], "amount": i["amount"]}
            for i in drops[:4]
            if "amount" in i
        ]
    if "avatars" in frame:
        people = []
        for i, a in enumerate(frame["avatars"][:4]):
            if a.get("detail") == "silhouette":
                people.append({"detail": "silhouette"})
                continue
            person = {k: a[k] for k in ("name", "gear", "skin", "distance") if k in a}
            person["is_listener"] = (
                str(person.get("name", "")).casefold() == str(speaker).casefold()
            )
            recognition = frame.get("recognition", [])
            if i < len(recognition):
                person.update(
                    {
                        k: recognition[i][k]
                        for k in ("appearance_match", "changes")
                        if k in recognition[i]
                    }
                )
            people.append(person)
        record["in_sight"] = people
    return record


@lru_cache(maxsize=512)
def private_attention(line):
    """Select the type of private observation the speaker is asking about."""
    from embodied_policy import vector
    from torch.nn.functional import cosine_similarity

    query = vector(line)
    descriptions = {
        "picture": (
            "What are you picturing? What does that imagined scene look like?",
            "Describe your daydream to me.",
            "Show or describe the image you are visualizing.",
        ),
        "thought": (
            "Can you tell me about your thoughts and what you are considering?",
            "What is going through your head?",
            "What do you think? Do you have ideas of your own?",
            "Suppose you had time to daydream later. What might you like to imagine?",
        ),
        "other": (
            "What is she thinking? What is going through his mind?",
            "I had a dream.",
            "What was my idea? What did I say earlier?",
            "What do you see here?",
            "What do you think of the person or thing we are discussing?",
        ),
    }
    scores = {
        kind: max(
            float(cosine_similarity(query, vector(text), dim=0)) for text in phrases
        )
        for kind, phrases in descriptions.items()
    }
    best = max(scores, key=scores.get)
    return best if best != "other" and scores[best] >= 0.35 else None


def speech_context(
    resident,
    frame,
    line,
    speaker,
    measure,
    *,
    evidence=None,
    name="Cardinal",
    context_limit=1024,
    picture_at_contact=None,
    preference_turn=False,
    fixation_turn=False,
    scoped_history=None,
    chat_scope=None,
):
    """Build model inputs from observations. All public wording is generated."""
    from cardinal_regulation import body_observation
    from embodied_policy import context_independence

    history = exchanges(resident, speaker, chat_scope=chat_scope)
    recent = [answer for _, answer in history[-5:]]
    counts = Counter(" ".join(a.casefold().split()) for _, a in history)
    player = frame.get("body_type") == "player"
    seed = int.from_bytes(
        hashlib.blake2s(
            repr((speaker, line, history, len(resident.dialogue))).encode(),
            digest_size=4,
        ).digest(),
        "big",
    )
    settings = dict(
        affect=resident.brain.affect.level.tolist(),
        recent=recent,
        allow_repeat=allows_repetition(line),
        resident_name=name,
        casual=True,
        player_body=player,
        seed=seed,
        conversation_draft=player and not evidence and not preference_turn,
    )
    if preference_turn or fixation_turn:
        return [dict(role="user", content=line)], settings
    if scoped_history and not evidence:
        from cardinal_conversation_memory import (
            recalled_name,
            recalled_fact,
            extra_question,
        )

        if not extra_question(line):
            if value := recalled_name(line, scoped_history):
                settings["recalled_name"] = value
            elif value := recalled_fact(line, scoped_history):
                settings["recalled_fact"] = value
            if value:
                return [dict(role="user", content=line)], settings
    location = frame.get("place", "courtyard")
    text = (
        f"You are {name} in the {location}. {speaker} is nearby. Answer what the speaker just said in your own words. "
        "The observations below are available when relevant."
    )
    if player:
        text = (
            f"{speaker} is speaking to {name} in {location}. "
            "Answer the speaker in your own words. The observations below describe this moment."
        )
    neuro = frame.get("neuro", {})
    control = neuro.get("regulation")
    text += "\n" + (
        body_observation(control)
        if control
        else "Body readings "
        + json.dumps(
            {
                "affect": resident.brain.affect.summary(),
                "injury": resident.brain.injury.summary(),
            }
        )
    )
    body_record = ""
    if evidence:
        from embodied_evidence import measurement_summary

        body_record = (
            "\nLatest body evidence "
            + json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
            + "\n"
            + measurement_summary(evidence)
        )
    history_msgs = []

    def messages():
        return [
            {"role": "system", "content": text + body_record},
            *history_msgs,
            {"role": "user", "content": line},
        ]

    def include(label, facts):
        nonlocal text
        if facts is None:
            return
        saved = text
        text += (
            "\n"
            + label
            + " "
            + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
        )
        if measure(messages()) > context_limit - 104:
            text = saved

    memories = resident.recall(line, relevant_only=True)
    binding = remembered_name(resident, speaker, line)
    if binding:
        include("Name previously given by this speaker", binding)
    thought = neuro.get("imagination", {}).get("food")
    foreground = False
    desired = None
    if thought and (
        not evidence
        or "food_level" in evidence
        or evidence.get("operation") == "hunger"
    ):
        from cardinal_imagination import food_possibility, food_thought_relevance

        if food_thought_relevance(line) and not general_feeling_question(line):
            prior = text
            possibility = food_possibility(thought)
            desired = possibility["desired_food"]
            include("Food you currently want to eat", possibility["desired_food"])
            if possibility["desired_food"]:
                include(
                    "Appearance you are picturing and expected relief",
                    {
                        "colours": possibility["pictured_colours"],
                        "hunger_points": possibility["expected_hunger_points_restored"],
                    },
                )
            foreground = text != prior
    picture = None
    visual = (
        neuro.get("visual_imagination", {})
        if picture_at_contact is None
        else picture_at_contact
    )
    if (
        visual.get("decoded_subject")
        and visual.get("origin") != "predicted activity preference"
        and not foreground
    ):
        from cardinal_visual_imagination import asks_about_imagery

        if asks_about_imagery(line) and private_attention(line) == "picture":
            prior = text
            picture = {
                "subject": visual["decoded_subject"],
                "scene": visual["description"],
                "source": visual.get("origin"),
                "tick": visual.get("tick"),
            }
            include("Your current mental image", picture)
            foreground = text != prior
    scene = scene_observations(frame, speaker)
    # Append in independent groups so a large outfit cannot evict a verified action or the question.
    groups = [
        (field, scene.pop(field, None))
        for field in (
            "visible_objects",
            "in_sight",
            "feet",
            "skin",
            "last_sound",
            "surroundings",
        )
    ]
    groups.extend((("Local scene", scene), ("Relevant memories", memories[:2])))
    # Measure the assembled observations once whenever they fit. Tight windows
    # use the original per-group admission order and exact token budget.
    prior = text
    text += "".join(
        "\n"
        + label
        + " "
        + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
        for label, facts in groups
        if facts is not None
    )
    if measure(messages()) > context_limit - 104:
        text = prior
        for label, facts in groups:
            include(label, facts)
    for question, answer in history[-3:]:
        if counts[" ".join(answer.casefold().split())] > 1:
            continue
        history_msgs.extend(
            (
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            )
        )
    while history_msgs and measure(messages()) > context_limit - 104:
        del history_msgs[:2]
    settings["compact_native"] = (
        not foreground
        and not evidence
        and not line.startswith('{"world_event"')
        and context_independence(line) >= 0.88
    )
    if desired:
        settings["attended_food"] = desired
    if picture:
        settings["attended_picture"] = picture
    return messages(), settings


def focus_conversation(messages, controls, focus):
    """Attach the same recorded episode to each speaking path, including embodied actions."""
    if not focus:
        return messages
    controls.update(compact_native=False, focus_episode=focus["episode"])
    inputs = ["thought"]
    topic = json.dumps(focus["thought"], ensure_ascii=False)
    note = "You have the following imagined scene in mind: " + topic + "."
    if needs := focus.get("drives"):
        inputs.append("bodily drives")
        note += (
            " Your bodily drives at this moment, from 0 (absent) to 1 (strong): "
            + json.dumps(needs, separators=(",", ":"))
            + "."
        )
    if focus.get("drink"):
        note += " You just had a confirmed drink and your thirst eased."
    if focus.get("image"):
        inputs.append("image")
        subjects = focus.get("visual_subjects") or []
        note += (
            " Your imagined picture brings to mind "
            + (", ".join(subjects) if subjects else focus["image"])
            + "."
        )
    if focus.get("plan"):
        inputs.append("chosen activity")
        note += (
            " Your chosen next activity is "
            + json.dumps(focus["plan"], ensure_ascii=False)
            + ". It is an intention."
        )
    if bond := controls.get("adult_social_motivation"):
        inputs.append("relationship")
        note += f" Around the person speaking, your openness is {bond['social_openness']:.2f} and attraction to this individual is {bond['physical_attraction']:.2f} on the same scale."
    note += " Answer the speaker's latest question first. Draw on this private state when it helps you answer."
    controls["focus_inputs"] = inputs
    if controls.get("choice"):
        # The drive remains context for choosing. It cannot substitute a body report for the speaker's question.
        background = {"thought": focus["thought"][:140], "drives": needs or {}}
        if focus.get("image"):
            background["imagined"] = (focus.get("visual_subjects") or [focus["image"]])[
                :2
            ]
        if focus.get("plan"):
            background["intention"] = focus["plan"][:120]
        if bond:
            background["attraction_to_speaker"] = round(bond["physical_attraction"], 2)
        controls["choice_background"] = json.dumps(
            background, ensure_ascii=False, separators=(",", ":")
        )
        return messages
    if messages and messages[-1]["role"] == "user":
        from embodied_policy import vector
        from torch.nn.functional import cosine_similarity

        question = messages[-1]["content"]
        related = max(
            float(cosine_similarity(vector(question), vector(anchor), dim=0))
            for anchor in (
                focus["thought"],
                "What are you thinking about and what would you like to do?",
                "What kind of closeness feels right to you?",
            )
        )
        if needs and controls.get("personal_attraction_report") is None:
            probe = question
            from embodied_policy import context_independence

            if len(messages) > 2 and context_independence(question) < 0.2:
                previous = next(
                    (
                        turn["content"]
                        for turn in reversed(messages[:-1])
                        if turn["role"] == "user"
                    ),
                    "",
                )
                if previous:
                    probe = previous + " " + question
            scores = {
                k: max(
                    float(cosine_similarity(vector(probe), vector(s), dim=0))
                    for s in refs
                )
                for k, refs in DRIVE_QUESTIONS.items()
                if k in needs
            }
            if scores:
                from cardinal_activity import salient_need

                drive = max(scores, key=scores.get)
                dominant = salient_need(focus)
                open_score = general_feeling_question(probe)
                open_feeling = bool(dominant and open_score > scores[drive] + 0.055)
                if open_feeling:
                    drive = dominant[0]
                if open_feeling or scores[drive] >= 0.36:
                    controls["focus_expression"] = (drive, needs[drive])
                    controls["focus_open_question"] = (
                        question if open_feeling else False
                    )
                    if open_feeling:
                        controls["feeling_plan"] = focus.get("plan")
                    body_query, invitation = DRIVE_QUESTIONS[drive]
                    controls["focus_body_question"] = (
                        not open_feeling
                        and float(
                            cosine_similarity(vector(probe), vector(body_query), dim=0)
                        )
                        > float(
                            cosine_similarity(vector(probe), vector(invitation), dim=0)
                        )
                        + 0.07
                    )
                    level = (
                        "strong"
                        if needs[drive] >= 0.65
                        else "mild"
                        if needs[drive] >= 0.25
                        else "low"
                    )
                    note += f" The relevant physical feeling is {level} {drive.replace('_', ' ')}. Describe what that feels like and what you want with this person as separate parts of your answer."
        if related >= 0.33 or controls.get("focus_expression"):
            controls["focus_alignment"] = [
                value for value in (focus["thought"], focus.get("plan")) if value
            ]
    prefix = messages[0]["content"] + "\n" if messages[0]["role"] == "system" else ""
    rest = messages[1:] if prefix else messages
    return [dict(role="system", content=prefix + note), *rest]


def conversational_context(
    messages, controls, frame, speaker, name, line, relationship=None, history=None
):
    """Select short context using the visitor's meaning. Keep follow-ups paired with a real exchange."""
    from cardinal_conversation_memory import (
        select_history,
        recalled_name,
        recalled_fact,
        turn_focus,
        extra_question,
        practical_context,
    )

    if (
        controls.get("recalled_fact")
        or controls.get("recalled_name")
        and not extra_question(line)
    ):
        return [messages[-1]]
    name_in_history = recalled_name(line, history or ())
    if name_in_history:
        controls["recalled_name"] = name_in_history
        if not extra_question(line):
            return [messages[-1]]
    elif fact := recalled_fact(line, history or ()):
        controls["recalled_fact"] = fact
        return [messages[-1]]
    from embodied_policy import (
        context_independence,
        conversational_turn,
        interoceptive_probability,
        vector,
    )
    from cardinal_desire import interpersonal_subject, social_motivation
    from torch.nn.functional import cosine_similarity

    def similarity(description):
        return float(cosine_similarity(vector(line), vector(description), dim=0))

    from embodied_objects import label_fact, possessions

    source = turn_focus(line)
    objects = possessions(
        line,
        frame.get("player_action", {}),
        require_reference=source in ("suggestion", "intention"),
    )
    intimacy = max(
        similarity(description)
        for description in (
            "Do you trust me, do you like me? Are we friends? How do you feel about our relationship?",
            "I feel drawn to you. Would you like us to be closer?",
            "What is your opinion of me, are you attracted to me?",
        )
    )
    social = max(
        similarity(
            "A person is greeting me, calling my name or asking me to explain what I just said."
        ),
        intimacy,
    )
    action = similarity(
        "Why are you moving, running, swinging, attacking or doing that? What did you just do?"
    )
    sight = similarity(
        "What do you see, where are we, what clothes am I wearing, what can you feel, remember or hear?"
    )
    inward = interoceptive_probability(line) >= 0.62
    reflective = private_attention(line) == "thought"
    tissue = frame.get("neuro", {})
    dream = tissue.get("open_imagination")
    focus = held_focus(dream)
    routes = current_scene_feedback(dream).get("paths", {})
    remembered = routes.get("thought", {}).get("recalled", "")[:220]
    pictured = routes.get("image", {}).get("associations", [])[:3]
    # Topic-related ordinary conversation can retrieve either source independently.
    # The player can also ask what was on the resident's mind without naming the topic.
    active_thought = bool(
        remembered and (focus or reflective or similarity(remembered) >= 0.40)
    )
    active_image = bool(
        pictured
        and (focus or reflective or max(similarity(s) for s in pictured) >= 0.40)
    )
    subject = interpersonal_subject(line) if "voluntary_imagery" in tissue else None
    personal = (
        bool(subject)
        or inward
        or reflective
        or conversational_turn(line)
        or line.strip(" @,.!?").casefold() == name.casefold()
    )
    if source:
        controls["turn_focus"] = source
        controls["use_checkpoint_memory"] = source == "self"
        if (
            source == "intention"
            and not focus
            and not extra_question(line)
            and not re.search(r"\b(?:if|unless|why|instead|would have)\b", line, re.I)
        ):
            from cardinal_conversation_memory import shareable_plan

            if activity := shareable_plan(frame):
                controls["resident_activity"] = activity
        if source == "suggestion" and not focus:
            from cardinal_conversation_memory import suggested_openings

            openings = suggested_openings(line)
            if openings:
                controls["offered_openings"] = openings
    previous = (
        messages[1:-1]
        if history is None
        else [
            {"role": role, "content": content}
            for question, answer in select_history(line, history)
            for role, content in (("user", question), ("assistant", answer))
        ]
    )
    has_recent = bool(previous)
    if (
        previous
        and context_independence(line) > 0.20
        and max(similarity(turn["content"]) for turn in previous) < 0.22
    ):
        previous = []
    if (
        source not in ("suggestion", "intention")
        and not objects
        and not focus
        and not personal
        and sight > max(action, social)
        and sight > 0.29
    ):
        controls["compact_native"] = False
        # The scene prompt was already sized against the token limit. Restore only
        # whole exchanges that fit there and survived history/version selection.
        allowed = {
            (a["content"], b["content"]) for a, b in zip(previous[::2], previous[1::2])
        }
        scene_history = []
        supplied = messages[1:-1]
        for question, answer in zip(supplied[::2], supplied[1::2]):
            if (question["content"], answer["content"]) in allowed:
                scene_history.extend((question, answer))
        return [messages[0], *scene_history, messages[-1]]
    if (
        not source
        and not objects
        and not previous
        and not personal
        and not (active_thought or active_image)
        and controls.get("compact_native")
        and max(action, social) < 0.38
    ):
        return messages[-1:]
    controls["compact_native"] = False
    context = f"You're {name}, at home in {frame.get('place') or 'the house'}. You're talking with {speaker}. Answer their latest question directly in your own words."
    guidance = practical_context(source, frame)
    if guidance:
        context = guidance
    facts_present = bool(guidance)
    if objects:
        if fact := label_fact(line, objects):
            controls["item_label_fact"] = fact
        context += (
            " Your belongings and the things near your feet (labels are quoted observations): "
            + json.dumps(objects, ensure_ascii=False, separators=(",", ":"))
            + "."
        )
        facts_present = True
    if relationship and personal and intimacy > 0.32:
        rapport = relationship.get("rapport", 0.0)
        closeness = (
            "you feel close"
            if rapport > 0.35
            else "things are tense between you"
            if rapport < -0.35
            else "you are still getting to know each other"
        )
        context += f" Between you and {speaker}, {closeness}."
        facts_present = True
    if subject or focus:
        measured = social_motivation(tissue, relationship)
        if measured is not None:
            controls["adult_social_motivation"] = measured
            if subject == "attraction" and asks_personal_attraction(line):
                controls["personal_attraction_report"] = measured["physical_attraction"]
            relevant = (
                measured
                if focus or subject == "attraction"
                else {"social_openness": measured["social_openness"]}
            )
            if not focus:
                context += (
                    f" Your current feelings around {speaker}, on a scale from zero to one: "
                    + json.dumps(relevant, separators=(",", ":"))
                    + "."
                )
            facts_present = True
    if active_thought and not focus:
        context += (
            " A thought that came to mind was "
            + json.dumps(remembered, ensure_ascii=False)
            + "."
        )
        facts_present = True
    if active_image and not focus:
        context += " Your imagined picture brought to mind " + ", ".join(pictured) + "."
        facts_present = True
    if reflective and not focus and source != "intention":
        proposals = tissue.get("activity_proposals") or []
        if proposals and proposals[-1].get("activity"):
            context += f" When you last considered what to do, you chose this idea: {proposals[-1]['activity']}"
            facts_present = True
    sensations = dict(tissue.get("emotions", {}))
    if "nociception" in tissue.get("regulation", {}):
        sensations["pain"] = tissue["regulation"]["nociception"]
    if sensations and (
        focus
        or inward
        or reflective
        or source == "feeling"
        or (personal and intimacy > 0.32)
    ):
        ordered = sorted(sensations, key=sensations.get, reverse=True)
        present = [key for key in ordered[:2] if sensations[key] >= 0.22]
        if present:
            context += f" Right now your strongest feeling is {present[0]}."
            facts_present = True
    if action >= max(social, 0.27):
        facts = {
            k: frame[k]
            for k in ("own_movement", "recent_movement", "recent_hand_action")
            if frame.get(k)
        }
        if facts:
            context += " Your observed actions: " + json.dumps(
                facts, separators=(",", ":")
            )
            facts_present = True
    if not facts_present and not previous and not has_recent and not focus:
        controls.update(
            compact_native=source is None, temperature=0.42 if source else 0.0
        )
    else:
        controls["temperature"] = 0.43
    if (
        controls.get("conversation_draft")
        and not focus
        and not extra_question(line)
        and not re.search(
            r"\b(?:explain|describe|why|detail|story|steps|list|compare|examples|reasons|tell me about)\b",
            line,
            re.I,
        )
    ):
        controls["first_utterance"] = True
    return [dict(role="system", content=context), *previous[-4:], messages[-1]]


class SocialLogits:
    """Discourage copying model-generated spans across recent answers."""

    def __init__(self, tokenizer, control):
        self.history = []
        self.spoken_turn = bool(control.get("player_body"))
        self.ordinary_draft = bool(
            control.get("first_utterance") or control.get("conversation_draft")
        ) and not control.get("allow_repeat")
        self.observed_follow = defaultdict(set)
        offered = control.get("offered_openings", [])
        self.offered_ids = set()
        if isinstance(offered, list):
            for option in offered[:8]:
                if isinstance(option, str) and 0 < len(option) <= 100:
                    for form in (
                        option.capitalize(),
                        option,
                        " " + option.capitalize(),
                    ):
                        ids = tokenizer.encode(form)
                        if ids:
                            self.offered_ids.add(ids[0])
        labels = control.get("observed_names", [])
        if isinstance(labels, list):
            for label in labels[:8]:
                if not isinstance(label, str) or not 1 < len(label) <= 96:
                    continue
                for prefix in ("", " "):
                    seq = tokenizer.encode(prefix + label)
                    for i in range(1, len(seq)):
                        self.observed_follow[tuple(seq[:i])].add(seq[i])
        self.follow = defaultdict(set)
        self.prefix = defaultdict(set)
        recent = control.get("recent", [])
        if (
            not isinstance(recent, list)
            or len(recent) > 5
            or any(not isinstance(s, str) or len(s) > 1400 for s in recent)
        ):
            raise ValueError("Invalid recent reply window")
        if not control.get("allow_repeat"):
            for line in recent:
                seq = tokenizer.encode(line.strip())
                for i, token in enumerate(seq):
                    if 1 <= i <= 12:
                        self.prefix[tuple(seq[:i])].add(token)
                    for n in (3, 5):
                        if i >= n:
                            self.follow[tuple(seq[i - n : i])].add(token)

    def apply(self, logits, token_ids, generated):
        if generated == 0 and self.spoken_turn:
            from balanced_tokenizer import EOS

            logits[EOS] = -float("inf")
        if generated == 0 and self.offered_ids:
            # Reweight offered openings as a group. The resident's own logits set
            # their relative probabilities, including uncertainty and indifference.
            ids = sorted(self.offered_ids)
            log_odds = logits.logsumexp(0) - logits[ids].logsumexp(0)
            logits[ids] += log_odds.clamp(0, 9)
        if generated > len(self.history):
            self.history.append(int(token_ids[-1]))
        if not self.history:
            return logits
        prefix = tuple(self.history)
        scores = {}
        if self.ordinary_draft:
            # Downweight a repeated continuation while composing this turn.
            # Proper names and deliberately repeated wording remain available.
            for n, penalty in ((2, 1.1), (3, 2.8), (4, 4.0)):
                tail = prefix[-n:]
                for end in range(n, len(prefix)):
                    if prefix[end - n : end] == tail:
                        token = prefix[end]
                        scores[token] = max(penalty, scores.get(token, 0))
        if len(prefix) <= 12:
            for token in self.prefix.get(prefix, ()):
                scores[token] = min(7.0, 0.45 + len(prefix) * 0.78)
        for n, penalty in ((3, 1.9), (5, 5.0)):
            for token in self.follow.get(prefix[-n:], ()) if len(prefix) >= n else ():
                scores[token] = max(penalty, scores.get(token, 0))
        if scores:
            idx = list(scores)
            logits[idx] -= logits.new_tensor([scores[k] for k in idx])
        if self.observed_follow:
            # Support the spelling of an observed name only after the model begins it.
            for n in range(min(len(prefix), 12), 0, -1):
                matches = self.observed_follow.get(prefix[-n:])
                if matches:
                    # Mix a copy distribution with the checkpoint distribution.
                    # A rare second token of a real item name can otherwise lose even
                    # after its first token has been spoken. Unrelated sentences get no bias.
                    indices = list(matches)
                    copy_mass = logits.logsumexp(0) + math.log(3.0 / len(indices))
                    logits[indices] = torch.logaddexp(logits[indices], copy_mass)
                    break
        return logits
