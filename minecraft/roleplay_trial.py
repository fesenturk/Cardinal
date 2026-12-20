"""Exercise both roleplay dialects through the normal chat listener on isolated Paper."""

import re
from unittest.mock import patch

from check_social_initiative import read_log


def exercise(bridge, console, setup, until, log_path, record):
    start = log_path.stat().st_size
    received = []
    original = bridge.hear

    def hear(req):
        receipt = original(req)
        received.append(
            (req["text"], req["event_id"], req.get("channel"), req["recipient"])
        )
        return receipt

    def chat(words):
        offset = log_path.stat().st_size
        console("trialguestchat " + words)
        until(
            lambda: "intercepted=true input=" + words in read_log(log_path, offset), 8
        )

    def delivered(question, channel=None):
        turn, recipient = until(
            lambda: next(
                (
                    (event, recipient)
                    for text, event, room, recipient in received
                    if text == question and room == channel
                ),
                None,
            ),
            25,
        )
        until(
            lambda: "Chat reply id=" + turn + " seq=" in read_log(log_path, start), 150
        )
        if channel == "whisper":
            assert (
                f"Private reply delivered turn={turn} recipient={recipient}"
                in read_log(log_path, start)
            )
        event = until(
            lambda: next(
                (
                    e
                    for e in bridge.snapshot()["events"]
                    if e.get("turn_id") == turn and e.get("text")
                ),
                None,
            )
        )
        assert event.get("speech_source") == "checkpoint", event.get("speech_source")
        return dict(
            turn=turn,
            channel=channel or "in-character",
            question=question,
            reply=event["text"],
            speech_source=event["speech_source"],
            seconds=event.get("seconds"),
            delivered=True,
        )

    with patch.object(bridge, "hear", hear):
        try:
            setup("opportunity player")
            with bridge.condition:
                bridge.stay_until = bridge.frame["tick"] + 3600
                bridge.next_plan = float("inf")
            for profile, prefixes, question in (
                (
                    "fables",
                    (
                        "$ooc",
                        "A hidden marble in the global room.",
                        "$looc",
                        "Can we take a short break?",
                        "$ic",
                    ),
                    "Which would you bring to a dark cellar, a lantern or a spoon?",
                ),
                (
                    "lotc",
                    (
                        "#ooc A hidden button in the global room.",
                        "(( Can we pause here for a minute?",
                    ),
                    "What would you carry to keep dry in a downpour?",
                ),
            ):
                console("cardinal roleplay " + profile)
                until(
                    lambda: (
                        bridge.snapshot()["frame"].get("roleplay_profile") == profile
                    ),
                    15,
                )
                before = len(received)
                for words in prefixes:
                    chat(words)
                question_ooc = (
                    "Can we take a short break?"
                    if profile == "fables"
                    else "Can we pause here for a minute?"
                )
                record(
                    dict(
                        case=profile + " local OOC",
                        **delivered(question_ooc, "looc"),
                        pass_check=True,
                    )
                )
                console("trialguestfar")
                chat("#w A distant whisper beyond this room.")
                console("trialguestnear")
                chat("#w " + ('"' + question + '"' if profile == "lotc" else question))
                result = delivered(question)
                observed = [text for text, _, _, _ in received[before:]]
                chose = (
                    any(
                        word in result["reply"].lower() for word in ("lantern", "spoon")
                    )
                    if profile == "fables"
                    else None
                )
                passed = observed == [question_ooc, question] and chose is not False
                record(
                    dict(
                        case=profile,
                        controller_inputs=observed,
                        **result,
                        pass_check=passed,
                        answered_offered_choice=chose,
                    )
                )
                if not passed:
                    raise AssertionError(
                        "Wrong audience, duplicate delivery, or unanswered choice"
                    )
            global_line = "Cardinal, what is two plus five?"
            chat("#ooc " + global_line)
            global_answer = delivered(global_line, "ooc")
            answered_question = bool(
                re.search(r"\b(?:7|seven)\b", global_answer["reply"], re.I)
            )
            record(
                dict(
                    case="addressed global OOC",
                    **global_answer,
                    pass_check=answered_question,
                )
            )
            console("cardinal roleplay off")
            until(lambda: not bridge.snapshot()["frame"].get("roleplay_profile"), 15)
            console("trialguestfar")
            first = "Could we meet on Friday instead of tonight?"
            followup = "Which day did I just suggest?"
            chat("/msg Cardinal " + first)
            chat("/minecraft:tell Cardinal " + followup)
            invitation = delivered(first, "whisper")
            unrelated = r"\b(?:AI assistant|language model|chatbot|personal schedule|whoever you were planning to meet)\b"
            stayed_in_game = re.search(unrelated, invitation["reply"], re.I) is None
            record(
                dict(case="private message", **invitation, pass_check=stayed_in_game)
            )
            answer = delivered(followup, "whisper")
            recalled = "friday" in answer["reply"].casefold()
            record(dict(case="private follow-up", **answer, pass_check=recalled))
            if not recalled:
                raise AssertionError("Private follow-up lost the proposed day")
            if not answered_question:
                raise AssertionError(
                    "Global OOC reply did not answer the addressed question"
                )
            if not stayed_in_game:
                raise AssertionError(
                    "Reply misunderstood the invitation to meet in game"
                )
        finally:
            console("cardinal roleplay off")
            setup("opportunity clear")
