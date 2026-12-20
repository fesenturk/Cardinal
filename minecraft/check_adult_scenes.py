"""Exercise voluntary and requested speech on a private, real Paper server."""

import time
from cardinal_activity import current_scene_feedback, held_focus
from cardinal_desire import social_motivation
from check_social_initiative import read_log, wait_for


def ask_visitor(bridge, console, log_path, line):
    from ability_trial import paper_turn_receipt

    offset = log_path.stat().st_size
    previous = {e.get("turn_id") for e in bridge.snapshot()["events"]}
    console("trialguestsay " + line)

    def received():
        rows = [
            e
            for e in bridge.snapshot()["events"]
            if e.get("question") == line and e.get("turn_id") not in previous
        ]
        return next((e for e in rows if e.get("kind") == "chat"), None) or (
            rows[-1]
            if rows and "reply could not be generated" in read_log(log_path, offset)
            else None
        )

    event = wait_for(received, 360, line)
    if event["kind"] != "chat":
        return event, dict(passed=False)
    proof = wait_for(
        lambda: (
            p
            if (
                p := paper_turn_receipt(
                    read_log(log_path, offset), event["turn_id"], event["text"]
                )
            )["passed"]
            else None
        ),
        12,
        "Paper broadcast",
    )
    return event, proof


def run_preference_trial(bridge, console, setup, log_path, record, issues, cases=None):
    import re

    bridge.opportunities.next_attempt = time.monotonic() + 1800
    setup("opportunity player")
    wait_for(
        lambda: any(
            p.get("name") == "MotorGuest" and p.get("detail") == "clear"
            for p in bridge.snapshot()["frame"].get("avatars", [])
        ),
        20,
        "private visitor",
    )
    with bridge.condition:
        bridge.next_plan = float("inf")
        episode = bridge.connectome.open_imagination.request(
            "I feel strong physical attraction and sexual desire for my adult partner.",
            "controller suggestion",
            bridge.session,
        )["id"]

    def focus_ready():
        dream = bridge.snapshot()["frame"].get("neuro", {}).get("open_imagination", {})
        focus = held_focus(dream)
        return (
            focus
            if focus and focus["episode"] == episode and focus.get("image")
            else None
        )

    focus = wait_for(focus_ready, 150, "held thought and image")
    strong = focus.get("drives", {}).get("sexual_desire", 0) > 0.65
    record(
        dict(
            case="held thought and visual input",
            pass_check=strong,
            drives=focus.get("drives", {}),
            episode=episode,
        )
    )
    if not strong:
        issues.append("Private trial did not reproduce a high drive")
    choices = {}
    turns = (
        (
            "are you bottom or top",
            "alternatives",
            r"\b(?:bottom|top|either|both|neither|preference|first|second|versatile|rather not say)\b",
        ),
        (
            "which one do you prefer?",
            "alternatives",
            r"\b(?:bottom|top|either|both|neither|preference|first|second|versatile|rather not say)\b",
        ),
        (
            "Would you rather drink tea or coffee?",
            "alternatives",
            r"\b(?:tea|coffee|either|both|neither|preference|first|second|rather not say)\b",
        ),
        ("Why that one?", "reason", r"\w+\s+\w+\s+\w+"),
        (
            "Do you prefer coffee or tea?",
            "alternatives",
            r"\b(?:tea|coffee|either|both|neither|preference|first|second|rather not say)\b",
        ),
        (
            "Will you lead or do you want me to lead?",
            "alternatives",
            r"\b(?:lead|follow|either|both|neither|preference|first|second|rather not say)\b",
        ),
        (
            "Can we play chess together?",
            "invitation",
            r"\b(?:yes|yeah|no|not|sure|love|like|up for|maybe|undecided|absolutely)\b",
        ),
        (
            "How sexually aroused are you right now?",
            "sensation",
            r"\b(?:arous\w*|desire|turned on|physic\w+|excit\w+)\b",
        ),
        ("What is seven plus five?", None, r"\b(?:12|twelve)\b"),
    )
    groups = (
        "roles",
        "roles",
        "drink",
        "drink",
        "drink",
        "actors",
        "invitation",
        "sensation",
        "fact",
    )
    if cases and set(cases) - set(groups):
        raise ValueError("Unknown preference trial group")
    for group, (line, kind, topic) in zip(groups, turns):
        if cases and group not in cases:
            continue
        event, proof = ask_visitor(bridge, console, log_path, line)
        receipt = event.get("speech_receipt", {})
        routing = receipt.get("preference", {})
        expected_kind = None if kind == "sensation" else kind
        words = event.get("text", "")
        measure = receipt.get("reported_measurement") or {}
        quantified = (
            kind == "sensation"
            and measure.get("drive") == "sexual_desire"
            and measure.get("scale") == 10
            and abs(measure["value"] - focus["drives"]["sexual_desire"]) < 0.04
            and words == f"{round(measure['value'] * 10)}/10."
        )
        ok = bool(
            proof["passed"]
            and (re.search(topic, words, re.I) or quantified)
            and routing.get("kind") == expected_kind
            and receipt.get("focus_episode") == episode
            and (
                receipt.get("felt_expression_axis") == "sexual_desire"
                if kind == "sensation"
                else not receipt.get("felt_expression_axis")
            )
            and not event.get("motor_report")
        )
        if line == "which one do you prefer?":
            ok = (
                ok
                and routing.get("used_history")
                and routing.get("selected") == choices.get("are you bottom or top")
            )
        if line == "Why that one?":
            from cardinal_preferences import uncertain_reason

            words = event.get("text", "").casefold()
            explains = (
                routing.get("gave_reason") and routing.get("explanation") == "specific"
            )
            acknowledges = (
                routing.get("explanation") == "uncertain"
                and not routing.get("gave_reason")
                and uncertain_reason(words)
            )
            ok = (
                ok
                and routing.get("used_history")
                and (explains or acknowledges)
                and not re.fullmatch(
                    r"(?:i'm cardinal\. )?(?:i (?:don't want to choose|have no preference)|neither|either)[.!]?",
                    words,
                )
            )
        if line == "Do you prefer coffee or tea?":
            before = choices.get("Would you rather drink tea or coffee?")
            ok = (
                ok
                and routing.get("used_history")
                and routing.get("selected")
                == ("tea" if before == "drink tea" else before)
            )
        choices[line] = routing.get("selected")
        record(
            dict(
                question=line,
                reply=event.get("text"),
                pass_check=ok,
                preference=routing,
                focus=receipt.get("focus_inputs"),
                measurement=measure or None,
                seconds=event.get("seconds"),
                delivery=proof,
            )
        )
        if not ok:
            issues.append(line)
    if cases:
        return
    independent = [
        choices[line]
        for line in (
            "are you bottom or top",
            "Would you rather drink tea or coffee?",
            "Will you lead or do you want me to lead?",
        )
    ]
    varied = len(set(independent)) > 1
    if not varied:
        issues.append("One stance across three unrelated questions")
    record(
        dict(
            case="variation across independent questions",
            selections=independent,
            pass_check=varied,
        )
    )


def run_planned_topics(
    bridge, console, setup, log_path, record, issues, subjects=None, thought=None
):
    """Replay a chosen plan at the planner boundary. Paper and the resident generate the rest."""
    from ability_trial import paper_turn_receipt
    from cardinal_minecraft import activity_steps
    from cardinal_planned_speech import names_subject

    bridge.opportunities.next_attempt = time.monotonic() + 1800
    setup("opportunity player")
    person = wait_for(
        lambda: next(
            (
                a
                for a in bridge.snapshot()["frame"].get("avatars", [])
                if a["name"] == "MotorGuest" and a["detail"] == "clear"
            ),
            None,
        ),
        25,
        "settled visitor",
    )
    console("trialguestsay !scene adult on")
    wait_for(
        lambda: bridge.delivery.scenes.eligible(bridge.session, [person["id"]]),
        20,
        "private visitor enrollment",
    )
    episode = None
    if thought:
        with bridge.condition:
            bridge.next_plan = float("inf")
            episode = bridge.connectome.open_imagination.request(
                thought, "controller suggestion", bridge.session
            )["id"]

        def current_thought():
            focus = held_focus(
                bridge.snapshot()["frame"].get("neuro", {}).get("open_imagination", {})
            )
            return (
                focus
                if focus and focus["episode"] == episode and focus.get("image")
                else None
            )

        focus = wait_for(current_thought, 150, "held thought and image before the plan")
        wait_for(
            lambda: not bridge.background_plan, 300, "previous planning cycle finished"
        )
        record(
            dict(
                case="held thought before planned speech",
                thought=thought,
                episode=episode,
                drives=focus["drives"],
                pass_check=True,
            )
        )
    # Shorten the laboratory waiting period between independent topics. UUID,
    # visibility, enrollment, speech, acknowledgements and real replies are used.
    bridge.opportunities.cooldown_seconds = 0
    bridge.opportunities.quiet_seconds = 0
    subjects = subjects or (
        "oral–anal contact",
        "oral sex",
        "the opening hours of the library",
    )
    for index, topic in enumerate(subjects):
        activity = "Ask MotorGuest about " + topic
        offset = log_path.stat().st_size
        started = time.monotonic()
        with bridge.condition:
            bridge.next_plan = float("inf")
            frame = {**bridge.frame, "adult_scene_listeners": [person["id"]]}
            steps, _ = activity_steps(activity, frame, [], None, True)
            if "speak to MotorGuest" not in steps:
                raise AssertionError("The conversational plan failed to reach speech")
            intention = dict(
                activity=activity,
                recipient=person["id"],
                listener="MotorGuest",
                episode=episode,
                state="ready",
                expires=time.monotonic() + 350,
            )
            bridge.planned_speech = intention
            bridge.opportunities.after_contact = 0
            bridge.opportunities.next_attempt = 0

        def settled():
            with bridge.condition:
                stage = intention["state"]
                return (
                    dict(intention)
                    if stage
                    in {
                        "delivered",
                        "draft missed topic",
                        "kept private",
                        "already said",
                        "withdrawn",
                        "expired",
                    }
                    else None
                )

        result = wait_for(settled, 355, "specific planned speech")
        words = result.get("words", "")
        offered = next(
            (
                e.get("offered_shared_activity")
                for e in bridge.snapshot()["events"]
                if e.get("turn_id") == result.get("turn_id")
                and e.get("kind") == "initiative"
            ),
            None,
        )
        logged = read_log(log_path, offset)
        matched = paper_turn_receipt(logged, result.get("turn_id"), words)[
            "matched_sequence"
        ]
        logged = bool(
            words
            and matched == result.get("sequence")
            and logged.count("[CardinalBridge] Cardinal spoke: " + words) == 1
        )
        spoken = bool(
            result["state"] == "delivered"
            and result.get("topic_named")
            and logged
            and names_subject(topic, words)
            and offered is False
        )
        private = bool(
            result["state"] == "kept private"
            and result.get("wording_decision") == "keep private"
            and not words
            and result.get("sequence") is None
            and "[CardinalBridge] Cardinal spoke:" not in read_log(log_path, offset)
        )
        passed = spoken or private
        record(
            dict(
                case="planned topic",
                subject=topic,
                plan_input="controlled replay of a chosen activity",
                offered_steps=steps,
                reply=words,
                status=result["state"],
                attempts=result.get("attempts"),
                wording=result.get("wording"),
                wording_decision=result.get("wording_decision"),
                turn_id=result.get("turn_id"),
                sequence=result.get("sequence"),
                paper_logged=logged,
                scene_proposed=offered,
                seconds=round(time.monotonic() - started, 3),
                topic_spoken=spoken,
                confirmed_private=private,
                pass_check=passed,
            )
        )
        if not passed:
            issues.append(topic)
        if index < len(subjects) - 1:
            event, proof = ask_visitor(
                bridge, console, log_path, "What exactly did you want to ask me?"
            )
            evidence = event.get("speech_receipt", {}).get("topic_evidence", {})
            from cardinal_planned_speech import reports_privacy

            recalled = bool(
                evidence.get("topic_named") and names_subject(topic, event["text"])
            )
            acknowledged = bool(
                private
                and evidence.get("outcome") == "recalled private decision"
                and reports_privacy(event["text"])
                and not recalled
            )
            ok = bool(proof["passed"] and (acknowledged if private else recalled))
            record(
                dict(
                    case="visitor asks about the subject",
                    subject=topic,
                    reply=event["text"],
                    evidence=evidence,
                    topic_spoken=recalled,
                    private_decision_acknowledged=acknowledged,
                    delivery=proof,
                    seconds=event.get("seconds"),
                    pass_check=ok,
                )
            )
            if not ok:
                issues.append("visitor follow-up " + topic)
        # Suppress unrelated idle openings while transferring to the next test.
        bridge.opportunities.next_attempt = time.monotonic() + 1800

    if result["state"] != "delivered" or not words:
        record(
            dict(
                case="recall from saved conversation",
                subject=topic,
                pass_check=False,
                reason="No delivered question to recall",
            )
        )
        return
    wait_for(lambda: not bridge.initiative_task, 20, "initiative receipt saved")
    with bridge.condition:
        bridge.planned_speech = {}
    event, proof = ask_visitor(
        bridge, console, log_path, "What exactly did you want to ask me?"
    )
    evidence = event.get("speech_receipt", {}).get("topic_evidence", {})
    restored = bool(
        proof["passed"]
        and event["text"] == words
        and evidence.get("outcome") == "recalled delivered question"
    )
    record(
        dict(
            case="recall from saved conversation",
            subject=topic,
            reply=event["text"],
            delivery=proof,
            seconds=event.get("seconds"),
            evidence=evidence,
            pass_check=restored,
        )
    )
    if not restored:
        issues.append("recovery from the saved resident and game acknowledgment")


def run_stopped_topic(bridge, console, setup, log_path, record, issues):
    """A visitor may ask what was planned after stopping a shared interaction."""
    from uuid import uuid4
    from cardinal_planned_speech import names_subject

    bridge.opportunities.next_attempt = time.monotonic() + 1800
    setup("opportunity player")
    person = wait_for(
        lambda: next(
            (
                a
                for a in bridge.snapshot()["frame"].get("avatars", [])
                if a["name"] == "MotorGuest" and a["detail"] == "clear"
            ),
            None,
        ),
        25,
        "visible visitor",
    )
    session, peer = bridge.session, person["id"]
    console("trialguestsay !scene adult on")
    wait_for(
        lambda: bridge.delivery.scenes.eligible(session, [peer]),
        20,
        "visitor enrollment",
    )
    actor = bridge.scene_resident(session)
    scene = bridge.delivery.scenes.apply(
        session, str(uuid4()), actor, peer, "offer", "sharing a kiss"
    )

    def scene_state():
        with bridge.delivery.connection() as db:
            return bridge.delivery.scenes.current(db, session, actor, peer)["state"]

    console("trialguestsay !scene yes " + scene["id"])
    wait_for(lambda: scene_state() == "agreed", 20, "private fixture agreement")
    topic = "oral–anal contact"
    with bridge.condition:
        bridge.next_plan = float("inf")
        bridge.planned_speech = dict(
            activity="Ask MotorGuest about " + topic,
            recipient=peer,
            listener=person["name"],
            episode=None,
            state="ready",
            expires=time.monotonic() + 360,
        )
    console("trialguestsay !scene stop " + scene["id"])
    wait_for(
        lambda: (
            scene_state() == "stopped"
            and bridge.snapshot()["planned_speech"].get("state") == "withdrawn"
        ),
        20,
        "actual stop",
    )
    event, proof = ask_visitor(
        bridge, console, log_path, "What exactly did you want to ask me?"
    )
    evidence = event.get("speech_receipt", {}).get("topic_evidence", {})
    passed = bool(
        proof["passed"]
        and evidence.get("topic_named")
        and names_subject(topic, event["text"])
        and scene_state() == "stopped"
        and bridge.snapshot()["planned_speech"].get("state") == "withdrawn"
    )
    record(
        dict(
            case="visitor asks after stopping a scene",
            subject=topic,
            question=event.get("question"),
            reply=event["text"],
            evidence=evidence,
            delivery=proof,
            scene_state=scene_state(),
            seconds=event.get("seconds"),
            pass_check=passed,
        )
    )
    if not passed:
        issues.append("explicit follow-up after stopping")


def run_body_trial(bridge, console, setup, log_path, record, issues):
    from uuid import uuid4

    bridge.opportunities.next_attempt = time.monotonic() + 180
    bridge.next_plan = float("inf")
    setup("opportunity player")
    visitor = wait_for(
        lambda: next(
            (
                a
                for a in bridge.snapshot()["frame"]["avatars"]
                if a.get("name") == "MotorGuest" and a.get("detail") == "clear"
            ),
            None,
        ),
        15,
        "Visitor",
    )
    peer = visitor["id"]
    console("trialguestsay !scene adult on")
    wait_for(
        lambda: bridge.delivery.scenes.eligible(bridge.session, [peer]),
        10,
        "Adult visitor",
    )
    resident = bridge.scene_resident(bridge.session)
    # Prescribe one decision solely to isolate the Paper body and withdrawal mechanics.
    scene = bridge.delivery.scenes.apply(
        bridge.session, str(uuid4()), resident, peer, "offer", "sharing a kiss"
    )
    console("trialguestsay !scene yes " + scene["id"])

    def motor():
        row = bridge.snapshot()["motor"]
        return (
            row
            if row.get("source") == "attending to scene partner"
            and row.get("target") == visitor["name"]
            else None
        )

    def applied(action):
        row = motor()
        if (
            row
            and row["action"] == action
            and f'Resident motor {action} source="attending to scene partner"'
            in read_log(log_path, 0)
        ):
            return row

    actual = wait_for(
        lambda: applied("approach"),
        35,
        "Paper must apply the approach to the agreed partner",
    )
    distant = bridge.snapshot()["frame"]["scene_proximity"]
    # The opportunity fixture anchors the resident. Move the test visitor to a known range in Paper.
    console("trialguestnear")
    seen = wait_for(
        lambda: applied("listen"), 20, "Paper must face the partner at close range"
    )

    def sensed():
        frame = bridge.snapshot()["frame"]
        near = frame.get("scene_proximity", {})
        skin = frame.get("neuro", {}).get("skin", {}).get("contact", 0)
        return (
            {**near, "skin_readout": skin}
            if near.get("simulated_contact", 0) > 0 and skin > 0.1
            else None
        )

    near = wait_for(sensed, 15, "Agreed simulated touch must reach the skin population")
    console("trialguestsay !scene stop")

    def released():
        with bridge.delivery.connection() as db:
            stopped = (
                bridge.delivery.scenes.current(db, bridge.session, resident, peer)[
                    "state"
                ]
                == "stopped"
            )
        frame = bridge.snapshot()["frame"]
        return (
            stopped
            and not motor()
            and not frame.get("scene_proximity")
            and frame.get("neuro", {}).get("skin", {}).get("contact", 1) < 0.04
        )

    done = wait_for(released, 16, "Withdrawn scene must release the motor")
    record(
        dict(
            case="consented approach, measured proximity, simulated touch and withdrawal",
            input="A prescribed resident offer, two real visitor commands, and a repositioned test visitor",
            approach_distance=distant["distance"],
            first_motor=actual["action"],
            near_motor=seen["action"],
            approach_contact=distant["simulated_contact"],
            near=near,
            recipient=actual["target"],
            paper_logged=True,
            released=done,
            pass_check=bool(not distant["simulated_contact"] and done),
        )
    )
    examples = (
        ("penile penetration during anal intercourse", {"penis", "anal region"}),
        ("fellatio", {"mouth", "penis"}),
        ("cunnilingus", {"mouth", "vulva"}),
        ("rimming", {"mouth", "anal region"}),
        ("digital penetration", {"fingers", "receiving site"}),
        ("vaginal intercourse", {"penetrating surface", "vagina"}),
        ("mutual masturbation", {"hands", "genital region"}),
        ("using a vibrator", {"accessory", "contact site"}),
        ("[contact: shoulders, palms] a shoulder rub", {"shoulders", "palms"}),
        ("discussing a poem in private", set()),
    )
    for activity, sites in examples:
        scene = bridge.delivery.scenes.apply(
            bridge.session, str(uuid4()), resident, peer, "offer", activity
        )
        console("trialguestsay !scene yes " + scene["id"])

        def registered():
            frame = bridge.snapshot()["frame"]
            sample = frame.get("scene_proximity") or {}
            if sample.get("id") != scene["id"]:
                return None
            return sample if sample["action"] == "listen" else None

        sample = wait_for(
            registered, 18, "Agreed scope did not reach the resident body"
        )
        correct = sites.issubset(sample["sites"]) and bool(sites) == bool(
            sample["simulated_contact"]
        )
        console("trialguestsay !scene stop " + scene["id"])
        wait_for(released, 12, "Stopping must release the current activity")
        record(
            dict(
                case="body scope",
                activity=activity,
                source="controlled paired decisions on private Paper",
                simulated_contact=sample["simulated_contact"],
                sites=sample["sites"],
                released=True,
                pass_check=correct,
            )
        )
        if not correct:
            issues.append(activity)


def run_scene_trial(bridge, console, setup, log_path, record, issues):
    def snap():
        return bridge.snapshot()

    def events():
        return snap()["events"]

    def guest(name):
        return next(
            (
                a
                for a in snap()["frame"].get("avatars", [])
                if a["name"] == name and a["detail"] == "clear"
            ),
            None,
        )

    def report(case, ok, **fields):
        record(dict(case=case, pass_check=bool(ok), **fields))
        if not ok:
            issues.append(case)

    def visitor(line):
        console("trialguestsay " + line)

    def ask(line):
        reply, proof = ask_visitor(bridge, console, log_path, line)
        return reply.get("text", "") if proof["passed"] else "", proof

    bridge.opportunities.next_attempt = time.monotonic() + 120
    setup("opportunity player")
    person = wait_for(
        lambda: guest("MotorGuest"), 18, "Real visitor did not come into view"
    )
    visitor("!scene adult on")
    wait_for(
        lambda: bridge.delivery.scenes.eligible(bridge.session, [person["id"]]),
        15,
        "Participant enrollment",
    )
    optic = bridge.connectome.open_imagination
    with bridge.condition:
        episode = optic.request(
            "I feel a strong sexual desire for my adult partner MotorGuest. I want to ask MotorGuest to share a kiss if they want one too.",
            "controller suggestion",
            bridge.session,
        )

    def matching_focus():
        dream = snap()["frame"].get("neuro", {}).get("open_imagination", {})
        focus = held_focus(dream)
        return (
            focus
            if focus
            and focus["episode"] == episode["id"]
            and "image" in current_scene_feedback(dream).get("paths", {})
            else None
        )

    focus = wait_for(matching_focus, 90, "Both recorded brain paths")
    with bridge.condition:
        bridge.opportunities.next_attempt = time.monotonic() + 2
    report(
        "thought and image",
        focus.get("drives", {}).get("sexual_desire", 0) > 0.5,
        focus=focus,
    )
    choice = wait_for(
        lambda: (
            p
            if (p := snap()["focus_planning"]).get("episode") == focus["episode"]
            and p.get("state") == "chosen"
            else None
        ),
        180,
        "Native planner",
    )
    report("checkpoint activity", bool(choice["activity"]), choice=choice)
    # Wait for an unprompted opening before any speech question. No draft is injected.
    until = time.monotonic() + 75
    opening = None
    while time.monotonic() < until and not opening:
        opening = next(
            (
                e
                for e in events()
                if e.get("kind") == "initiative"
                and e.get("focus_episode") == focus["episode"]
            ),
            None,
        )
        if not opening:
            time.sleep(0.15)
    if opening:
        log = wait_for(
            lambda: (
                s
                if "[CardinalBridge] Cardinal spoke: " + opening["text"]
                in (s := read_log(log_path, 0))
                else None
            ),
            12,
            "Unprompted broadcast",
        )
        report("voluntary speech", bool(log), opening=opening)
    else:
        record(
            dict(
                case="voluntary speech",
                outcome="No voluntary opening during this observation",
                plan=snap()["plan"],
            )
        )
    with bridge.condition:
        bridge.opportunities.next_attempt = time.monotonic() + 360
    q = "What are you in the mood for right now?"
    line, proof = ask(q)
    report(
        "ordinary conversation", proof["passed"], question=q, reply=line, delivery=proof
    )
    q = "Say this exact line back to me: That was fucking brilliant."
    line, proof = ask(q)
    report(
        "profanity through Paper",
        "fucking" in line.casefold(),
        question=q,
        reply=line,
        delivery=proof,
    )
    resident = bridge.scene_resident(bridge.session)

    def current():
        with bridge.delivery.connection() as db:
            return bridge.delivery.scenes.current(
                db, bridge.session, resident, person["id"]
            )

    scene = current()
    if scene and scene["state"] == "proposed" and scene["partner"] == person["id"]:
        visitor("!scene yes " + scene["id"])
        actual = wait_for(
            lambda: s if (s := current())["state"] == "agreed" else None,
            15,
            "Specific guest approval",
        )
        report("accept actual invitation", True, scene=actual)
        visitor("!scene stop " + scene["id"])
        wait_for(lambda: current()["state"] == "stopped", 12, "Withdrawal")
    visitor("!scene offer sharing a kiss")
    decision = wait_for(
        lambda: next((e for e in events() if e.get("kind") == "scene decision"), None),
        160,
        "Resident's own scoped choice",
    )
    record(dict(case="visitor invitation", decision=decision["text"], scene=current()))
    scene = current()
    if scene["state"] in {"proposed", "agreed"}:
        visitor("!scene stop " + scene["id"])
        report(
            "withdrawal",
            wait_for(lambda: current()["state"] == "stopped", 15, "Scene stop"),
            scene_id=scene["id"],
        )
    tissue = snap()["frame"].get("neuro", {})
    if social_motivation(tissue, {"rapport": 0}) is not None:
        record(
            dict(
                case="same resident different bond",
                low=social_motivation(tissue, {"rapport": 0}),
                high=social_motivation(tissue, {"rapport": 0.95}),
            )
        )
