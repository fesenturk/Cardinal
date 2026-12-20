"""Exercise sensory memory and native placement on a disposable Paper server."""

from cardinal_fieldwork import Fieldwork


def exercise(bridge, console, probe, until, record, paper_log):
    field = bridge.fieldwork

    def game(line):
        console("cardinal fixture study " + line)

    def saw(pos, kind):
        with bridge.condition:
            return field.visible.get(pos, (None,))[0] == kind

    def check(fn, label, seconds=15):
        try:
            return until(fn, seconds)
        except TimeoutError as exc:
            with bridge.condition:
                raise AssertionError(
                    (
                        label,
                        field.snapshot(),
                        field.visible,
                        field.pending,
                        bridge.frame.get("player_action", {}).get("state"),
                    )
                ) from exc

    with bridge.condition:
        bridge.next_plan = float("inf")
    game("demo")
    check(lambda: saw((48, 73, 43), "lantern"), "old lantern")
    game("away")
    check(lambda: not saw((48, 73, 43), "lantern"), "turned away")
    game("move")
    game("say 48 !find lantern")
    check(
        lambda: field.search and field.search["state"] == "checking",
        "recall before seeing the change",
    )
    game("look")
    check(
        lambda: (
            field.search["state"] == "found" and field.search["site"] == (47, 73, 43)
        ),
        "rediscovery",
    )
    with bridge.condition:
        field.flush()
        new = Fieldwork(field.path)
        new.enter(field.world)
        new.start_search("lantern", 0)
    assert new.search["site"] == (47, 73, 43)
    record(
        dict(
            case="moved lamp and reopened resident memory",
            remembered=list(new.search["site"]),
            pass_check=True,
        )
    )
    game("clear")
    game("say 48 !teach place setting")
    check(lambda: field.lesson is not None, "start lesson")
    for i, dx in enumerate((-1, 0), 1):
        game("show " + str(dx))
        check(
            lambda: len(field.lesson["examples"]) >= i,
            "witness physical teacher placement",
        )
    game("say 48 !done")
    check(lambda: field.get_lesson("place setting"), "save lesson")
    game("practice")
    check(
        lambda: all(saw((x, 72, 43), "birch_planks") for x in (63, 64, 65)),
        "three birch stations",
    )
    game("say 64 !practice 3 place setting")
    check(lambda: field.practice is not None, "start practice")
    check(
        lambda: field.practice["state"] == "complete",
        "independent placement receipts",
        45,
    )
    world = probe()
    assert world["study_settings"] == ["red_carpet"] * 3
    record(
        dict(
            case="two demonstrated settings transferred to three birch stations",
            lesson=field.get_lesson("place setting"),
            placed=world["study_settings"],
            receipt=field.snapshot()["practice"],
            pass_check=True,
        )
    )
    console("minecraft:setblock 63 72 43 minecraft:gold_block")
    check(
        lambda: saw((63, 72, 43), "gold_block"),
        "see the changed first station before pointing",
    )
    previous = bridge.pointing.get("gesture")
    game("gaze")
    game("say 63 Look over there.")
    check(
        lambda: (
            bridge.pointing.get("gesture") != previous
            and bridge.pointing.get("position") == [63, 72, 43]
            and bridge.pointing.get("observed_block") == "gold_block"
        ),
        "first measured head alignment",
    )
    first = dict(bridge.pointing)
    game("say 65 Look at this one instead.")
    check(
        lambda: (
            bridge.pointing.get("gesture") != first["gesture"]
            and bridge.pointing.get("position") == [65, 72, 43]
            and bridge.pointing.get("orient_ms") is not None
        ),
        "retarget the head",
    )
    check(
        lambda: bridge.pointing.get("speech_ms") is not None,
        "server delivered speech for second gesture",
        190,
    )
    second = dict(bridge.pointing)
    assert second.get("observed_block") == "birch_planks", second

    def delivered(gesture, required):
        event = gesture["event"]
        with bridge.condition:
            row = next(
                (
                    r
                    for r in reversed(bridge.recent)
                    if r.get("turn_id") == event and r["kind"] == "chat"
                ),
                None,
            )
        if not row:
            return
        proof = row["speech_receipt"].get("visual_fixation") or {}
        assert (proof.get("position"), proof.get("block")) == (
            gesture["position"],
            gesture["observed_block"],
        ), row
        assert required in row["text"].casefold(), row["text"]
        transcript = paper_log.read_text(encoding="utf8", errors="replace")
        if (
            "Chat reply id=" + event + " seq=" in transcript
            and "Cardinal spoke: " + row["text"] in transcript
        ):
            return dict(
                event=event,
                words=row["text"],
                source=row["speech_source"],
                fixation=proof,
                seconds=row["seconds"],
                paper_delivered=True,
            )

    replies = [
        check(
            lambda: delivered(first, "gold"),
            "first question kept its original visual evidence",
            20,
        ),
        check(
            lambda: delivered(second, "birch"),
            "second question used the new target",
            20,
        ),
    ]
    record(
        dict(
            case="pointing at two different materials while speech was in flight",
            first=first,
            second=second,
            replies=replies,
            pass_check=True,
        )
    )
