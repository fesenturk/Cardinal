"""Resolve table talk against the speaker's recent referent and a native player interaction."""

FINISHED = {
    "seen",
    "ate",
    "unseen",
    "gone",
    "full",
    "out_of_reach",
    "declined",
    "cancelled",
    "ambiguous",
}


def verified_bite(report):
    before = report.get("bites_before", -1)
    return (
        report.get("state") == "ate"
        and report.get("request", 0) > 0
        and report.get("used") is True
        and report.get("stat_delta") == 1
        and len(report.get("position") or []) == 3
        and 0 <= before <= 6
        and report.get("bites_after") == before + 1
    )


def verified_item(report):
    before = report.get("count_before", 0)
    return (
        report.get("state") == "done"
        and report.get("verb") == "eatheld"
        and report.get("request", 0) > 0
        and bool(report.get("detail"))
        and before > 0
        and report.get("count_after") == before - 1
        and report.get("stat_delta") == 1
    )


def witnessed_meal(saved, session, frame, speaker, position, name=None):
    if not (verified_bite(saved) or verified_item(saved)):
        return False
    if saved.get("session") != session or saved.get("speaker") != speaker:
        return False
    if not 0 <= frame["tick"] - saved.get("tick", -20000) <= 12000:
        return False
    if name is not None and saved.get("name") != name:
        return False
    if saved.get("position") != position:
        return False
    seen = next(
        (o for o in frame.get("objects", []) if o["position"] == position), None
    )
    return not seen or seen["bites"] >= saved["bites_after"]
