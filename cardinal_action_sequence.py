"""Bind a spoken series of hand actions to successive authoritative Minecraft frames."""

import re

from cardinal_food import verified_item
from embodied_objects import intent, named_items, normalize, physical_request


VERBS = {
    "chair": "sit",
    "consume": "eatheld",
    "hold": "hold",
    "pickup": "pickup",
    "read": "read",
    "usehand": "usehand",
}
SEPARATOR = re.compile(
    r"\s*(?:[,;]\s*(?:(?:and\s+)?then\s+|and\s+)?|\band then\b|\bthen\b|\bafter that\b|\band\b)\s*",
    re.I,
)


def parse_sequence(text, body):
    if not body or not SEPARATOR.search(text):
        return ()
    # Quoted instructions, reports and conditional/negative clauses cannot authorize execution.
    if re.search(
        r"""["“”]|\b(?:if|unless|before|don't|do not|never|should I|can I|did you|I said|you said|imagine|pretend)\b""",
        text.replace("’", "'"),
        re.I,
    ):
        return ()
    known = [*body.get("items", []), *body.get("ground_items", [])]
    # Preserve conjunctions inside actual item labels.
    spans = [
        m.span()
        for item in known
        if item.get("name")
        for m in re.finditer(
            r"(?<!\w)" + re.escape(item["name"]) + r"(?!\w)", text, re.I
        )
    ]
    cuts = [
        m
        for m in SEPARATOR.finditer(text)
        if not any(a <= m.start() < b for a, b in spans)
    ]
    if not 1 <= len(cuts) <= 4:
        return ()
    clauses = [
        text[a:b].strip(" .!?")
        for a, b in zip(
            [0] + [m.end() for m in cuts], [m.start() for m in cuts] + [len(text)]
        )
    ]
    steps = []
    for clause in clauses:
        query = normalize(clause)
        matches = named_items(clause, known)
        if matches:
            query = re.sub(
                r"(?<!\w)" + re.escape(normalize(matches[0]["name"])) + r"(?!\w)",
                "item",
                query,
            )
        op, strength, margin = intent(query)
        if op not in VERBS or strength < 0.35 or margin < 0.085:
            return ()
        steps.append((op, clause))
    return tuple(steps)


def resolve(step, frame, previous, targets):
    op, clause = step
    body = frame.get("player_action", {})
    owned = body.get("items", [])
    explicit = named_items(clause, owned + body.get("ground_items", []))
    if (
        previous
        and not explicit
        and re.search(r"\b(?:it|that one|the same one)\b", clause, re.I)
    ):
        same = [
            i
            for i in owned
            if i.get("material") == previous.get("material")
            and i.get("name") == previous["name"]
        ]
        if not same:
            return None
        body = {**body, "items": same}
        clause = re.sub(
            r"\b(?:it|that one|the same one)\b",
            lambda _: previous["name"],
            clause,
            flags=re.I,
        )
    resolved = physical_request(clause, body, targets)
    if not resolved:
        return None
    action, arg, parameters = resolved
    if action == "consume" and op == "consume":
        item = targets.get(arg)
        if item and item.slot is not None:
            return dict(
                verb="eatheld",
                arg=item.name,
                item_slot=item.slot,
                material=item.material,
            )
    if action == VERBS[op]:
        return dict(verb=action, arg=arg, **parameters)
    return None


def confirmed(command, result):
    if (
        result.get("request", 0) <= 0
        or result.get("state") != "done"
        or result.get("verb") != command["verb"]
    ):
        return False
    if command["verb"] == "eatheld":
        return verified_item(result)
    if command["verb"] == "sit":
        return command.get("arg") != "chair" or len(result.get("seat") or []) == 3
    item = result.get("item") or {}
    if command["verb"] == "pickup":
        return command.get("drop_id") == item.get("id") and any(
            i.get("name") == item.get("name")
            and i.get("material") == item.get("material")
            and i.get("amount", 0) > 0
            for i in result.get("items", [])
        )
    if command["verb"] in ("read", "hold"):
        return item.get("name") == command.get("arg")
    return True


def execute(steps, snapshot, send, target_map, ready, save=None):
    records = []
    previous = None
    for step in steps:
        frame = snapshot()
        command = (
            resolve(step, frame, previous, target_map(frame)) if ready(frame) else None
        )
        result = send(command) if command else {}
        ok = bool(command and confirmed(command, result))
        item = result.get("item") or {}
        entry = dict(
            action=VERBS[step[0]],
            confirmed=ok,
            result={
                k: result[k]
                for k in (
                    "request",
                    "state",
                    "verb",
                    "detail",
                    "seat",
                    "count_before",
                    "count_after",
                    "stat_delta",
                )
                if k in result
            },
        )
        if item:
            entry["result"]["item"] = {
                k: item[k]
                for k in (
                    "id",
                    "material",
                    "name",
                    "page",
                    "title",
                    "author",
                    "pages",
                    "text",
                    "use_animation",
                )
                if k in item
            }
            entry["result"]["detail"] = item.get(
                "name", entry["result"].get("detail", "")
            )
            entry["result"]["use_animation"] = item.get("use_animation")
        if not ok:
            entry["result"].setdefault(
                "state", "unresolved" if command is None else "unconfirmed"
            )
        if command and command["verb"] == "eatheld":
            entry["consumed"] = ok
        records.append(entry)
        if save:
            save(tuple(records))
        if not ok:
            break
        if item.get("name"):
            previous = item
    return dict(
        action="sequence",
        confirmed=len(records) == len(steps) and all(s["confirmed"] for s in records),
        result={"steps": records, "requested": len(steps)},
    )
