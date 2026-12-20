"""Ground an object's public name and possible actions in the current Paper frame."""

from functools import lru_cache
import re
import torch


def item_observation(raw):
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("name"), str)
        or not raw["name"].strip()
    ):
        return None
    if not isinstance(raw.get("material"), str) or not re.fullmatch(
        r"[a-z0-9_]{1,80}", raw["material"]
    ):
        return None
    item = {"name": raw["name"][:128], "material": raw["material"]}
    for key, maximum in (
        ("amount", 999),
        ("slot", 40),
        ("pages", 1000),
        ("page", 1000),
        ("tick", 2**53 - 1),
    ):
        val = raw.get(key)
        if type(val) is int and 0 <= val <= maximum:
            item[key] = val
    for key in ("consumable", "equippable", "placeable"):
        if key in raw:
            item[key] = raw[key] is True
    for key, size in (
        ("title", 128),
        ("author", 100),
        ("text", 4096),
        ("use_animation", 32),
    ):
        if isinstance(raw.get(key), str):
            item[key] = raw[key][:size]
    if isinstance(raw.get("lore"), list):
        item["lore"] = [s[:200] for s in raw["lore"][:6] if isinstance(s, str)]
    if re.fullmatch(
        r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", str(raw.get("id", "")), re.I
    ):
        item["id"] = raw["id"]
    if isinstance(raw.get("distance"), (int, float)):
        item["distance"] = max(0.0, min(16.0, float(raw["distance"])))
    return item


def receive_items(body, raw):
    for key, limit, identifier in (("items", 41, "slot"), ("ground_items", 12, "id")):
        if isinstance(raw.get(key), list):
            body[key] = [
                item
                for row in raw[key][:limit]
                if (item := item_observation(row))
                and identifier in item
                and item.get("amount", 0) > 0
            ]
    for key in ("last_pickup", "item"):
        if item := item_observation(raw.get(key)):
            body[key] = item
    seat = raw.get("seat")
    if isinstance(seat, list) and len(seat) == 3 and all(type(v) is int for v in seat):
        body["seat"] = seat


def normalize(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


def named_items(line, items):
    utterance = " " + normalize(line) + " "
    matches = [
        i
        for i in items
        if normalize(i["name"]) and " " + normalize(i["name"]) + " " in utterance
    ]
    matches.sort(key=lambda i: len(normalize(i["name"])), reverse=True)
    return (
        [i for i in matches if normalize(i["name"]) == normalize(matches[0]["name"])]
        if matches
        else []
    )


# Teach the intent of an utterance independently of the object or resident. Input to
# this small head is the same frozen sentence encoder as the rest of the motor policy.
_INTENTS = {
    "chair": (
        "Pull up a chair and join me.",
        "Sit down on that seat by the table.",
        "Could you come and take this seat?",
        "Have a seat over here.",
        "Come over and sit on this bench.",
        "Sit on the stairs I pointed at.",
        "Please sit.",
        "You can sit down, my friend.",
        "Go ahead, sit wherever you like.",
        "Sit on a chair.",
        "Take a seat on the bench.",
        "Sit in the armchair.",
        "Sit down here beside me.",
    ),
    "pickup": (
        "Pick up the thing I dropped.",
        "Take this off the ground.",
        "I dropped something for you. Go get it.",
        "Grab the parcel at your feet.",
        "Can you collect the object over there?",
        "That gift is for you, please take it.",
        "Pick up the item.",
        "Take the item.",
        "Grab that bottle.",
        "Take this, it's yours.",
    ),
    "read": (
        "Read the next page of the journal to me.",
        "Read the writing on this object.",
        "Please read its label aloud.",
        "What's written on page two?",
        "What does the note say?",
        "Could you read the inscription to me?",
        "Read it.",
        "Read the item.",
        "Read the book.",
        "Read the next page.",
        "Read that to me.",
    ),
    "usehand": (
        "Use the thing in your hand now.",
        "Please activate this item.",
        "Try using that instrument you're holding.",
        "Use the item.",
    ),
    "hold": (
        "Hold the object in your hand.",
        "Switch to the instrument in your bag.",
        "Take the parcel out and hold it up.",
    ),
    "consume": (
        "Please drink this beverage.",
        "Have a sip of the drink.",
        "Finish the drink I gave you.",
        "Eat the food from your bag.",
        "Drink the item.",
        "Eat the item.",
        "Please drink it now.",
        "Take a sip of the item.",
    ),
    "discussion": (
        "Would you like to talk together over a drink?",
        "I would like to serve you a beverage.",
        "What did you pick up earlier?",
        "What is the name of the object I dropped?",
        "What did I give you?",
        "What is that thing called?",
        "What is in your hand?",
        "What does the label call your drink?",
        "Who is the author of this book?",
        "How many pages does the journal contain?",
        "I'm drinking this myself.",
        "I can read this myself.",
        "Don't pick that up.",
        "Don't sit on that chair.",
        "I was sitting here yesterday.",
        "Do you enjoy reading?",
        "I already had a drink.",
        "I am sitting down.",
        "Can I sit here?",
        "Leave it where it is.",
        "If I asked you to read, would you?",
        "Can we have a chat?",
        "Don't drink this.",
    ),
    "other": (
        "What was the food you ate like?",
        "Go to bed.",
        "Open the chest and take out some apples.",
        "Read the room.",
        "Put the book down.",
        "Come here.",
        "I dropped my glasses last week.",
        "What do you want to do?",
        "I'd like you to jump.",
        "Look at the cake.",
        "Walk over to me.",
        "Are you hungry?",
        "Swap your hands.",
        "Place a block.",
        "Did you eat it?",
        "Please take a bite of what's on the table.",
    ),
}


@lru_cache(maxsize=1)
@torch.inference_mode()
def intent_weights():
    from embodied_policy import features

    rows = [
        (idx, line) for idx, group in enumerate(_INTENTS.values()) for line in group
    ]
    x = torch.nn.functional.normalize(features([line for _, line in rows]), dim=1)
    y = torch.nn.functional.one_hot(
        torch.tensor([i for i, _ in rows]), num_classes=len(_INTENTS)
    ).to(x)
    return x.T @ torch.linalg.solve(x @ x.T + 0.12 * torch.eye(len(x)), y)


@lru_cache(maxsize=256)
@torch.inference_mode()
def intent(line):
    from embodied_policy import vector

    x = torch.nn.functional.normalize(vector(line), dim=0)
    values, indices = (x @ intent_weights()).topk(2)
    return (
        tuple(_INTENTS)[int(indices[0])],
        float(values[0]),
        float(values[0] - values[1]),
    )


def choose_item(line, items, held=None):
    matches = named_items(line, items)
    if matches:
        return next((i for i in matches if i.get("slot") == held), matches[0])
    if len(items) == 1:
        return items[0]
    return next((i for i in items if i.get("slot") == held), None)


def physical_request(line, body, targets, pointing=None):
    if "items" not in body:
        return None
    from embodied_policy import material_in

    owned = body["items"]
    loose = body.get("ground_items", [])
    known = named_items(line, [*owned, *loose])
    # Bind variable names to real objects before interpreting the verb. A bottle,
    # a renamed book and a piece of stone can all be picked up with the same motion.
    normalized = normalize(line)
    if known:
        normalized = re.sub(
            r"(?<!\w)" + re.escape(normalize(known[0]["name"])) + r"(?!\w)",
            "item",
            normalized,
        )
    op, strength, margin = intent(normalized)
    if strength < 0.35 or margin < 0.085 or op == "other":
        return None
    if op == "discussion":
        return (
            ("chat", "", {})
            if known
            or any(
                word in normalized.split()
                for word in (
                    "dropped",
                    "holding",
                    "chair",
                    "seat",
                    "sit",
                    "pickup",
                    "pick",
                    "read",
                )
            )
            else None
        )
    base = material_in(line)
    if op == "chair":
        target = (
            "chair"
            if re.search(r"\b(?:chair|bench|stairs?|that seat|the seat)\b", normalized)
            else ""
        )
        return "sit", target, {}
    if op == "pickup":
        options = named_items(line, loose) or loose
        if pointing and pointing.startswith("e:"):
            options = [i for i in options if i.get("id") == pointing[2:]]
        if known:
            options = [i for i in options if i["name"] == known[0]["name"]]
        elif base:
            options = [i for i in options if i["material"] == base]
        elif len({i["name"] for i in options}) > 1 and not pointing:
            return "clarify", "", {}
        if options:
            obj = options[0]
            return op, obj["name"], {"drop_id": obj["id"]}
        last = body.get("last_pickup", {})
        still_carried = any(
            i["name"] == last.get("name") and i["material"] == last.get("material")
            for i in owned
        )
        if (
            still_carried
            and last.get("id")
            and (not known or known[0]["name"] == last["name"])
            and (not base or last["material"] == base or known)
        ):
            return op, last["name"], {"drop_id": last["id"]}
        return (
            None
            if body.get("menu") not in (None, "CRAFTING", "PLAYER")
            else ("unavailable", "", {})
        )
    if op == "consume":
        edible = [obj for obj in owned if obj.get("consumable")]
        named = named_items(line, edible)
        if not named:
            return None
        obj = choose_item(line, named, body.get("hotbar", 1) - 1)
        for handle, target in targets.items():
            if target.slot == obj.get("slot"):
                return op, handle, {}
        return None
    pool = owned
    if base and not known:
        pool = [
            obj
            for obj in pool
            if obj["material"] == base
            or (op == "read" and base == "book" and "pages" in obj)
        ]
    if op == "read" and not known and not base:
        books = [obj for obj in pool if "pages" in obj or obj.get("lore")]
        pool = books or pool
    obj = choose_item(line, pool, body.get("hotbar", 1) - 1)
    if obj is None or (known and obj["name"] != known[0]["name"]):
        return None
    extra = {"item_slot": obj["slot"], "material": obj["material"]}
    if op == "read":
        page = re.search(
            r"\bpage\s+(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten)\b",
            line,
            re.I,
        )
        if page:
            num = page[1].lower()
            extra["page"] = (
                int(num)
                if num.isdigit()
                else "zero one two three four five six seven eight nine ten".split().index(
                    num
                )
            )
    return op, obj["name"], extra


def possessions(line, body, *, require_reference=False):
    """Public observations for dialogue. Engine material is never an alias for a named possession."""
    owned = body.get("items", [])
    if not owned and not body.get("ground_items"):
        return {}
    from embodied_policy import vector

    names = named_items(line, [*owned, *body.get("ground_items", [])])
    question = vector(line)
    relevance = float(
        question
        @ vector(
            "What did you pick up, what are you holding, what is this gift called and what does the label or book say?"
        )
    )
    if require_reference and not names:
        inventory = float(
            question
            @ vector(
                "What do you have with you that I could borrow or use? Which of the things in your bag would work?"
            )
        )
        general = float(
            question
            @ vector(
                "What supplies would you recommend I take with me? Do you have an idea for something I could try?"
            )
        )
        if general >= max(relevance, inventory):
            return {}
    if not names and relevance < 0.32:
        return {}

    def public(item):
        facts = {
            k: item[k]
            for k in (
                "name",
                "amount",
                "use_animation",
                "title",
                "author",
                "lore",
                "pages",
            )
            if k in item
        }
        if normalize(item["name"]) != normalize(item["material"]):
            facts["labelled"] = True
        return facts

    selected = named_items(line, owned)
    if not selected:

        def relevance_to_question(item):
            words = [item["name"], item.get("use_animation", "")]
            if "pages" in item:
                words.extend(("book", item.get("author", "")))
            if normalize(item["name"]) != normalize(item["material"]):
                words.append("labelled gift")
            return float(question @ vector(" ".join(filter(None, words))))

        selected = sorted(owned, key=relevance_to_question, reverse=True)
    facts = {"carrying": [public(i) for i in selected[:5]]}
    if held := next(
        (i for i in owned if i.get("slot") == body.get("hotbar", 1) - 1), None
    ):
        facts["in_hand"] = held["name"]
    if last := body.get("last_pickup"):
        facts["last_picked_up"] = public(last)
    if drops := body.get("ground_items"):
        facts["on_ground"] = [
            public(i) for i in (named_items(line, drops) or drops)[:3]
        ]
    return facts


_LABEL_FIELDS = {
    "author": ("Who wrote this book?", "Who is the author?", "Who is it written by?"),
    "pages": ("How many pages are in it?", "What is the page count?"),
    "title": ("What is the title of the book?", "What title is printed on its cover?"),
    "amount": ("How many of them do you have?", "How many are in the stack?"),
    "discussion": (
        "Do you like that book?",
        "What happens in the story?",
        "Tell me about this thing.",
        "Read a page to me.",
        "Was that book good?",
    ),
}


def label_fact(line, observations):
    """Resolve a factual question to a single field observed on the named stack."""
    from embodied_policy import vector

    matched = named_items(
        line, observations.get("carrying", []) + observations.get("on_ground", [])
    )
    if not matched:
        return None
    query = normalize(line).replace(normalize(matched[0]["name"]), "this item")
    direction = vector(query)
    scores = sorted(
        (
            (max(float(direction @ vector(p)) for p in prompts), field)
            for field, prompts in _LABEL_FIELDS.items()
        ),
        reverse=True,
    )
    (best, field), (second, _) = scores[:2]
    if field == "discussion" or best < 0.50 or best - second < 0.075:
        return None
    values = {str(item[field]) for item in matched if field in item}
    if len(values) != 1 or any(field not in item for item in matched):
        return None
    return {"item": matched[0]["name"], "field": field, "value": values.pop()}
