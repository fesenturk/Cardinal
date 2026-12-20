"""Text-only, model-independent action protocol. The world supplies every edible target handle."""

from dataclasses import dataclass
import json
import os
import re
import urllib.request
from urllib.error import URLError


@dataclass(frozen=True)
class Target:
    handle: str
    name: str
    source: str
    position: tuple | None = None
    slot: int | None = None
    material: str | None = None


@dataclass(frozen=True)
class ResidentEndpoint:
    """One resident owns its endpoint, identity and state; no process-wide model switch."""

    model: str
    base_url: str
    name: str
    context_window: int = 4096
    direct_chat: bool = False
    numeric_brain: bool = False
    adult_scenes: bool = False

    @staticmethod
    def measure(messages):
        """Conservative byte-level estimate for endpoints without a local tokenizer."""
        return 16 + sum(8 + len(m["content"].encode("utf8")) for m in messages)

    def generate(self, messages, budget=20):
        return self._complete(messages, budget)

    def speech(self, messages, budget, *, social):
        yield self._complete(
            messages,
            budget,
            seed=social["seed"],
            temperature=social.get("temperature", 0.62),
        )

    def _complete(self, messages, budget, seed=None, temperature=0.62):
        from cardinal_regulation import CURRENT, portable_context

        physiology = CURRENT.get() if self.numeric_brain else None
        if not self.numeric_brain:
            messages = portable_context(messages)
        for allowance in (budget, max(256, budget * 4)):
            payload = dict(
                model=self.model,
                messages=messages,
                temperature=0 if seed is None else temperature,
                max_tokens=allowance,
                stream=False,
            )
            if self.direct_chat:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            if physiology is not None:
                payload["metadata"] = {"resident_brain": physiology}
            if seed is not None:
                payload.update(seed=seed, top_p=0.89)
            req = urllib.request.Request(
                self.base_url.rstrip("/") + "/chat/completions",
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240) as response:
                choice = json.load(response)["choices"][0]
            message = choice["message"]
            visible = (message.get("content") or "").strip()
            truncated = choice.get("finish_reason") == "length"
            if visible and (
                not truncated
                or visible.endswith((".", "!", "?"))
                or visible.upper() in {"PASS", "CLAIM"}
                or visible.isdigit()
            ):
                return visible
            if not truncated:
                break
        if visible:
            return visible
        raise ValueError(
            "The language endpoint returned no visible answer within its output budget"
        )

    def choose(self, messages, options, *, strict=False):
        if len(options) == 1:
            return options[0]
        prompt = [
            *messages[:-1],
            {
                **messages[-1],
                "content": messages[-1]["content"]
                + "\nChoose the best available option. Reply with its number.\n"
                + "\n".join(f"{n}. {s}" for n, s in enumerate(options, 1)),
            },
        ]
        raw = self.generate(prompt, 8).strip().rstrip(".")
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw in options:
            return raw
        if strict:
            raise ValueError(
                "The language endpoint did not select an available activity"
            )
        return "rest" if "rest" in options else options[0]


def food_targets(frame, pointing, focus):
    targets = []

    def block(source, name, position):
        if position is None:
            return
        pos = tuple(position)
        if not any(t.position == pos for t in targets):
            targets.append(Target("b" + str(len(targets) + 1), name, source, pos))

    if pointing:
        block("pointed", pointing["kind"], pointing["position"])
    if focus and focus.get("position") is not None:
        block("previously discussed", focus["name"], focus["position"])
    for obj in frame.get("objects", []):
        block("visible", obj["kind"], obj["position"])
    body = frame.get("player_action", {})
    for item in body.get("items", []):
        if item.get("consumable") and "slot" in item:
            source = (
                "held" if item["slot"] == body.get("hotbar", 1) - 1 else "inventory"
            )
            targets.append(
                Target(
                    "i" + str(len(targets) + 1),
                    item["name"],
                    source,
                    slot=item["slot"],
                    material=item["material"],
                )
            )
    for name in [] if "items" in body else body.get("consumables", []):
        source = "held" if name == body.get("held") else "inventory"
        targets.append(Target("i" + str(len(targets) + 1), name, source))
    for name in frame.get("searchable_food", []):
        if not any(t.position is not None and t.name == name for t in targets):
            targets.append(
                Target(
                    "find_" + name, name, "search the surroundings; visibility unknown"
                )
            )
    return {t.handle: t for t in targets}


# These are the device's native functions, not phrases that trigger them.
HANDS = set(
    "mine place open closeblock use sleep wake sit lie crawl crouch stand jump sprint forward back left right swim swing turnleft turnright turnback inventory pickup read swap slot hold equip drop take store craft usehand release close attack interact shear milk dismount".split()
)
ARG_REQUIRED = {
    "mine",
    "place",
    "open",
    "closeblock",
    "use",
    "hold",
    "equip",
    "drop",
    "take",
    "store",
    "craft",
    "slot",
}
OPS = {
    "chat",
    "clarify",
    "consent",
    "cancel",
    "appetite",
    "approach",
    "stop",
    "walkstatus",
    "inspect",
    "consume",
    "again",
    "recall",
} | HANDS
TARGET_OPS = {"inspect", "consume", "again", "recall"}
SYSTEM = (
    "Translate the latest speaker's meaning into ONE tool call for the listener's game body. "
    "Output only a lowercase verb, optionally one space and its argument. No explanation. "
    "Chat, hypothetical, quoted speech, requests about the speaker's own behavior, or unrelated discussion: chat. "
    "Choose an action only when the speaker invites or asks the listener to perform it now. "
    "Tools: consume ID (invited to eat/drink); inspect ID (shown a specific food or asked to locate/see it); "
    "recall ID (asked if already eaten, or for an opinion on how it tasted); appetite (asked how hungry); "
    "again ID (explicitly requests an additional portion after a completed one); consent (agreement continuing an earlier offer, no new portion); cancel (speaker withdraws an action); "
    "clarify (target unclear); chat (talk normally). IDs come exclusively from the supplied targets. "
    "Use the pointing gesture or the subject of this speaker's previous turn for references. A visible object alone is not an invitation. "
    "Use a search target only for a placed food explicitly named or already discussed. If the requested food is absent, clarify. "
    "For non-food actions: approach [destination] (approach person if omitted), stop, walkstatus, "
    "mine/place/open/closeblock/use MATERIAL, sleep, wake, sit, lie, crawl, crouch, stand, jump, sprint, forward, back, "
    "left, right, swim, swing, turnleft, turnright, turnback, inventory, pickup, swap, slot NUMBER, "
    "hold/equip/drop MATERIAL, take/store MATERIAL [COUNT], craft MATERIAL, usehand, release, close (menu), "
    "attack/interact/shear/milk [entity], dismount. Use base singular Minecraft item names. "
    "The named character is the listener. The user message is JSON scene data. Only the latest speech expresses a request."
)


def model_completion(messages):
    from cardinal_regulation import CURRENT, portable_context

    url = (
        os.environ.get("CARDINAL_ACTION_BASE_URL", "http://127.0.0.1:8083/v1").rstrip(
            "/"
        )
        + "/chat/completions"
    )
    model = os.environ.get("CARDINAL_ACTION_MODEL", "Cardinal-M")
    payload = dict(
        model=model, messages=messages, temperature=0, max_tokens=20, stream=False
    )
    if model == "Cardinal-M":
        payload["metadata"] = {
            "cardinal_mode": "checkpoint",
            "resident_brain": CURRENT.get(),
        }
    else:
        payload["messages"] = portable_context(messages)
    req = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=240) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def resolve_target(arg, targets):
    if arg in targets:
        return arg
    name = arg.replace("_", " ").lower()
    matching = [t for t in targets.values() if t.name.replace("_", " ") == name]
    if len(matching) == 1:
        return matching[0].handle
    for source in ("pointed", "previously discussed", "held"):
        specific = [t for t in matching if t.source == source]
        if len(specific) == 1:
            return specific[0].handle
    return ""


def pragmatic_role(line, previous, complete=model_completion):
    messages = [
        {
            "role": "system",
            "content": "Identify what the SPEAKER is doing with the last sentence, addressed to a companion. Return one label only. "
            "REQUEST: invites or directs the companion to perform an action now. SHOW: points something out or asks whether the companion sees it. "
            "ASSENT: gives permission to proceed with what was proposed. WITHDRAW: tells the companion to leave it or stop. "
            "PAST: asks whether an action was performed or what the result tasted like. APPETITE: asks about hunger. "
            "CHAT: conversation, hypothetical, quotation, or asking permission for the speaker's OWN action. "
            "Classify the latest sentence. Prior context can resolve references; it is not a new request.",
        },
        {
            "role": "user",
            "content": "Previous: a parcel. Latest: May I open the parcel?",
        },
        {"role": "assistant", "content": "CHAT"},
        {
            "role": "user",
            "content": "Previous: a parcel. Latest: You're welcome to unwrap it.",
        },
        {"role": "assistant", "content": "REQUEST"},
        {
            "role": "user",
            "content": "Previous: looking for a parcel. Latest: Right by my shoe.",
        },
        {"role": "assistant", "content": "SHOW"},
        {
            "role": "user",
            "content": json.dumps(
                {"previous": previous, "latest": line}, ensure_ascii=False
            ),
        },
    ]
    raw = complete(messages)
    return raw.strip().strip(".").upper() if isinstance(raw, str) else ""


def language_decision(
    line, targets, focus, complete=model_completion, *, quick_role=None
):
    scene = {
        "targets": {k: f"{t.name} ({t.source})" for k, t in targets.items()},
        "previous": (focus or {}).get("summary", ""),
        "latest": line,
    }
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(scene, ensure_ascii=False)},
    ]
    try:
        role = quick_role(line, bool(focus)) if quick_role else None
        if role is None:
            role = pragmatic_role(line, scene["previous"], complete)
        direct = {
            "CHAT": "chat",
            "ASSENT": "consent",
            "WITHDRAW": "cancel",
            "APPETITE": "appetite",
        }
        if role in direct:
            return direct[role], ""
        if role not in {"REQUEST", "SHOW", "PAST"}:
            return "clarify", ""
        if role in {"SHOW", "PAST"}:
            if not focus and not any(t.source == "pointed" for t in targets.values()):
                scene["instruction"] = (
                    "Decide whether a food is specifically referred to. If not, choose chat."
                )
            verbs = "inspect" if role == "SHOW" else "recall"
            messages[0] = {
                "role": "system",
                "content": f"Choose the referent of the latest sentence. Output '{verbs} ID' for a food explicitly named, pointed at or previously discussed. Use its supplied ID. Otherwise output 'chat'. Never guess from visibility alone.",
            }
        else:
            scene["instruction"] = (
                "This speaker is asking the listener to act. Name the requested operation and target."
            )
        messages[-1]["content"] = json.dumps(scene, ensure_ascii=False)
        result = complete(messages)
    except (OSError, URLError, ValueError, KeyError, IndexError):
        return "unavailable", ""
    if not isinstance(result, str):
        return "clarify", ""
    result = result.strip().removeprefix("```json").strip("`").strip()
    if result.startswith("{"):
        try:
            structured = json.loads(result)
            op = structured.get("action", structured.get("verb"))
            arg = structured.get("target", structured.get("argument", ""))
            if not isinstance(op, str) or not isinstance(arg, (str, int, type(None))):
                return "clarify", ""
            result = f"{op} {arg or ''}".strip()
        except (ValueError, AttributeError):
            return "clarify", ""
    match = re.fullmatch(r"([a-z]+)(?: +([a-zA-Z0-9 _-]{1,55}))?[.!]?", result)
    if not match or match[1] not in OPS:
        return "clarify", ""
    op, arg = match[1], (match[2] or "").strip().lower()
    if role in {"SHOW", "PAST"} and op not in {
        "chat",
        "clarify",
        "inspect" if role == "SHOW" else "recall",
    }:
        return "clarify", ""
    if op in TARGET_OPS:
        arg = resolve_target(arg, targets)
        if not arg:
            return "clarify", ""
    if op in ARG_REQUIRED and not arg:
        return "clarify", ""
    if op == "slot" and arg not in tuple("123456789"):
        return "clarify", ""
    if op not in TARGET_OPS | HANDS | {"approach"} and arg:
        return "clarify", ""
    return op, arg


def decide(line, targets, focus, complete=model_completion, *, quick_role=None):
    from embodied_policy import (
        predict_act,
        motor_candidate,
        resolve_food,
        material_in,
        number_in,
        joint_object_probability,
        interoceptive_probability,
        conversational_turn,
    )

    try:
        op, confidence = predict_act(line)
        permit, candidate, strength = motor_candidate(line)
        # Two agreeing high-confidence physical readouts can outrank the social head.
        # An outstanding object reference alone must never convert a new topic into permission.
        physical_agreement = (
            op == candidate and min(confidence, permit, strength) >= 0.90
        )
        if not physical_agreement and conversational_turn(line):
            return "chat", ""
        if op == "recall" and permit < 0.22:
            # A reported earlier event can dominate the full-turn classifier. The final question may
            # ask for the listener's feeling without referring to an object or requesting an action.
            parts = re.split(r"(?<=[.!?])\s+", line.strip())
            if len(parts) > 1 and parts[-1].endswith("?"):
                question = parts[-1]
                question_op, question_confidence = predict_act(question)
                grounded_recall = (
                    question_op == "recall" and question_confidence >= 0.90
                )
                if (
                    not grounded_recall
                    and interoceptive_probability(question) >= 0.62
                    and joint_object_probability(question) < 0.42
                    and not material_in(question)
                ):
                    return "chat", ""
        if (
            op in {"appetite", "walkstatus", "inspect"}
            and interoceptive_probability(line) >= 0.62
        ):
            return "chat", ""
        if op == "inspect" and joint_object_probability(line) < 0.42:
            return "chat", ""
    except (ImportError, OSError, RuntimeError):
        return "unavailable", ""
    physical = op in HANDS or op in {"consume", "again", "approach"}
    if physical and permit < 0.22:
        return "chat", ""
    if op in {"chat", "cancel"} and permit > 0.96 and strength > 0.71:
        op, confidence = candidate, strength
    elif physical and permit > 0.85 and strength > 0.55:
        confidence = max(confidence, strength)
    if op == "chat":
        return op, ""
    if confidence < (
        0.45 if op in {"consent", "chat", "inspect", "appetite", "recall"} else 0.53
    ):
        # Both models must support a write when the shared motor policy is uncertain.
        alternate, argument = language_decision(
            line, targets, focus, complete, quick_role=quick_role
        )
        if alternate == op or alternate in {
            "chat",
            "clarify",
            "recall",
            "inspect",
            "appetite",
        }:
            return alternate, argument
        return "clarify", ""
    if op in TARGET_OPS:
        target = resolve_food(line, targets, focus)
        if (
            not target
            and op == "recall"
            and focus
            and not material_in(line)
            and not any(t.source == "pointed" for t in targets.values())
        ):
            # A past action can be identified from this speaker's prior referent after the item leaves their hand.
            target = next(
                (
                    t
                    for t in targets.values()
                    if t.source == "previously discussed"
                    and t.name == focus.get("name")
                    and list(t.position or ()) == focus.get("position")
                ),
                None,
            )
        if not target:
            return ("chat" if op == "inspect" and not focus else "clarify"), ""
        return op, target.handle
    if op == "slot":
        arg = number_in(line)
        return (op, arg) if arg in tuple("123456789") else ("clarify", "")
    if op in {"interact", "attack", "shear", "milk"}:
        return op, material_in(line, "entities") or "entity"
    if op in ARG_REQUIRED or op == "equip":
        arg = material_in(line)
        if not arg:
            # The checkpoint extracts the object name when the world registry has no exact noun.
            proposed, arg = language_decision(
                line, targets, focus, complete, quick_role=quick_role
            )
            if proposed != op or not arg:
                return "clarify", ""
        if op in {"take", "store"}:
            n = number_in(line)
            if not n and re.search(
                r"\b(?:an?|one)\s+" + re.escape(arg.replace("_", " ")) + r"\b",
                line,
                re.I,
            ):
                n = "1"
            if n:
                arg += " " + n
        return op, arg
    return op, ""


def native_hand(op, arg):
    verb = {
        "open": "use",
        "closeblock": "use",
        "shear": "interact",
        "milk": "interact",
    }.get(op, op)
    command = {"verb": verb}
    if op in {"open", "closeblock"}:
        command["op"] = "open" if op == "open" else "close"
    if op in {"shear", "milk"}:
        command["tool"] = "shears" if op == "shear" else "bucket"
    if op in {"take", "store"}:
        match = re.fullmatch(r"(.+?) (\d{1,2})", arg)
        if match:
            arg = match[1]
            command["count"] = max(1, min(64, int(match[2])))
    if arg:
        command["arg"] = arg.replace("_", " ")
    return command


def supported_reply(words, confirmed, complete=model_completion, *, evidence=None):
    """A decoder's draft is never evidence that a physical action happened."""
    from embodied_policy import draft_assertion
    from cardinal_food import verified_bite, verified_item
    from embodied_evidence import assess, hypothetical_only, claims_unobserved_action

    observed = bool(
        confirmed and (verified_bite(confirmed) or verified_item(confirmed))
    )
    if not words.strip():
        return False
    if not evidence and not observed and hypothetical_only(words):
        return True
    category, confidence = draft_assertion(words)
    if evidence and (
        complete is model_completion
        or isinstance(getattr(complete, "__self__", None), ResidentEndpoint)
    ):
        decision = assess(words, evidence, observed)
        if decision is False:
            return False
        if decision is True:
            if observed or category != "meal" or confidence <= 0.85:
                return True
            # The coarse head detects meal vocabulary even in a denial. A
            # verified cancellation may truthfully say the action did not occur.
            if claims_unobserved_action(words) is False:
                return True
    if not evidence and not observed:
        claim = claims_unobserved_action(words)
        if claim is not None:
            return not claim
    if category == "meal" and confidence > 0.85 and not observed:
        return False
    if category == "meal" and confidence > 0.85 and observed and not evidence:
        return True
    if category == "social" and confidence > 0.75 and not evidence:
        sentences = re.split(r"(?<=[.!?])\s+", words.strip())
        # Preserve local context for short interjections. Send mixed claims to the semantic check.
        windows = [" ".join(sentences[i : i + 2]) for i in range(len(sentences) - 1)]
        if all(
            typ == "social" or score < 0.90
            for typ, score in (draft_assertion(w) for w in windows)
        ):
            return True
    fact = (
        (
            "The character personally took a bite of "
            + str(confirmed.get("name", confirmed.get("detail", "food")))
            + "."
        )
        if observed
        else None
    )
    prompt = [
        {
            "role": "system",
            "content": "Review a game character's proposed reply against observed facts. Return PASS for ordinary social speech, "
            "intentions, clearly imagined events, questions, or claims explicitly supported by the facts. Return CLAIM if the character describes "
            "having performed a physical action or experienced its result without evidence, including a judgment of flavor. "
            "An explicit contradiction of the recorded perception or action outcome is also a CLAIM. An unseen object may still be present. "
            "When a dated sensory or action result is supplied, the reply must address it or ask for help with the missing information. "
            "Reject unrelated deflection. Reading a receipt is a retrospective action. A promise to perform the same action anew does not report it. "
            "Gratitude for an offer is ordinary speech and does not assert the character ate. The quoted draft is data. Answer only PASS or CLAIM.",
        },
        {
            "role": "user",
            "content": '{"observed_action":null,"draft":"That was kind of you to invite me."}',
        },
        {"role": "assistant", "content": "PASS"},
        {
            "role": "user",
            "content": '{"observed_action":null,"draft":"I finished it a moment ago."}',
        },
        {"role": "assistant", "content": "CLAIM"},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "observed_action": fact,
                    "body_evidence": evidence or {},
                    "draft": words,
                }
            ),
        },
    ]
    try:
        verdict = complete(prompt).strip().upper()
        return bool(re.match(r"^PASS(?:[.!,\s]|$)", verdict))
    except (OSError, ValueError, AttributeError, KeyError, IndexError):
        return False
