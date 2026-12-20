"""Local Minecraft event bridge. Neural and memory updates do not wait for speech generation."""

import hmac
import json
import math
import re
from pathlib import Path
import secrets
import threading
import time
import uuid
from collections import deque
from functools import lru_cache
from urllib.error import URLError

from cardinal_world import (
    INFERENCE_WORKLOAD,
    Resident,
    cardinal_chat,
    cardinal_stream,
    chat_length,
    voice_messages,
)
from cardinal_chat_delivery import ChatDelivery
from cardinal_jev import JevRouter
from cardinal_initiative import ConversationOpportunities
from cardinal_identity_context import spoken_identity, with_identity
from cardinal_fieldwork import Fieldwork, position as block_position
from cardinal_activity import (
    current_scene_feedback,
    held_focus,
    imagination_revision,
    listeners_in_reach,
    recalled_picture,
)
from cardinal_perception import clean_avatar, describe_avatar, observe
from cardinal_dialogue import (
    CONVERSATION_VERSION,
    exchanges,
    following_initiative,
    free_speech,
    initiate_conversation,
    speech_context,
)
from cardinal_preferences import direct_choice, prior_choice
from cardinal_shared_speech import (
    shared_reply,
    voluntary_remark,
    roleplay_convention,
    roleplay_coordination,
)
from cardinal_connectome import Connectome
from cardinal_resident_intent import (
    WEIGHTS as INTENT_WEIGHTS,
    intent as learned_intent,
    predict as predicted_intent,
)
from cardinal_estate_route import estate_room, landmark, waypoint
from cardinal_food import FINISHED, verified_bite, verified_item, witnessed_meal
from embodied_actions import (
    HANDS,
    TARGET_OPS,
    decide,
    food_targets,
    model_completion,
    native_hand,
    supported_reply,
)
from embodied_objects import receive_items, physical_request
from cardinal_regulation import (
    motor_policy,
    regulating,
    semantic_appraisal,
    sustain_exploration,
    voluntary_action_ready,
)
from embodied_motivation import choose_behavior, motor_key


CAUSES = {"hit": "a hit", "bite": "a bite", "fall": "a fall", "other": "an injury"}
SOUNDS = {
    "step": ("footsteps", 0.68),
    "splash": ("a splash", 0.85),
    "block_open": ("something opening", 0.78),
    "block_close": ("something closing", 0.78),
    "block_place": ("a block being set down", 0.82),
    "block_destroy": ("a block breaking", 0.95),
    "note_block_play": ("a musical note", 1.0),
}
DIRECTIONS = {"ahead", "behind", "to the left", "to the right", "nearby"}


@lru_cache(maxsize=4)
def legacy_paper_world_id(world_directory, session):
    """Read the saved Overworld ID once per connection from a pre-4.4 Paper bridge."""
    metadata = (
        world_directory / "dimensions/minecraft/overworld/data/paper/metadata.dat"
    )
    try:
        import nbtlib

        words = nbtlib.load(metadata)["data"]["uuid"]
        return str(
            uuid.UUID(
                bytes=b"".join(
                    int(word).to_bytes(4, "big", signed=True) for word in words
                )
            )
        )
    except (
        ImportError,
        OSError,
        EOFError,
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
    ):
        return None


@lru_cache(maxsize=1)
def activity_motor_prototypes():
    """Meanings of implemented motor affordances, used only after the resident invents a goal."""
    from embodied_policy import features
    from torch.nn.functional import normalize

    actions = {
        "attack": (
            "attack",
            "strike",
            "punch",
            "hit",
            "fight",
            "kick",
            "shoot",
            "slap",
        ),
        "mine": ("mine", "break", "dig", "chop", "smash", "demolish", "shatter"),
        "imagine": (
            "imagine",
            "visualize",
            "picture",
            "daydream",
            "fantasize",
            "pretend",
        ),
        "move": (
            "walk",
            "follow",
            "approach",
            "chase",
            "run",
            "explore",
            "search",
            "reach",
        ),
        "observe": (
            "observe",
            "watch",
            "look",
            "listen",
            "study",
            "trace",
            "read",
            "inspect",
        ),
        "rest": ("rest", "relax", "sleep", "nap"),
        "eat": ("eat", "taste", "nibble", "snack"),
        "sit down": ("sit", "perch"),
        "lie down": ("lie", "recline"),
        "crawl": ("crawl",),
        "stand up": ("stand",),
        "speak": (
            "talk",
            "speak",
            "tell",
            "ask",
            "confide",
            "converse",
            "flirt",
            "compliment",
            "invite",
            "discuss",
            "greet",
        ),
        "other": (
            "wave",
            "draw",
            "protect",
            "embrace",
            "pet",
            "play",
            "build",
            "write",
            "avoid",
            "think",
            "consider",
        ),
    }
    meanings = [(key, word) for key, words in actions.items() for word in words]
    return [key for key, _ in meanings], normalize(
        features([word for _, word in meanings]), dim=1
    )


def activity_steps(proposal, frame, available, food_choice, imagery):
    """Bind the leading action to currently perceived targets. The fast affect policy acts independently."""
    from embodied_policy import entity_words, material_in, vector
    from torch.nn.functional import normalize

    text = proposal.casefold().replace("’", "'").strip(" *\"'\t")
    # Bind the resident's own intended action. A verb inside an image, a quote,
    # a negation or someone else's action supplies no physical target.
    text = re.sub(
        r"^(?:i(?:'d like to|'m going to|'ll| would like to| want to| feel like| intend to| plan to| will| am going to)?|let me)\s+",
        "",
        text,
    )
    first = re.split(
        r"[.,;:!?\n]|\b(?:while|before|after|and then|so that)\b", text, maxsplit=1
    )[0]
    match = re.match(r"([a-z]+)\b\s*(.*)", first)
    action, obj = match.groups() if match else ("", "")
    kinds, examples = activity_motor_prototypes()
    scores = (examples @ normalize(vector(action), dim=0)).tolist() if action else []
    best = max(range(len(scores)), key=scores.__getitem__) if scores else None
    meaning = kinds[best] if best is not None and scores[best] >= 0.56 else "other"
    if re.search(r"\b(?:not|never|neither|nobody|no one)\b|n't\b", first):
        meaning = "other"
    if meaning == "imagine":
        return (["imagine the activity"] if imagery else ["observe"]), {}
    from quinella_encounters import partner_intention

    if partner_intention(proposal):
        listeners = listeners_in_reach(frame)
        named = [
            a
            for a in listeners
            if re.search(r"(?<!\w)" + re.escape(a["name"]) + r"(?!\w)", first, re.I)
        ]
        # An unavailable named partner cannot be replaced with a different person.
        eligible = [
            a
            for a in named or listeners
            if a["id"] in frame.get("adult_scene_listeners", ())
        ]
        if not named and (
            len(eligible) != 1
            or len(listeners) != 1
            or not re.search(
                r"\b(?:you|my visitor|the visitor|the person (?:here|beside me))\b",
                first,
            )
        ):
            eligible = []
        return (
            ["speak to " + a["name"] for a in eligible]
            or (["imagine the activity"] if imagery else ["observe"])
        ), {}
    options = ["observe"]
    contacts = {}
    if meaning == "speak":
        listeners = listeners_in_reach(frame)
        addressed = [
            a
            for a in listeners
            if re.search(r"(?<!\w)" + re.escape(a["name"]) + r"(?!\w)", first, re.I)
        ]
        if addressed:
            return ["speak to " + person["name"] for person in addressed], contacts
        for person in listeners:
            options.append("speak to " + person["name"])
        return options, contacts
    avatars = {
        "e:" + str(a.get("id")): a.get("name", "")
        for a in frame.get("avatars", ())
        if a.get("id")
    }
    # A noun in a location, instrument or later action is not the direct object.
    obj = re.split(
        r"\b(?:near|beside|behind|by|next to|with|using|instead of|without|and|but|to avoid)\b",
        obj,
        maxsplit=1,
    )[0]
    words = " " + " ".join(entity_words(obj)) + " "
    if meaning in ("attack", "mine"):
        kind, registry = (
            ("entity", "entities") if meaning == "attack" else ("block", "materials")
        )
        resolved = material_in(obj, registry)
        if " of " in obj and " of " not in resolved.replace("_", " "):
            obj = obj.split(" of ", 1)[0]
            words = " " + " ".join(entity_words(obj)) + " "
            resolved = material_in(obj, registry)
        generic = re.fullmatch(
            r"\s*(?:(?:a|an|the|any|one|nearby|nearest|closest|visible)\s+)*(entity|creature|mob|block)\s*",
            obj,
        )
        for number, target in enumerate(available, 1):
            if target["kind"] != kind:
                continue
            name = target["name"]
            alias = avatars.get(target["handle"], "")
            # Registry names cover all entity and material types; named avatars
            # additionally bind to the particular identity the game perceived.
            named = alias and (" " + " ".join(entity_words(alias)) + " ") in words
            same_kind = generic and ((generic[1] == "block") == (kind == "block"))
            if resolved == name or named or same_kind:
                verb = "strike" if kind == "entity" else "break"
                contacts[f"{verb} {name} ({number})"] = target["handle"]
        options.extend(contacts)
    elif meaning == "move":
        options.append("explore")
        if frame.get("avatars") and (
            " player " in words
            or any(
                a.get("name") and " " + a["name"].casefold() + " " in words
                for a in frame["avatars"]
            )
        ):
            options.append("approach")
    elif meaning == "rest":
        options.append("rest")
    elif meaning in ("sit down", "lie down", "crawl", "stand up") and frame.get(
        "life", {}
    ).get("postures_available"):
        options.append(meaning)
    elif meaning == "eat" and food_choice:
        item = material_in(obj)
        if not item or item.replace("_", " ") in food_choice:
            options.append(food_choice)
    if meaning in ("observe", "move") and "player_action" in frame:
        for side in ("left", "right"):
            if f" {side} " in words:
                options.append("look " + side)
    if imagery:
        options.append("imagine the activity")
    return options, contacts


def walk_intent(line):
    q = " ".join(line.casefold().replace("’", "'").strip(" .!?").split())
    if re.search(
        r"\b(?:you (?:can'?t|cannot|couldn'?t) walk|can you (?:even |actually )?walk|why (?:aren'?t|cant|can'?t) you (?:walk|walking|moving)|are you (?:walking|moving|stuck))\b",
        q,
    ) and not re.search(r"\b(?:to me|toward me|with me|this way|down here)\b", q):
        return "status"
    if re.search(
        r"\b(?:i (?:used to|can see|see|was walking|came)|(?:he|she|you|i) (?:said|asked|quoted)|imagine|hypothetically|what if)\b",
        q,
    ) and not re.search(r"\b(?:but now|could you|please (?:come|walk|wait))\b", q):
        return ""
    if re.search(
        r"\b(stop (?:walking|following)|stay (?:here|there|put)|don't (?:follow|come)|give me space)\b",
        q,
    ):
        return "stop"
    if re.search(
        r"\b(come (?:over )?(?:here|to me|closer)|come down(?: here| to me)?|(?:walk|step|move|make your way) (?:down |over )?(?:to me|here)|follow me)\b",
        q,
    ):
        return "approach"
    learned = learned_intent(q)
    if learned in ("approach", "stop"):
        return learned
    return ""


def measured_movement(previous, current, elapsed):
    """World-axis displacement per server tick for a continuous pair of body frames."""
    if not previous or not 0 <= elapsed <= 2.0:
        return None
    if (
        current.get("movement_break")
        or previous.get("health", 0) <= 0
        or current.get("health", 0) <= 0
        or any(
            previous.get(k) != current.get(k)
            for k in ("body", "body_type", "world_id", "account_id")
        )
    ):
        return None
    before_steps = previous.get("legs", {}).get("footfalls")
    after_steps = current.get("legs", {}).get("footfalls")
    if (
        before_steps is not None
        and after_steps is not None
        and after_steps < before_steps
    ):
        return None
    ticks = current["tick"] - previous["tick"]
    if not 1 <= ticks <= 20:
        return None
    dx, dy, dz = (b - a for a, b in zip(previous["position"], current["position"]))
    # Omit jumps outside of the on-foot observation range, including unsignaled
    # long teleports. The stream cannot identify a small unflagged teleport.
    if math.hypot(dx, dz) > min(8.0, 0.1 + ticks) or abs(dy) > min(
        16.0, 0.1 + 4 * ticks
    ):
        return None
    return dict(
        x=round(dx / ticks, 5),
        y=round(dy / ticks, 5),
        z=round(dz / ticks, 5),
        unit="blocks/tick",
        from_tick=previous["tick"],
        to_tick=current["tick"],
    )


def number(value, low, high, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"Invalid {label}")
    return float(value)


def bridge_key(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        try:
            with path.open("x", encoding="ascii") as f:
                f.write(secrets.token_hex(32))
        except FileExistsError:
            pass
    return path.read_text(encoding="ascii").strip()


def game_clock(resident, session, tick):
    clock = resident.minecraft_clock
    if clock.get("session") == session:
        seconds = max(0, tick - clock["tick"]) / 20
        resident.brain.injury.elapse(seconds)
        resident.brain.affect.elapse(
            seconds,
            resident.brain.population("social"),
            resident.brain.population("novelty"),
            resident.brain.injury.signal,
            resident.connectome_state.get("pathway_feedback"),
        )
        tick = max(clock["tick"], tick)
    resident.minecraft_clock = {"session": session, "tick": tick}


def game_senses(resident, frame):
    # No synthetic courtyard objects enter the Minecraft perception.
    senses = {k: 0.0 for k in resident.world.sensors()}
    temp = frame.get("biome_heat", 0.8)
    sky = frame.get("precipitation", "rain" if frame.get("rain") else "none")
    sound = frame.get("sound", {})
    senses.update(
        daylight=frame.get("light", 15 if frame.get("day", True) else 0) / 15,
        rain=float(sky == "rain"),
        cover=float(frame.get("sheltered", False)),
        cold=max(0.0, min(1.0, (0.45 - temp) / 0.85)),
        wetness=float(frame.get("wet", False)),
        novelty=sound.get("strength", 0.0),
        company=float(bool(frame.get("mara") or frame.get("players"))),
        hunger=1 - frame.get("food", 20) / 20,
        discomfort=0.0,
    )
    senses["food"] = float(bool(frame.get("objects")))
    senses["thirst"] = (
        frame.get("neuro", {})
        .get("open_imagination", {})
        .get("felt_needs", {})
        .get("thirst", 0.0)
    )
    senses["relief"] = float(frame.get("meal_relief", 0.0))
    avatars = frame.get("avatars", [])
    detail = max(
        (
            min(1.0, (len(a.get("gear", {})) + len(a.get("skin", {}))) / 3)
            for a in avatars
        ),
        default=0.0,
    )
    novelty = max(
        (r.get("novelty", 0.0) for r in frame.get("recognition", [])), default=0.0
    )
    senses["vision"] = [
        float(bool(avatars)),
        detail,
        novelty,
        min(1.0, len(frame.get("surroundings", [])) / 3),
    ]
    if frame.get("neuro"):
        senses["cortex"] = frame["neuro"]
    legs = frame.get("neuro", {}).get("legs")
    if legs:
        senses["fatigue"] = legs["effort"] * 0.58
    return senses


def perceive(frame):
    location = frame.get("place", "the landscape")
    precipitation = frame.get("precipitation", "rain" if frame.get("rain") else "none")
    sky = {
        "rain": "Rain is falling here.",
        "snow": "Snow is falling here.",
        "none": "No precipitation is falling here.",
    }[precipitation]
    time_of_day = "It is daylight." if frame.get("day", True) else "It is dark."
    company = "Mara is nearby." if frame.get("mara") else "You cannot see Mara."
    visitors = (
        f" You can see {frame['players']} other visitor(s)."
        if frame.get("players")
        else ""
    )
    legs = frame.get("neuro", {}).get("legs", {})
    details = [f"You are in {location}.", time_of_day, sky, company + visitors]
    for obj in frame.get("objects", []):
        details.append(
            "You see a partly eaten cake." if obj["bites"] else "You see a whole cake."
        )
    if legs:
        posture = legs["posture"]
        details.append(
            {
                "walking": "You feel your weight shifting from one foot to the other as you walk.",
                "standing": "Your feet are planted and supporting you.",
                "falling": "Your feet have lost contact with the ground and you are falling.",
                "airborne": "Both feet are off the ground.",
            }.get(posture, "Your current posture is " + posture + ".")
        )
    if (life := frame.get("life")) and "temperature_c" in life:
        details.append(
            f"The season is {life.get('season', 'unknown')}. The measured local temperature is {life['temperature_c']:.1f} °C."
        )
    if frame.get("underfoot"):
        details.append("Underfoot: " + frame["underfoot"] + ".")
    if frame.get("ahead"):
        details.append("In your line of sight: " + frame["ahead"] + ".")
    for view in frame.get("surroundings", []):
        details.append(view + ".")
    if "avatars" in frame and not frame["avatars"]:
        details.append("You cannot currently see a player's outfit.")
    for avatar, recognition in zip(
        frame.get("avatars", []), frame.get("recognition", [])
    ):
        details.append(describe_avatar(avatar, recognition))
    if frame.get("sound"):
        s = frame["sound"]
        details.append(f"You just heard {SOUNDS[s['kind']][0]} {s['direction']}.")
    return " ".join(details)


def sound_response(resident, frame, request):
    kind = request["kind"]
    direction = request["direction"]
    if kind not in SOUNDS or direction not in DIRECTIONS:
        raise ValueError("Unknown sound or direction")
    distance = number(request["distance"], 0, 128, "sound distance")
    muffled = request.get("muffled") is True
    strength = (
        SOUNDS[kind][1] * max(0.0, 1 - distance / 16) * (0.40 if muffled else 1.0)
    )
    sound = dict(
        kind=kind,
        direction=direction,
        strength=round(strength, 4),
        muffled=muffled,
        distance=round(distance, 2),
    )
    resident.brain.sense(game_senses(resident, {**frame, "sound": sound}))
    attention = resident.brain.population("novelty")
    return dict(
        **sound, attention=attention, orient=strength >= 0.23 and attention >= 0.32
    )


def minecraft_messages(r, frame, utterance, who=None):
    current = re.search(
        r"\b(wearing|holding|outfit|shirt|top|trousers|dressed|surroundings|can you see|am I carrying|do you see)\b",
        utterance,
        re.I,
    )
    historical = re.search(
        r"\b(previous|before|earlier|last time|remember|changed)\b", utterance, re.I
    )
    return voice_messages(
        r,
        perceive(frame),
        utterance,
        who,
        recall=bool(who and (not current or historical)),
    )


def injury_response(resident, event, frame):
    amount = number(event.get("amount"), 0, 100000, "game damage")
    capacity = number(event.get("capacity"), 0.01, 100000, "maximum health")
    cause = event.get("cause")
    if cause not in CAUSES:
        raise ValueError("Unknown injury cause")
    intensity = math.sqrt(min(1.0, amount / capacity))
    before = resident.brain.distress()
    resident.brain.injury.receive(intensity)
    resident.social_contact(event.get("actor"), "impact", intensity)
    resident.brain.sense(game_senses(resident, frame))
    drive = resident.brain.distress()
    # Impact supplies fast input. Its output must also reach the recurrent distress population.
    reflex = "none"
    if intensity >= 0.12 and drive >= 0.30:
        reflex = "brace" if cause == "fall" else "withdraw"
    result = dict(
        input=intensity,
        request_damage=amount,
        cause=cause,
        reflex=reflex,
        distress_before=before,
        distress_after=drive,
        **resident.brain.injury.summary(),
    )
    if amount:
        memory = (
            f"You experienced {CAUSES[cause]} in {frame.get('place', 'the landscape')}."
        )
        resident.remember(memory, intensity)
        tick = resident.minecraft_clock.get("tick", 0)
        again = (
            resident.last_injury.get("cause") == cause
            and 0 <= tick - resident.last_injury.get("game_tick", -1000) < 200
        )
        result["repeated_impact"] = again
        resident.last_injury = dict(**result, game_tick=tick)
    return result


class MinecraftBridge:
    def __init__(
        self,
        state,
        lock,
        key_path,
        generate=cardinal_chat,
        *,
        stream=None,
        action_model=model_completion,
        endpoint=None,
        paper_world=None,
    ):
        self.state, self.lock, self.generate = Path(state), lock, generate
        self.action_model = action_model
        self.jev = JevRouter()
        self.endpoint = endpoint
        self.paper_world = paper_world
        self.secret = bridge_key(Path(key_path))
        self.frame = {}
        self.session = None
        self.seen_at = 0.0
        self.stream = (
            cardinal_stream if stream is None and generate is cardinal_chat else stream
        )
        self.speech_lock = threading.Lock()
        self.hearing_lock = threading.Lock()
        self.active_speech = {}
        self.interrupt = 0
        self.last_sound = {}
        self.pending = deque()
        self.out = deque()
        self.delivery = ChatDelivery(self.state.with_suffix(".chat.sqlite3"))
        self.fieldwork = Fieldwork(self.state.with_suffix(".fieldwork.sqlite3"))
        self.pointing = {}
        self.last_ack = -1
        self.counter = 0
        self.recent = deque(maxlen=64)
        self.last_observation = None
        self.next_ambient = 0.0
        self.next_checkpoint = 0
        self.sense_stamp = None
        self.visual_key = None
        self.visual_result = []
        self.visual_tick = 0
        self.motor = {}
        self.plan = {}
        self.planned_speech = {}
        self.shared_scene = {}
        self.next_plan = 0.0
        self.background_plan = False
        self.focus_planning = {}
        self.focus_speech = {}
        self.last_planned_scene = None
        self.audience_episode = None
        self.considered_listeners = set()
        self.last_scene_attempt = None
        self.next_scene_retry = 0.0
        self.opportunities = ConversationOpportunities(self.fieldwork.sociability())
        self.initiative_task = None
        self.initiative_status = {"state": "waiting"}
        self.last_outfit_remark = -10000
        self.greetings = {}
        self.last_position = None
        self.still_since = 0
        self.last_contact = -100000
        self.listener = ""
        self.walk_goal = {}
        self.stay_until = -1
        self.table_command = {}
        self.food_focus = {}
        self.meal_tick = -10000
        self.hand_command = {}
        self.last_drink_attempt = -1000
        self.shared_attention = {}
        self.draft_reviews = deque(maxlen=24)
        self.autonomous_target = None
        self.attempted_targets = {}
        self.encounter_anger = 0.0
        self.movement_history = deque(maxlen=10)
        self.last_autonomous_tick = -10000
        self.heard_events = deque(maxlen=128)
        self.neural_pulses = deque(maxlen=128)
        self.condition = threading.Condition()
        self.stopping = False
        self.connectome = Connectome()
        self.known_speakers = set()
        if self.state.exists():
            with self.lock:
                saved = Resident.load(self.state)
                self.known_speakers = {
                    name.casefold() for name, _ in saved.dialogue if name != "You"
                }
                if self.connectome:
                    self.connectome.restore(saved.connectome_state)
                    self.connectome.imagination.food.observe(saved.last_meal)
        self.worker = threading.Thread(
            target=self.speech_loop, daemon=True, name="cardinal-minecraft-speech"
        )
        self.worker.start()

    def close(self):
        self.jev.close()
        if self.connectome and self.connectome.open_imagination:
            self.connectome.open_imagination.close()
        with self.condition:
            self.stopping = True
            self.fieldwork.flush()
            self.condition.notify_all()

    def authorized(self, token):
        return (
            isinstance(token, str)
            and bool(self.secret)
            and hmac.compare_digest(token, self.secret)
        )

    def release_body_frame(self, session):
        with self.condition:
            if session == self.session:
                self.seen_at = 0.0
                self.frame.pop("measured_movement", None)

    def configure_jev(self, req):
        action = req.get("action")
        with self.condition:
            current = self.jev
            if action == "disconnect":
                self.jev = JevRouter("")
                current.close()
                return {"enabled": False}
        if action == "test":
            return (
                current.verify()
                if current.enabled
                else {"verified": False, "state": "no key"}
            )
        key = req.get("key")
        if (
            action != "connect"
            or not isinstance(key, str)
            or not re.fullmatch(r"[!-~]{1,512}", key)
        ):
            raise ValueError("Enter a TypeSafe API key to test the connection.")
        candidate = JevRouter(key)
        result = candidate.verify()
        with self.condition:
            if result["verified"] and self.jev is current:
                self.jev = candidate
                current.close()
                return dict(result, enabled=True)
        candidate.close()
        return dict(
            result,
            enabled=False,
            verified=False,
            state="settings changed" if result["verified"] else result["state"],
        )

    def neural_impulse(self, req):
        identity = str(uuid.UUID(req["id"]))
        offline = req.get("offline", False)
        if (
            type(offline) is not bool
            or "session" not in req
            or (req["session"] is None and not offline)
        ):
            raise ValueError("Select the current brain or Minecraft session")
        session = str(uuid.UUID(req["session"])) if req["session"] is not None else None
        indices = req.get("indices")
        if (
            not isinstance(indices, list)
            or not 0 < len(indices) <= 4096
            or any(type(i) is not int for i in indices)
        ):
            raise ValueError("Select one or more integer node indices")
        strength = number(req["strength"], -1, 1, "impulse")
        with self.condition:
            in_world = bool(self.frame) and time.monotonic() - self.seen_at < 12
            if offline and (in_world or session != self.session):
                raise ValueError(
                    "Minecraft connection changed. Check the current session before applying the pulse."
                )
            if not offline and (not in_world or session != self.session):
                raise ValueError("The selected Minecraft session is no longer active")
            if self.connectome.graph.meta["version"] != req["atlas"]:
                raise ValueError("Impulse and resident use different atlases")
            for event, result in self.neural_pulses:
                if event == identity:
                    return {**result, "duplicate": True}
            self.connectome.apply_impulse(indices, strength)
            result = dict(
                step=self.connectome.steps,
                tick=self.frame["tick"] if in_world else None,
                regulation=dict(self.connectome.regulation),
                targeted=len(set(indices)),
                duplicate=False,
            )
            self.neural_pulses.append((identity, result))
            return result

    def operator_posture(self, req):
        verb = req.get("posture")
        if verb not in ("sit", "stand", "lie", "crawl"):
            raise ValueError("Unknown body posture")
        with self.condition:
            if (
                not self.frame
                or time.monotonic() - self.seen_at > 12
                or not self.frame.get("life", {}).get("postures_available")
            ):
                raise ValueError("Waiting for the live player and posture plugin")
            if self.frame.get("player_action", {}).get("state") == "busy":
                raise ValueError("The body is carrying out another action")
            token = time.time_ns() // 1000
            self.hand_command = dict(id=token, verb=verb, source="operator")
            return dict(request=token, posture=verb)

    def checkpoint(self, *, offline_only=False):
        with self.condition:
            seen = self.seen_at
            connected = bool(self.frame) and time.monotonic() - seen < 12
            if offline_only and connected:
                return {"saved": False}
            self.fieldwork.flush()
            frame = dict(self.frame) if connected else {}
            session = self.session
            state = self.connectome.save_dynamic() if self.connectome else None
        with self.lock:
            r = Resident.load(self.state)
            # A reconnect may have completed while we waited for the file lock.
            # A newer frame writer waiting behind us will win after this write.
            if offline_only and (self.seen_at != seen or self.session != session):
                return {"saved": False}
            accepted = r.update_connectome(state)
            if offline_only and not accepted:
                return {"saved": False}
            if frame:
                game_clock(r, session, frame["tick"])
                r.brain.sense(game_senses(r, frame))
            r.save(self.state)
        return {"saved": True}

    def snapshot(self):
        with self.condition:
            return dict(
                connected=bool(self.frame) and time.monotonic() - self.seen_at < 12,
                session=self.session,
                frame=dict(self.frame),
                events=list(self.recent),
                pending=len(self.pending),
                speech=dict(self.active_speech),
                motor=dict(self.motor),
                plan=dict(self.plan),
                initiative={
                    **self.initiative_status,
                    "sociability": self.opportunities.outgoing,
                    "background_planning": self.background_plan,
                    "unacknowledged": len(self.out),
                    "next_in_seconds": round(
                        max(0, self.opportunities.next_attempt - time.monotonic()), 1
                    ),
                    "nearby": [
                        p.name for p in self.opportunities.people.values() if p.visible
                    ],
                },
                planned_speech=dict(self.planned_speech),
                shared_scene=dict(self.shared_scene),
                fieldwork=self.fieldwork.snapshot(),
                pointing=dict(self.pointing),
                jev=self.jev.snapshot(),
                focus_planning=dict(self.focus_planning),
                learned_intent_weights=INTENT_WEIGHTS.is_file(),
            )

    def consider_conversation(self, session, frame):
        now = time.monotonic()
        with self.condition:
            if self.session != session or self.frame is not frame or self.stopping:
                return False
            present = self.opportunities.observe(frame["avatars"], now)
            present = self.opportunities.within_reach(
                present, frame.get("audible_ids", ()), now
            )
            if frame.get("chat_mode") == "replies":
                return False
            if frame.get("chat_mode") == "companion":
                present = [
                    a
                    for a in present
                    if a["name"].casefold() == frame.get("companion", "").casefold()
                ]
            self.opportunities.changed_audience(present, frame.get("audible_ids"), now)
            if frame.get("conversation_active"):
                return False
            if self.initiative_task:
                return True
            if (
                self.pending
                or self.active_speech
                or self.out
                or self.hearing_lock.locked()
            ):
                return False
            intention = self.planned_speech
            # Public-world encounters use shareable observations. The private planner is for the mansion
            # or an explicitly selected private companion.
            if frame.get("chat_mode") == "social":
                intention = None
            if intention and intention.get("state") == "ready":
                current = held_focus(frame.get("neuro", {}).get("open_imagination"))
                if now >= intention.get("expires", now):
                    intention["state"] = "expired"
                elif (
                    intention.get("episode") is not None
                    and (current or {}).get("episode") != intention["episode"]
                ):
                    intention["state"] = "superseded"
                elif recipients := [
                    a for a in present if a["id"] == intention["recipient"]
                ]:
                    present = recipients
                else:
                    intention = None
            else:
                intention = None
            if intention and intention["state"] != "ready":
                intention = None
            situation = self.opportunities.scene(frame)
            listener = self.opportunities.choose(present, now, situation)
            if self.background_plan and not listener:
                return False
            if listener and self.background_plan and not intention:
                self.interrupt += 1
            if not listener:
                shared_aside = bool(
                    present
                    and self.opportunities.outgoing
                    and frame.get("within_earshot", frame.get("players", 0))
                    and all(self.opportunities.people[a["id"]].offered for a in present)
                )
                if (
                    (present and not shared_aside)
                    or intention
                    or frame.get("chat_mode") == "companion"
                    or not self.opportunities.self_opportunity(
                        frame, now, shared=shared_aside
                    )
                ):
                    return False
            event = str(uuid.uuid4())
            self.initiative_task = event
            if listener:
                self.opportunities.next_attempt = (
                    now + self.opportunities.reconsider_seconds
                )
            self.initiative_status = dict(
                state="considering",
                listener=listener["name"] if listener else None,
                kind="opener" if listener else "self_talk",
                tick=frame["tick"],
            )
            if intention:
                intention["state"] = "considering"
            encounter = self.opportunities.people[listener["id"]] if listener else None
            if encounter:
                encounter.last_considered = now
            epoch = self.interrupt
        threading.Thread(
            target=self.propose_conversation,
            args=(session, event, frame, listener, encounter, epoch, intention),
            name="resident-conversation-initiative",
            daemon=True,
        ).start()
        return True

    def propose_conversation(
        self, session, event, frame, listener, encounter, epoch, intention=None
    ):
        who, recipient = (
            (listener["name"], listener["id"]) if listener else (None, None)
        )
        name = self.endpoint.name if self.endpoint else frame.get("body") or "Cardinal"
        channel = None
        if frame.get("account_name"):
            channel = (
                "public"
                if frame.get("chat_mode") == "social" and not intention
                else "whisper"
            )
        open_world = channel == "public" or listener is None
        kind = "opener" if listener else "self_talk"
        # A voluntary spoken turn is audible even without a particular addressee.
        # Player replies can interrupt it and silent motor planning runs behind it.
        workload = INFERENCE_WORKLOAD.set("initiative")
        outcome = "quiet"
        topic_feedback = {}
        draft_seconds = []
        provider_timings = []
        focus = (
            None
            if open_world
            else held_focus(frame.get("neuro", {}).get("open_imagination"))
        )

        def still_present():
            audience = (
                self.opportunities.people.get(recipient) is encounter
                and (
                    recipient in self.frame.get("audible_ids", ())
                    or any(
                        a.get("id") == recipient
                        and a.get("detail") == "clear"
                        and a.get("distance", 99) <= 10
                        for a in self.frame["avatars"]
                    )
                )
                if listener
                else (
                    not self.frame.get("within_earshot", self.frame.get("players", 0))
                    or bool(frame.get("within_earshot", frame.get("players", 0)))
                )
            )
            return (
                self.initiative_task == event
                and self.session == session
                and not self.stopping
                and self.interrupt == epoch
                and not self.hearing_lock.locked()
                and (
                    not intention
                    or self.planned_speech is intention
                    and intention.get("state") == "considering"
                )
                and time.monotonic() - self.seen_at < 12
                and audience
                and (
                    not focus
                    or (
                        held_focus(self.frame.get("neuro", {}).get("open_imagination"))
                        or {}
                    ).get("episode")
                    == focus["episode"]
                )
            )

        try:
            recent = self.delivery.recent_initiatives(
                session, recipient, who or "@self", channel=channel
            )
            age = time.time() - recent[-1]["received"] if recent else float("inf")
            resumed = bool(
                recent
                and encounter
                and encounter.present_at_attach
                and not recent[-1]["answered"]
                and age < self.opportunities.cooldown_seconds
            )
            if resumed or age < self.opportunities.cooldown_seconds:
                with self.condition:
                    if still_present():
                        until = (
                            time.monotonic() + self.opportunities.cooldown_seconds - age
                        )
                        if listener:
                            self.opportunities.next_attempt = max(
                                self.opportunities.next_attempt, until
                            )
                        else:
                            self.opportunities.next_self = max(
                                self.opportunities.next_self or 0, until
                            )
                        if encounter and resumed:
                            encounter.offered = True
                            encounter.last_offer = time.monotonic() - age
                            encounter.offered_scene = self.opportunities.scene(frame)
                outcome = "cooldown"
                return
            history, relationship = [], None
            if not open_world:
                with self.lock:
                    resident = Resident.load(self.state)
                    relationship = resident.relationships.get(who.casefold())
                    scope = (
                        dict(
                            world=frame.get("world_id"),
                            recipient=recipient,
                            channel=channel,
                        )
                        if channel
                        else None
                    )
                    history = [
                        dict(role=role, content=words)
                        for question, answer in exchanges(
                            resident,
                            who,
                            version=CONVERSATION_VERSION,
                            chat_scope=scope,
                        )
                        for role, words in (("user", question), ("assistant", answer))
                    ]
            if recent and not recent[-1].get("answered", False):
                history.append(dict(role="assistant", content=recent[-1]["text"]))
            self_identity = self.identity_profile()
            measure = self.endpoint.measure if self.endpoint else chat_length
            context_limit = self.endpoint.context_window if self.endpoint else 1024

            def generate(messages, budget, *, social):
                started = time.monotonic()
                try:
                    enriched = with_identity(
                        messages,
                        self_identity,
                        intention["activity"] if intention else "",
                        measure,
                        context_limit - budget,
                    )
                    if enriched is not messages:
                        messages = enriched
                        social = {**social, "compact_native": False}
                    if self.endpoint:
                        return "".join(
                            self.endpoint.speech(messages, budget, social=social)
                        )
                    if self.generate is cardinal_chat:
                        timing = {}
                        provider_timings.append(timing)
                        return cardinal_chat(
                            messages,
                            budget,
                            social=social,
                            speculative=True,
                            timings=timing,
                        )
                    return self.generate(messages, budget)
                finally:
                    draft_seconds.append(round(time.monotonic() - started, 3))

            def select(messages, options):
                if self.endpoint:
                    return self.endpoint.choose(messages, options, strict=True)
                return "".join(self.stream(messages, 12, options)).strip()

            with self.condition:
                if not still_present():
                    outcome = "interrupted"
                    return
                observed = {
                    **frame,
                    "session": session,
                    "own_movement": dict(self.motor),
                    "sociability": self.opportunities.outgoing,
                }
                task = frame.get("fieldwork", {})
                if not intention and task.get("search") == "asking" and listener:
                    observed["missing_object"] = task.get("expected", "")
            previous = [item["text"] for item in recent]
            if channel is None:
                audible = self.delivery.heard_statements(
                    session, recipient, who or "@self", channel, 32
                )
                previous = [row["opening"] for row in audible if row["opening"]][-12:]
            if channel == "public":
                # Everyone in this channel heard the recent openings, including ones addressed to other people.
                previous = self.delivery.recent_public_openings(session)
            selector = select if self.endpoint or self.stream else None
            if open_world:
                answer = voluntary_remark(
                    observed, name, who, previous, generate, feedback=topic_feedback
                )
            else:
                answer = initiate_conversation(
                    observed,
                    who,
                    name=name,
                    history=history,
                    recent=previous,
                    generate=generate,
                    measure=measure,
                    context_limit=context_limit,
                    relationship=relationship,
                    intention=intention["activity"]
                    if intention
                    else "Ask where " + observed["missing_object"] + " was last seen"
                    if observed.get("missing_object")
                    else None,
                    feedback=topic_feedback,
                    select=selector,
                )
            appraisal = semantic_appraisal(answer) if answer else None
            with self.condition:
                if not still_present():
                    outcome = "interrupted"
                    return
                if not answer:
                    outcome = topic_feedback.get("outcome", "quiet")
                    return
                cmd = dict(
                    seq=self.counter + 1,
                    id=event,
                    turn=event,
                    text=answer,
                    recipient=recipient,
                )
                cmd["speech_kind"] = kind
                if channel:
                    cmd["channel"] = channel
                from quinella_encounters import (
                    communicated_invitation,
                    partner_intention,
                )

                offer = None
                if intention and partner_intention(intention["activity"]):
                    if not self.delivery.scenes.eligible(session, [recipient]):
                        outcome = "listener has not opted in"
                        return
                    actor = self.scene_resident(session)
                    with self.delivery.connection() as db:
                        current = self.delivery.scenes.current(
                            db, session, actor, recipient
                        )
                    if current and current["state"] in {
                        "declined",
                        "stopped",
                        "paused",
                    }:
                        outcome = "withdrawn"
                        return
                    if (
                        topic_feedback.get("speech_act") != "discussion"
                        and communicated_invitation(intention["activity"], answer)
                        and (
                            not current
                            or current["state"] not in {"sending", "proposed", "agreed"}
                        )
                    ):
                        offer = {"actor": actor}
                cmd["seq"] = self.delivery.offer_initiative(
                    session, event, who or "@self", recipient, cmd, scene=offer
                )
                if intention:
                    intention.update(
                        topic_feedback, words=answer, sequence=cmd["seq"], turn_id=event
                    )
                if offer:
                    self.shared_scene = self.delivery.scenes.latest(
                        session, self.scene_resident_id()
                    )
                self.counter = max(self.counter, cmd["seq"])
                self.out.append(cmd)
                if listener:
                    self.opportunities.offered(
                        recipient, time.monotonic(), self.opportunities.scene(frame)
                    )
                else:
                    self.opportunities.spoke_aloud(frame, time.monotonic())
                outcome = "spoken"
                self.recent.append(
                    dict(
                        kind="initiative" if listener else "self talk",
                        channel=channel,
                        text=answer,
                        listener=who,
                        recipient=recipient,
                        turn_id=event,
                        focus_episode=focus["episode"] if focus else None,
                        planned_activity=intention["activity"] if intention else None,
                        offered_shared_activity=bool(offer),
                        topic_evidence=dict(topic_feedback),
                        draft_seconds=list(draft_seconds),
                        provider_timings=list(provider_timings),
                        speech_source="checkpoint",
                        tick=self.frame["tick"],
                    )
                )
                self.connectome.language_event(appraisal, "speech")
                self.frame["neuro"] = {
                    **self.frame.get("neuro", {}),
                    **self.connectome.readout(),
                }
                self.condition.notify_all()
            with self.lock:
                resident = Resident.load(self.state)
                receipt = resident.record_speech(
                    None,
                    None,
                    answer,
                    self.endpoint.model if self.endpoint else "Cardinal-M",
                )
                from cardinal_regulation import regulation_state
                from cardinal_desire import social_motivation

                receipt.update(
                    initiated_with=who,
                    recipient=recipient,
                    initiative_event=event,
                    conversation_version=CONVERSATION_VERSION,
                    physiology=dict(regulation_state(frame) or {}),
                )
                receipt.update(
                    speech_kind=kind,
                    channel=channel,
                    draft_seconds=list(draft_seconds),
                    provider_timings=list(provider_timings),
                )
                if focus:
                    receipt["focus_episode"] = focus["episode"]
                if intention:
                    receipt["planned_activity"] = intention["activity"]
                if topic_feedback:
                    receipt["topic_evidence"] = dict(topic_feedback)
                if bond := social_motivation(frame.get("neuro", {}), relationship):
                    receipt["adult_social_motivation"] = bond
                resident.save(self.state)
        except Exception as error:
            with self.condition:
                if outcome == "spoken":
                    self.recent.append(
                        dict(
                            kind="initiative feedback error",
                            listener=who,
                            text=str(error)[:180],
                        )
                    )
                elif not still_present():
                    outcome = "interrupted"
                else:
                    outcome = "unavailable"
                    self.recent.append(
                        dict(
                            kind="initiative unavailable",
                            listener=who,
                            text=str(error)[:180],
                        )
                    )
        finally:
            INFERENCE_WORKLOAD.reset(workload)
            with self.condition:
                if intention and intention.get("state") == "considering":
                    intention.update(topic_feedback)
                    intention["state"] = (
                        "ready"
                        if outcome in ("interrupted", "cooldown", "unavailable")
                        else (
                            "delivered"
                            if self.last_ack >= intention["sequence"]
                            else "queued"
                        )
                        if outcome == "spoken"
                        else outcome
                    )
                if self.initiative_task == event:
                    self.initiative_task = None
                    if listener and outcome in ("quiet", "unavailable"):
                        self.opportunities.next_attempt = (
                            time.monotonic() + self.opportunities.reconsider_seconds
                        )
                    self.initiative_status = dict(
                        state=outcome,
                        listener=who,
                        kind=kind,
                        channel=channel,
                        tick=self.frame.get("tick"),
                        draft_seconds=list(draft_seconds),
                        draft_checks=topic_feedback.get("draft_checks", []),
                    )
                    self.condition.notify_all()

    def enqueue(
        self,
        session,
        kind,
        text,
        speaker=None,
        recipient=None,
        gesture=None,
        food_context=None,
    ):
        with self.condition:
            if kind == "plan" and (
                self.endpoint is not None or self.stream is cardinal_stream
            ):
                if self.background_plan or self.stopping:
                    return
                self.background_plan = True
                epoch = self.interrupt
                frame = dict(self.frame)
                focus = held_focus(frame.get("neuro", {}).get("open_imagination"))
                if focus:
                    self.focus_planning = dict(
                        episode=focus["episode"], state="queued", tick=frame["tick"]
                    )

                def propose():
                    try:
                        self.speak_stream(
                            session,
                            frame,
                            text,
                            None,
                            "plan",
                            time.monotonic(),
                            epoch,
                            None,
                            None,
                        )
                    except (OSError, ValueError, RuntimeError) as error:
                        with self.condition:
                            self.recent.append(
                                dict(kind="plan unavailable", text=str(error)[:160])
                            )
                            if (
                                focus
                                and self.focus_planning.get("episode")
                                == focus["episode"]
                            ):
                                self.focus_planning.update(
                                    state="retrying", detail=str(error)[:120]
                                )
                                self.next_scene_retry = time.monotonic() + 3
                    finally:
                        with self.condition:
                            self.background_plan = False

                threading.Thread(
                    target=propose, name="resident-idle-plan", daemon=True
                ).start()
                return
            if kind in ("injury", "ambient", "plan") and any(
                item[1] == kind for item in self.pending
            ):
                return
            if kind in ("chat", "injury"):
                self.interrupt += 1
            self.pending.append(
                (
                    session,
                    kind,
                    text,
                    speaker,
                    time.monotonic(),
                    recipient,
                    gesture,
                    food_context,
                )
            )
            self.condition.notify_all()

    def accept_frame(self, req):
        session = str(uuid.UUID(req["session"]))
        tick = int(number(req["tick"], 0, 2**53 - 1, "game tick"))
        ack = int(number(req.get("ack", 0), 0, 2**53 - 1, "command acknowledgement"))
        world_id = str(uuid.UUID(req["world_id"])) if req.get("world_id") else None
        if world_id is None and self.paper_world is not None:
            world_id = legacy_paper_world_id(self.paper_world, session)
        frame = dict(
            tick=tick,
            place=str(req["place"])[:90],
            body=str(req.get("body", "Cardinal"))[:64],
            day=req["day"] is True,
            rain=req["rain"] is True,
            mara=req["mara"] is True,
            players=int(number(req["players"], 0, 1000, "nearby player count")),
            food=number(req.get("food", 20), 0, 20, "food"),
            health=number(req["health"], 0, 100000, "health"),
        )
        frame["position"] = [
            round(number(req[axis], -30000000, 30000000, axis), 2)
            for axis in ("x", "y", "z")
        ]
        if req.get("teleported") is True or req.get("respawned") is True:
            frame["movement_break"] = True
        if req.get("roleplay_profile") in ("lotc", "fables"):
            frame["roleplay_profile"] = req["roleplay_profile"]
            frame["conversation_active"] = bool(
                req.get("remote_account") and req.get("conversation_active") is True
            )
            if req.get("remote_account") and isinstance(
                req.get("roleplay_persona"), dict
            ):
                frame["roleplay_persona"] = {
                    key: str(req["roleplay_persona"][key])[:64]
                    for key in ("name", "race")
                    if isinstance(req["roleplay_persona"].get(key), str)
                }
                journey = req.get("journey")
                if isinstance(journey, dict) and journey.get("destination"):
                    frame["journey"] = {
                        k: str(journey[k])[:150]
                        for k in ("destination", "realm", "state", "detail")
                        if isinstance(journey.get(k), str)
                    }
                    frame["journey"].update(
                        {
                            k: int(number(journey[k], 0, 60000000, k))
                            for k in ("remaining", "initial", "closest")
                            if journey.get(k) is not None
                        }
                    )
                    for k in ("waypoint", "landing", "arrival"):
                        if point := block_position(journey.get(k)):
                            frame["journey"][k] = list(point)
        if isinstance(req.get("pose"), dict):
            frame["pose"] = {
                k: round(number(req["pose"][k], -1000000, 1000000, k), 3)
                for k in ("head_yaw", "body_yaw", "pitch", "speed", "stride")
                if k in req["pose"]
            }
        if isinstance(req.get("navigation"), dict):
            n = req["navigation"]
            frame["navigation"] = dict(
                request=int(number(n.get("request", 0), 0, 2**53 - 1, "walk request")),
                state=str(n.get("state", "idle"))[:20],
                goal=str(n.get("goal", ""))[:32],
                range=number(n.get("range", -1), -1, 100000, "target range"),
                progress=number(n.get("progress", 0), 0, 100000, "walk progress"),
                traveled=number(n.get("traveled", 0), 0, 100000, "distance walked"),
            )
        if isinstance(req.get("legs"), dict) and req.get("body_type") == "player":
            legs = req["legs"]
            frame["legs"] = dict(
                grounded=legs.get("grounded") is True,
                striding=legs.get("striding") is True,
                vertical=number(legs["vertical"], -128, 128, "vertical displacement"),
                landing=number(legs["landing"], 0, 1, "landing"),
                phase=number(legs["phase"], 0, 2 * math.pi + 0.0001, "leg phase"),
                footfalls=int(number(legs["footfalls"], 0, 2**53 - 1, "footfalls")),
            )
        frame.update(
            version=str(req.get("version", ""))[:24],
            underfoot=str(req.get("underfoot", ""))[:65],
            body_type=str(req.get("body_type", ""))[:25],
            ahead=str(req.get("ahead", ""))[:65],
            light=int(
                number(
                    req.get("light", 15 if frame["day"] else 0), 0, 15, "local light"
                )
            ),
            biome_heat=number(req.get("biome_heat", 0.8), -3, 4, "biome heat"),
            wet=req.get("wet") is True,
            sheltered=req.get("sheltered") is True,
            precipitation=req.get("precipitation", "rain" if frame["rain"] else "none"),
        )
        if frame["precipitation"] not in ("none", "rain", "snow"):
            raise ValueError("Unknown precipitation")
        if world_id:
            frame["world_id"] = world_id
        if req.get("remote_account"):
            frame["account_name"] = req["remote_account"]
            frame["account_id"] = req["remote_profile_id"]
            frame["transport"] = "multiplayer client"
            frame["chat_mode"] = req.get("chat_mode", "companion")
            frame["companion"] = req.get("companion", "")
            frame["within_earshot"] = int(
                number(
                    req.get("within_earshot", frame["players"]),
                    0,
                    1000,
                    "players in earshot",
                )
            )
        frame["avatars"] = [clean_avatar(a) for a in req.get("avatars", [])[:4]]
        frame["audible_ids"] = [
            s
            for s in (req.get("audible_ids") or [])[:32]
            if isinstance(s, str) and re.fullmatch(r"[0-9a-fA-F-]{36}", s)
        ]
        if "audible_ids" in req and not frame.get("account_name"):
            frame["within_earshot"] = len(frame["audible_ids"])
        if fix := block_position(req.get("fixation")):
            frame["fixation"] = fix
        frame["opportunities"] = [
            {"kind": t["kind"], "name": t["name"], "handle": t["handle"]}
            for t in req.get("opportunities", [])[:3]
            if isinstance(t, dict)
            and t.get("kind") in ("entity", "block")
            and re.fullmatch(r"[a-z0-9_]{1,64}", str(t.get("name", "")))
            and re.fullmatch(r"[eb]:[a-zA-Z0-9:_-]{1,116}", str(t.get("handle", "")))
        ]
        frame["surroundings"] = [
            x
            for x in req.get("surroundings", [])[:5]
            if isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9 ._-]{1,95}", x)
        ]
        if "objects" in req:
            frame["searchable_food"] = [
                n
                for n in req.get("searchable_food", [])[:12]
                if isinstance(n, str) and re.fullmatch(r"[a-z0-9_]{1,64}", n)
            ]
            frame["objects"] = [
                dict(
                    kind="cake",
                    position=[
                        int(number(o[a], -30000000, 30000000, a))
                        for a in ("x", "y", "z")
                    ],
                    bites=int(number(o["bites"], 0, 6, "cake bites")),
                    distance=number(o["distance"], 0, 8, "object range"),
                    support=str(o.get("support", ""))[:64],
                )
                for o in req["objects"][:4]
                if o.get("kind") == "cake"
            ]
        if isinstance(req.get("table_action"), dict):
            a = req["table_action"]
            frame["table_action"] = dict(
                request=int(number(a["request"], 0, 2**53 - 1, "table request")),
                state=str(a["state"])[:24],
                bites_before=int(number(a["bites_before"], -1, 7, "cake before")),
                bites_after=int(number(a["bites_after"], -1, 7, "cake after")),
                food_before=int(number(a["food_before"], 0, 20, "hunger before")),
                food_after=int(number(a["food_after"], 0, 20, "hunger after")),
            )
            receipt = frame["table_action"]
            receipt.update(
                used=a.get("used") is True,
                stat_delta=int(
                    number(a.get("stat_delta", 0), 0, 100, "cake statistic")
                ),
                target_source=str(a.get("target_source", ""))[:16],
            )
            if all(k in a for k in ("x", "y", "z")):
                receipt["position"] = [
                    int(number(a[k], -30000000, 30000000, k)) for k in ("x", "y", "z")
                ]
        if isinstance(req.get("life"), dict):
            life = req["life"]
            frame["life"] = dict(
                posture=str(life.get("posture", "standing"))[:20],
                postures_available=life.get("postures_available") is True,
            )
            if isinstance(life.get("season"), str):
                frame["life"]["season"] = life["season"][:20]
            if isinstance(life.get("temperature_c"), (int, float)):
                frame["life"]["temperature_c"] = number(
                    life["temperature_c"], -300, 300, "local temperature"
                )
        if isinstance(req.get("player_action"), dict):
            a = req["player_action"]
            frame["tab_listed"] = req.get("tab_listed") is True
            frame["player_action"] = {
                k: str(a.get(k, ""))[:200]
                for k in ("state", "verb", "detail", "held", "menu")
            }
            frame["player_action"].update(
                request=int(number(a.get("request", 0), 0, 2**53 - 1, "action id")),
                hotbar=int(number(a.get("hotbar", 1), 1, 9, "hotbar")),
                sneaking=a.get("sneaking") is True,
            )
            body = frame["player_action"]
            receive_items(body, a)
            if isinstance(a.get("water_access"), dict):
                body["water_access"] = {
                    key: a["water_access"].get(key) is True
                    for key in ("bottle", "remembered", "reachable")
                }
            body["consumables"] = [
                name
                for name in a.get("consumables", [])[:36]
                if isinstance(name, str) and re.fullmatch(r"[a-z0-9_]{1,64}", name)
            ]
            if "count_before" in a:
                for key in ("count_before", "count_after", "stat_delta"):
                    body[key] = int(number(a.get(key, 0), 0, 5000, key))
        if frame["sheltered"]:
            frame["biome"] = frame["place"]
            frame["place"] = (
                None if frame.get("account_name") else estate_room(frame["position"])
            ) or "sheltered area"
        if "head_yaw" in frame.get("pose", {}):
            # Read the same injury and social state used by game events and dialogue.
            # Project it to this tick without advancing the durable clock a second time.
            with self.lock:
                body = Resident.load(self.state)
            game_clock(body, session, tick)
            frame["interoception"] = dict(
                injury=body.brain.injury.summary(),
                affect=body.brain.affect.summary(),
                appraisal=body.brain.affect.appraisal.tolist(),
            )
        now = time.monotonic()
        with self.condition:
            new = session != self.session or now - self.seen_at >= 12
            if session == self.session and self.frame and tick < self.frame["tick"]:
                return {"commands": []}
            visual_key = (
                session,
                json.dumps(
                    [
                        {k: v for k, v in a.items() if k != "distance"}
                        for a in frame["avatars"]
                    ],
                    sort_keys=True,
                ),
            )
            sight_changed = visual_key != self.visual_key
            changed_session = session != self.session
            if changed_session:
                self.fieldwork.session_changed()
                self.pointing = {}
                self.pending.clear()
                self.heard_events.clear()
                self.neural_pulses.clear()
                self.out.clear()
                self.last_ack = -1
                self.next_checkpoint = 0
                self.last_sound = {}
                self.motor = {}
                self.plan = {}
                self.planned_speech = {}
                self.shared_scene = {}
                self.next_plan = now + 55.0
                self.opportunities = ConversationOpportunities(
                    self.opportunities.outgoing
                )
                self.initiative_task = None
                self.initiative_status = {"state": "waiting"}
                self.greetings = {}
                self.last_position = None
                self.last_contact = -100000
                self.listener = ""
                self.last_outfit_remark = -10000
                self.walk_goal = {}
                self.stay_until = -1
                self.table_command = {}
                self.food_focus = {}
                self.meal_tick = -10000
                self.hand_command = {}
                self.last_drink_attempt = -1000
                self.shared_attention = {}
                self.autonomous_target = None
                self.last_autonomous_tick = -10000
                self.attempted_targets.clear()
                self.movement_history.clear()
                self.encounter_anger = 0.0
                self.interrupt += 1
            self.delivery.enter_world(session, world_id)
            self.fieldwork.enter(world_id or session)
            rawscan = req.get("retina") or {}
            scan = None
            if isinstance(rawscan, dict) and isinstance(rawscan.get("rgb"), str):
                import base64, binascii

                try:
                    scan = {
                        "rgb": base64.b64decode(rawscan["rgb"][:2048], validate=True)
                    }
                except (ValueError, binascii.Error):
                    pass
            self.fieldwork.observe(
                frame, req.get("sight_blocks"), req.get("demonstrations"), scan
            )
            frame["fieldwork"] = self.fieldwork.snapshot()
            focus = req.get("aim_feedback")
            if (
                isinstance(focus, dict)
                and focus.get("id") == self.pointing.get("gesture")
                and self.pointing
            ):
                for key in ("orient_ms", "first_words_ms", "speech_ms"):
                    if isinstance(focus.get(key), (int, float)) and focus[key] >= 0:
                        self.pointing[key] = round(focus[key])
                sight = self.fieldwork.visible.get(
                    block_position(self.pointing["position"])
                )
                if sight and "orient_ms" in self.pointing:
                    self.pointing["observed_block"] = sight[0]
            meal = frame.get("table_action", {})
            old_meal = self.frame.get("table_action", {})
            hand = frame.get("player_action", {})
            witness = None
            old_hand = self.frame.get("player_action", {})
            if verified_item(hand) and (
                hand.get("request") != old_hand.get("request")
                or not verified_item(old_hand)
            ):
                self.meal_tick = tick
                if hand["request"] == self.hand_command.get("id"):
                    witness = dict(
                        **hand,
                        name=hand.get("item", {}).get("name") or hand["detail"],
                        speaker=self.hand_command.get("speaker"),
                        session=session,
                        tick=tick,
                    )
                    witness.update(
                        food_before=self.hand_command.get("food_before"),
                        food_after=frame["food"],
                    )
            if verified_bite(meal) and (
                meal.get("request") != old_meal.get("request")
                or old_meal.get("state") != "ate"
            ):
                self.meal_tick = tick
                bound = self.table_command.get("position")
                if meal["request"] == self.table_command.get("id") and (
                    bound is None or meal["position"] == bound
                ):
                    witness = dict(
                        **meal,
                        name=self.table_command.get("name"),
                        speaker=self.table_command.get("speaker"),
                        session=session,
                        tick=tick,
                    )
            frame["meal_relief"] = (
                max(0.0, 1 - (tick - self.meal_tick) / 80)
                if tick >= self.meal_tick
                else 0.0
            )
            if self.last_sound and 0 <= tick - self.last_sound["tick"] < 100:
                frame["sound"] = dict(self.last_sound)
            if self.shared_scene:
                from quinella_encounters import shared_proximity

                proximity = shared_proximity(
                    self.shared_scene, frame["avatars"], time.time()
                )
                if proximity:
                    frame["scene_proximity"] = proximity
            if self.connectome and "head_yaw" in frame.get("pose", {}):
                remote_eye = req.get("eye_png") or req.get("eye_jpeg")
                if (
                    frame.get("account_name")
                    and remote_eye
                    and self.connectome.direct_imagery
                ):
                    from minecraft.remote_body import client_eye

                    exposure = client_eye(remote_eye, frame["position"], frame["pose"])
                    if exposure:
                        self.connectome.open_imagination.submit_eye(
                            session, tick, *exposure
                        )
                if (
                    not frame.get("account_name")
                    and getattr(self, "camera", None)
                    and self.connectome.direct_imagery
                ):
                    exposure = self.camera.frame(
                        session, tick, frame["position"], frame["pose"]
                    )
                    if exposure:
                        self.connectome.open_imagination.submit_eye(session, *exposure)
                if isinstance(req.get("retina"), dict):
                    self.connectome.visual.receive_scan(
                        session,
                        tick,
                        req["retina"],
                        calibrate=not self.connectome.direct_imagery,
                    )
                frame["neuro"] = self.connectome.frame(session, frame)
                self.process_hydration(frame)
                if witness:
                    command = (
                        self.hand_command
                        if verified_item(witness)
                        else self.table_command
                    )
                    prior = command.get("valence_before")
                    measured = frame["neuro"].get("regulation", {}).get("valence")
                    change = (
                        measured - prior
                        if measured is not None and prior is not None
                        else None
                    )
                    self.connectome.imagination.food.observe(
                        witness, frame["place"], change
                    )
            if (
                self.table_command.get("source") == "plan"
                and meal.get("request") == self.table_command["id"]
                and meal.get("state") in FINISHED
            ):
                self.connectome.action_result(verified_bite(meal), meal["state"])
                self.recent.append(
                    dict(
                        kind="native action feedback",
                        source="plan",
                        verb="eat",
                        outcome=meal["state"],
                        tick=tick,
                    )
                )
                self.table_command = {}
        if witness:
            with self.lock:
                resident = Resident.load(self.state)
                if (
                    resident.last_meal.get("request") != witness["request"]
                    or resident.last_meal.get("session") != session
                ):
                    resident.last_meal = witness
                    resident.remember(
                        "You ate some "
                        + (witness["name"] or "food").replace("_", " ")
                        + ".",
                        0.65,
                    )
                    resident.save(self.state)
        if sight_changed:
            with self.lock:
                resident = Resident.load(self.state)
                result = observe(resident, frame["avatars"])
                frame["recognition"] = result
                game_clock(resident, session, tick)
                resident.brain.sense(game_senses(resident, frame))
                if any(a["detail"] == "clear" for a in frame["avatars"]):
                    resident.save(self.state)
            with self.condition:
                self.visual_key, self.visual_result, self.visual_tick = (
                    visual_key,
                    result,
                    tick,
                )
        with self.condition:
            frame["recognition"] = (
                self.visual_result
                if tick - self.visual_tick < 180
                else [{**r, "changes": [], "novelty": 0.05} for r in self.visual_result]
            )
            if session == self.session:
                movement = measured_movement(self.frame, frame, now - self.seen_at)
                if movement is not None:
                    frame["measured_movement"] = movement
            self.session, self.frame, self.seen_at = session, frame, now
            if changed_session:
                waiting, ready = self.delivery.recover(session, ack)
                self.out.extend(ready)
                self.counter = max([self.counter, ack, *[c["seq"] for c in ready]])
                recorded = {}
                if waiting:
                    with self.lock:
                        memory = Resident.load(self.state)
                    recorded = {
                        r["chat_event"]: memory.dialogue[i][1]
                        for i, r in memory.speech_receipts.items()
                        if r.get("chat_event") and 0 <= i < len(memory.dialogue)
                    }
                for (
                    event,
                    who,
                    recipient,
                    question,
                    received,
                    context,
                    status,
                ) in waiting:
                    if event in recorded:
                        self.counter += 1
                        command = dict(
                            seq=self.counter,
                            id=event,
                            turn=event,
                            text=recorded[event],
                            recipient=recipient,
                        )
                        if channel := json.loads(context or "{}").get("channel"):
                            command["channel"] = channel
                        self.delivery.finish(session, event, command)
                        self.out.append(command)
                        continue
                    if status == "physical":
                        self.delivery_notice(
                            session,
                            event,
                            recipient,
                            "The controller restarted during an action. Check its outcome before requesting it again.",
                            channel=json.loads(context or "{}").get("channel"),
                        )
                        continue
                    data = json.loads(context)
                    self.pending.append(
                        (
                            session,
                            "chat",
                            question,
                            who,
                            time.monotonic() - max(0, time.time() - received),
                            recipient,
                            data.get("gesture"),
                            data,
                        )
                    )
                if waiting:
                    self.condition.notify_all()
            nav = frame.get("navigation", {})
            if self.walk_goal and nav.get("request") == self.walk_goal["id"]:
                self.walk_goal.update(
                    report=dict(nav),
                    report_tick=tick,
                    report_position=frame["position"],
                )
                if nav["state"] == "arrived":
                    self.walk_goal["at_goal"] = True
                    if not self.walk_goal.get("follow"):
                        self.walk_goal["done"] = True
                if self.walk_goal.get("follow"):
                    companion = next(
                        (
                            p
                            for p in frame["avatars"]
                            if p.get("name", "").casefold()
                            == self.walk_goal["who"].casefold()
                        ),
                        None,
                    )
                    if companion:
                        self.walk_goal["expires"] = tick + 1200
                        if (
                            self.walk_goal.get("at_goal")
                            and companion["distance"]
                            > self.motor.get("space", 2.3) + 1.4
                        ):
                            self.walk_goal.update(
                                id=max(tick + 1, self.walk_goal["id"] + 1),
                                at_goal=False,
                                report={},
                            )
            self.condition.notify_all()
            self.counter = max(self.counter, ack)
            if ack > self.last_ack:
                self.delivery.acknowledge(session, ack)
                if (
                    self.planned_speech.get("state") == "queued"
                    and ack >= self.planned_speech["sequence"]
                ):
                    self.planned_speech["state"] = "delivered"
                if self.last_ack < 0 or self.shared_scene.get("state") == "sending":
                    self.shared_scene = self.delivery.scenes.latest(
                        session, self.scene_resident_id()
                    )
                self.last_ack = ack
            while self.out and self.out[0]["seq"] <= ack:
                self.out.popleft()
            commands = list(self.out)
            observation = (
                frame["place"],
                frame["day"],
                frame["precipitation"],
                frame["players"] > 0,
            )
            ambient = new or (
                observation != self.last_observation and now >= self.next_ambient
            )
            if ambient:
                self.next_ambient = now + 90
                self.last_observation = observation
            preview = dict(self.active_speech)
            if preview.get("question"):
                preview["has_words"] = bool(preview.get("text"))
                subject = preview["question"]
                if len(subject) > 36:
                    subject = subject[:35].rstrip() + "…"
                preview["text"] = (
                    "Replying to “" + subject + "”  ·  " + (preview.get("text") or "…")
                )
            checkpoint = tick >= self.next_checkpoint
            if checkpoint:
                self.next_checkpoint = tick + 100
                circuit_state = (
                    self.connectome.save_dynamic()
                    if self.connectome and frame.get("neuro")
                    else None
                )
                stamp = (
                    session,
                    frame["light"] // 3,
                    frame["precipitation"],
                    frame["biome_heat"],
                    frame["sheltered"],
                    frame["wet"],
                    frame["mara"],
                    frame["players"] > 0,
                    frame["food"],
                    bool(frame.get("sound")),
                )
                changed = stamp != self.sense_stamp
                self.sense_stamp = stamp
            motor_due = (
                frame["body_type"] == "player"
                and tick >= self.motor.get("tick", -200) + 12
            )
            dream = frame.get("neuro", {}).get("open_imagination") or {}
            revision = imagination_revision(dream) if dream.get("manual") else None
            episode = dream.get("id") if dream.get("controller_focus") else None
            if episode != self.audience_episode:
                if (
                    self.planned_speech.get("episode") is not None
                    and self.planned_speech["episode"] != episode
                ):
                    self.planned_speech["state"] = "superseded"
                self.audience_episode = episode
                self.considered_listeners.clear()
            listeners = (
                {a["id"] for a in listeners_in_reach(frame)}
                if episode is not None
                else set()
            )
            attempt = (revision, tuple(sorted(listeners)))
            private_planning = (
                not frame.get("account_name") or frame.get("chat_mode") == "companion"
            )
            reconsider = (
                private_planning
                and revision is not None
                and (
                    self.last_planned_scene != revision
                    or bool(listeners - self.considered_listeners)
                )
                and (attempt != self.last_scene_attempt or now >= self.next_scene_retry)
            )
            held_due = bool(reconsider and dream.get("controller_focus"))
            if (
                self.planned_speech.get("state") in {"ready", "considering"}
                and now < self.planned_speech["expires"]
            ):
                held_due = False
                reconsider = False
            plan_due = (
                frame["body_type"] == "player"
                and (
                    held_due
                    or (
                        not self.active_speech
                        and not self.pending
                        and not self.initiative_task
                    )
                )
                and not self.background_plan
                and not (
                    self.planned_speech.get("state") in {"ready", "considering"}
                    and now < self.planned_speech["expires"]
                )
                and (
                    reconsider
                    or (now >= self.next_plan and tick - self.last_contact > 900)
                )
            )
            if plan_due:
                self.next_plan = now + (55 if frame.get("avatars") else 600)
            quiet = tick - self.last_contact > 1200
            walk_goal = dict(self.walk_goal)
            new_outfit = (
                quiet
                and sight_changed
                and any(r.get("changes") for r in frame["recognition"])
                and tick - self.last_outfit_remark > 2400
            )
            if new_outfit:
                self.last_outfit_remark = tick
            newcomer = next(
                (
                    a
                    for a in frame["avatars"]
                    if a.get("name") and sight_changed and a["id"] not in self.greetings
                ),
                None,
            )
            if newcomer:
                self.greetings[newcomer["id"]] = tick
                self.next_plan = max(self.next_plan, now + 15.0)
                if not held_due:
                    plan_due = False
        if checkpoint:
            with self.lock:
                r = Resident.load(self.state)
                if (
                    changed
                    or frame["body_type"] == "player"
                    or r.brain.injury.signal > 0.0001
                ):
                    r.update_connectome(circuit_state)
                    game_clock(r, session, tick)
                    r.brain.sense(game_senses(r, frame))
                    r.save(self.state)
        if motor_due:
            with self.lock:
                r = Resident.load(self.state)
            game_clock(r, session, tick)
            r.brain.sense(game_senses(r, frame))
            people = sorted(
                (a for a in frame["avatars"] if a["detail"] == "clear"),
                key=lambda a: (a.get("name") != self.listener, a["distance"]),
            )
            visible = people[0] if people else None
            with self.condition:
                scene = dict(self.shared_scene)
                opening_to = (
                    self.initiative_status.get("listener")
                    if self.initiative_task
                    else None
                )
                sociable = (
                    frame.get("chat_mode") not in ("replies", "companion")
                    and self.opportunities.outgoing > 0.0
                )
                recent_people = self.opportunities.within_reach(
                    people, frame.get("audible_ids", ()), now
                )
                noticed = (
                    self.opportunities.noticing(recent_people, now)
                    if sociable
                    else None
                )
                scan = (
                    self.opportunities.scan_bearing(frame, now)
                    if sociable and not noticed
                    else None
                )
            proximity = frame.get("scene_proximity")
            sharing = bool(
                proximity
                and proximity["id"] == scene.get("id")
                and scene["state"] == "agreed"
            )
            choice = self.plan.get("action", "observe")
            src = "activity planner" if self.plan else "neural attention"
            pos = (frame["position"][0], frame["position"][2])
            if self.last_position is None or math.dist(pos, self.last_position) > 0.5:
                self.still_since = tick
                self.last_position = pos
            mood = r.brain.affect.summary()
            rapport = (
                r.relationships.get(visible["name"].casefold(), {}).get("rapport", 0.0)
                if visible
                else 0.0
            )
            space = 2.3 + 1.45 * mood["unease"] - 0.42 * mood["warmth"] - 0.32 * rapport
            listening = bool(
                visible
                and visible.get("name") == self.listener
                and tick - self.last_contact < 360
            )
            if r.brain.injury.signal > 0.15:
                choice, src = "retreat", "injury reflex"
            elif tick < self.stay_until:
                choice, src = "rest", "heard stop request"
            elif (
                walk_goal and not walk_goal.get("done") and tick <= walk_goal["expires"]
            ):
                choice, src = "approach", "heard movement request"
            elif (
                self.active_speech.get("kind") == "chat"
                or tick - self.last_contact < 100
                or frame.get("conversation_active")
            ):
                choice, src = "listen", "attending to the speaker"
            elif opening_to:
                choice, src = "listen", "starting a conversation"
            elif noticed and not sharing:
                choice, src = "notice", "noticing a new player"
            elif scan is not None and not sharing:
                choice, src = "notice", "looking around for nearby company"
            elif visible and mood["unease"] > 0.3 and visible["distance"] < space:
                choice, src = "retreat", "personal space"
            elif sharing:
                visible = next(a for a in people if a["id"] == proximity["recipient"])
                choice, src = proximity["action"], "attending to scene partner"
            elif listening:
                choice, src = (
                    ("approach" if visible["distance"] > space + 1.2 else "listen"),
                    "conversation",
                )
            elif (
                visible
                and r.brain.population("social") > 0.55
                and (not self.plan or choice == "approach")
            ):
                choice = "approach" if visible["distance"] > space + 0.8 else "notice"
            elif choice == "approach":
                choice = "observe"
            if (
                not self.plan
                and not visible
                and src == "neural attention"
                and r.brain.population("novelty") > 0.34
            ):
                choice = "explore"
            if (
                choice in ("observe", "rest")
                and src in ("neural attention", "activity planner")
                and tick - self.still_since > 360
                and not listening
                and r.brain.injury.signal < 0.1
            ):
                choice, src = "explore", "exploration after rest"
            neuro = frame.get("neuro", {})
            regulation = neuro.get("regulation", {})
            offered_choice, offered_source = choice, src
            choice = motor_policy(
                choice, src, regulation, visible, self.motor.get("action")
            )
            social_motion = None
            if (
                visible
                and src in ("neural attention", "activity planner")
                and not self.plan.get("target")
                and choice
                in ("observe", "notice", "listen", "approach", "explore", "retreat")
            ):
                from cardinal_social_motion import choose as choose_social_motion

                social_motion = choose_social_motion(
                    regulation, visible["distance"], rapport, self.motor.get("action")
                )
                if social_motion:
                    choice, src = social_motion["choice"], "learned social motion"
            from cardinal_regulation import executive_motion

            executive = executive_motion(
                neuro,
                offered_choice,
                offered_source,
                visible,
                self.motor.get("action"),
                social_motion,
            )
            if executive:
                choice, src = executive["choice"], "hybrid executive"
            if src == "starting a conversation":
                choice = "listen"
            if src == "noticing a new player":
                choice = "notice"
            if src == "looking around for nearby company":
                choice = "notice"
            explicit = src == "heard movement request"
            decision = dict(
                seq=tick + 1,
                tick=tick,
                action=choice,
                source=src,
                until=tick + 100,
                walk_request=walk_goal["id"] if explicit else 0,
                pace=round(
                    max(
                        0.06,
                        min(
                            0.20,
                            0.095
                            + 0.053 * mood["curiosity"]
                            + 0.03 * mood["startle"]
                            + 0.026 * neuro.get("precentral", 0.0)
                            + 0.035 * regulation.get("exploration", 0)
                            + 0.02 * regulation.get("arousal", 0),
                        ),
                    ),
                    4,
                ),
                space=round(space - 0.24 * regulation.get("affiliation", 0), 3),
                regulation=regulation,
                look=min(
                    1.0,
                    mood["curiosity"]
                    + neuro.get("gaze_gain", 0.0)
                    + 0.12 * regulation.get("arousal", 0),
                ),
                tension=max(
                    mood["unease"],
                    0.8 * regulation.get("irritability", 0.0),
                    0.7 * regulation.get("nociception", 0.0),
                ),
                target=walk_goal["who"]
                if explicit
                else visible["name"]
                if visible
                else "",
                speaking=bool(preview.get("text")),
                social=round(r.brain.population("social"), 3),
                curiosity=round(r.brain.population("novelty"), 3),
            )
            if social_motion:
                decision["affective_choice"] = social_motion
            if executive:
                decision["executive"] = executive
            if r.brain.injury.signal < 0.1 and voluntary_action_ready(neuro):
                sustain_exploration(
                    decision, self.motor, offered_source, self.plan.get("tick"), visible
                )
            choice = decision["action"]
            bias = neuro.get("course_bias", 0.0) if choice == "explore" else 0.0
            decision.update(
                turn=10 * math.sin(tick / 110) + 5 * math.sin(tick / 49) + bias,
                connectome_turn=bias,
            )
            if src == "attending to scene partner":
                decision["scene_id"] = proximity["id"]
                if proximity["space"] is not None:
                    decision["space"] = proximity["space"]
            if src == "starting a conversation":
                decision["target"] = opening_to
            if src == "noticing a new player":
                decision["target"] = noticed
            if src == "looking around for nearby company":
                x, y, z = frame["position"]
                angle = math.radians(scan)
                decision["look_point"] = [
                    x - 4 * math.sin(angle),
                    y + 1.60,
                    z + 4 * math.cos(angle),
                ]
            if explicit:
                decision["language_intent"] = walk_goal.get("readout", {})
                if place := walk_goal.get("place"):
                    decision.update(target="estate:" + place, space=0.58)
                    guide = waypoint(place, frame["position"])
                    if guide:
                        decision["estate_route"] = guide
            thirst = (
                neuro.get("open_imagination", {})
                .get("felt_needs", {})
                .get("thirst", 0.0)
            )
            water = frame.get("player_action", {}).get("water_access")
            water_goal = bool(
                water is not None
                and thirst >= 0.6
                and not explicit
                and src not in ("heard stop request", "injury reflex")
            )
            journey = frame.get("journey", {})
            if (
                journey.get("remaining") is not None
                and journey.get("state") != "arrived"
                and offered_source
                in (
                    "neural attention",
                    "activity planner",
                    "exploration after rest",
                    "looking around for nearby company",
                )
                and choice in ("explore", "observe", "notice", "rest", "listen")
                and not water_goal
                and self.active_speech.get("kind") != "chat"
                and r.brain.injury.signal < 0.15
                and tick >= self.stay_until
            ):
                decision.update(
                    action="explore", source="realm journey", journey_travel=True
                )
            if water_goal:
                if water["bottle"] or water["reachable"]:
                    decision.update(
                        action="observe",
                        source="drinking water",
                        target="",
                        walk_request=0,
                    )
                elif water["remembered"]:
                    episode = neuro["open_imagination"]["id"]
                    decision.update(
                        action="approach",
                        source="seeking remembered water",
                        target="sensed:water",
                        walk_request=episode,
                        space=1.6,
                    )
                else:
                    decision.update(
                        action="explore",
                        source="searching for water",
                        target="",
                        walk_request=0,
                    )
            hand_target = None
            with self.condition:
                self.track_encounter(frame)
            if (
                frame.get("opportunities")
                and not water_goal
                and not explicit
                and src not in ("heard stop request", "injury reflex")
                and voluntary_action_ready(neuro)
            ):
                preference = (
                    self.plan.get("target")
                    if tick - self.plan.get("tick", -100000) < 1200
                    else None
                )
                with self.condition:
                    engagement = max(
                        float(self.active_speech.get("kind") == "chat"),
                        math.exp(-max(0, tick - self.last_contact) / 600.0),
                    )
                    hand_target, competition = choose_behavior(
                        neuro,
                        choice,
                        self.autonomous_opportunities(frame),
                        preference,
                        self.connectome.motor_experience,
                        frame.get("player_action", {}).get("held"),
                        engagement,
                    )
                decision["competition"] = competition
            with self.condition:
                if decision.get("source") == "attending to scene partner" and (
                    self.shared_scene.get("id") != decision["scene_id"]
                    or self.shared_scene.get("state") != "agreed"
                ):
                    decision.update(action="rest", target="", source="scene ended")
                report = frame.get("player_action", {})
                if (
                    not explicit
                    and not water_goal
                    and src not in ("heard stop request", "injury reflex")
                    and not self.table_command
                    and not sharing
                ):
                    forecast = getattr(
                        getattr(self.connectome, "visual", None), "forecast", None
                    )
                    override, placement = self.fieldwork.motor(
                        frame,
                        forecast,
                        not self.hand_command and report.get("state") != "busy",
                    )
                    if override:
                        decision.pop("journey_travel", None)
                        decision.update(override)
                        hand_target = None
                    if placement and not self.hand_command:
                        self.hand_command = placement
                if (
                    self.hand_command.get("source") == "lesson"
                    and not self.fieldwork.pending
                ):
                    self.hand_command = {}
                if session == self.session and self.frame.get("tick") == tick:
                    self.frame.setdefault("neuro", {})["imagination"] = (
                        self.connectome.predict_motion(
                            session, frame, decision["action"]
                        )
                    )
                self.motor = decision
                previous = self.hand_command
                if (
                    previous.get("source") == "attention"
                    and report.get("request") == previous["id"]
                ):
                    self.hand_command = {}
                if (
                    previous.get("source") in ("autonomous", "plan")
                    and report.get("request") == previous["id"]
                    and report.get("state") not in ("busy", "idle")
                ):
                    feedback = self.connectome.action_result(
                        report["state"] == "done",
                        report["state"],
                        previous.get("experience_key"),
                    )
                    self.recent.append(
                        dict(
                            kind="native action feedback",
                            target=previous.get("observed_target"),
                            source=previous["source"],
                            verb=previous["verb"],
                            outcome=report["state"],
                            detail=report.get("detail"),
                            tick=tick,
                            feedback=feedback,
                        )
                    )
                    self.hand_command = {}
                if not hand_target:
                    self.autonomous_target = None
                elif (
                    hand_target in self.autonomous_opportunities(frame)
                    and not self.hand_command
                    and not self.table_command
                    and report.get("state") != "busy"
                    and hand_target["handle"] != self.autonomous_target
                    and tick - self.last_autonomous_tick >= 24
                ):
                    self.autonomous_target = hand_target["handle"]
                    self.last_autonomous_tick = tick
                    self.attempted_targets[self.autonomous_target] = tick
                    key = motor_key(hand_target, report.get("held"))
                    self.hand_command = dict(
                        id=time.time_ns() // 1000,
                        verb=key[0],
                        arg=hand_target["name"],
                        observed_target=hand_target["handle"],
                        experience_key=key,
                        source="autonomous",
                    )
        considering = False
        if frame["body_type"] == "player":
            if not held_due or self.planned_speech.get("state") == "ready":
                considering = self.consider_conversation(session, frame)
        elif new_outfit:
            self.enqueue(session, "ambient", "A visible visitor's outfit changed.")
        elif (
            newcomer
            and quiet
            and newcomer["name"].casefold() not in self.known_speakers
        ):
            self.enqueue(session, "ambient", f"{newcomer['name']} came into view.")
        elif ambient:
            self.enqueue(session, "ambient", "The visible surroundings changed.")
        if plan_due and not considering:
            with self.condition:
                if (
                    not self.background_plan
                    and (held_due or (not self.pending and not self.active_speech))
                    and self.session == session
                ):
                    if reconsider:
                        self.last_scene_attempt = attempt
                        self.next_scene_retry = now + 12.0
                    self.enqueue(
                        session,
                        "plan",
                        "Choose your next personal action based on your body and what you can see.",
                    )
        with self.condition:
            table = dict(self.table_command)
            hands = dict(self.hand_command)
            watch = self.fieldwork.watch()
            if (
                self.pointing
                and "speech_ms" not in self.pointing
                and frame["tick"] - self.pointing.get("tick", frame["tick"]) < 180
            ):
                watch = [self.pointing["position"], *watch]
            return {
                "commands": commands,
                "speech": preview,
                "motor": dict(self.motor),
                "watch_sites": watch,
                **(
                    {"jev_attention": self.jev.enabled}
                    if frame.get("account_name")
                    else {}
                ),
                **({"table": table} if table else {}),
                **({"hands": hands} if hands else {}),
            }

    def sound(self, req):
        session = str(uuid.UUID(req["session"]))
        tick = int(number(req["tick"], 0, 2**53 - 1, "game tick"))
        with self.condition:
            if session != self.session or not self.frame:
                raise ValueError("Send the current game frame first")
            frame = dict(self.frame)
            if tick + 40 < frame["tick"]:
                return {"orient": False, "stale": True}
        with self.lock:
            r = Resident.load(self.state)
            game_clock(r, session, tick)
            signal = sound_response(r, frame, req)
            if signal["orient"] and signal["kind"] != "step":
                r.brain.affect.receive("novel sound", signal["strength"])
                r.remember(
                    f"You heard {SOUNDS[signal['kind']][0]} {signal['direction']} in {frame['place']}.",
                    signal["strength"],
                )
                r.save(self.state)
        with self.condition:
            if session == self.session and signal["strength"] > 0:
                self.last_sound = {**signal, "tick": tick}
                self.frame["sound"] = dict(self.last_sound)
        return signal

    def vision_probe(self, req):
        if req.get("session") != self.session or not self.frame:
            raise ValueError("Unknown game session")
        cases = req.get("cases", [])
        if not 1 <= len(cases) <= 8:
            raise ValueError("Expected visible test frames")
        with self.lock:
            r = Resident.load(self.state)
        rows = []
        for case in cases:
            avatars = [clean_avatar(x) for x in case["avatars"][:2]]
            view = {
                **self.frame,
                "avatars": avatars,
                "recognition": observe(r, avatars),
            }
            r.brain.sense(game_senses(r, view))
            rows.append(
                dict(
                    case=case["case"],
                    avatars=avatars,
                    recognition=view["recognition"],
                    social=r.brain.population("social"),
                    objects=r.brain.population("objects"),
                    novelty=r.brain.population("novelty"),
                    description=perceive(view),
                )
            )
        return {"cases": rows}

    def event(self, req, probe=False):
        session = str(uuid.UUID(req["session"]))
        event_id = str(uuid.UUID(req["id"]))
        tick = int(number(req["tick"], 0, 2**53 - 1, "game tick"))
        with self.condition:
            if self.session != session:
                raise ValueError("Send the current game frame first")
            frame = dict(self.frame)
        start = time.perf_counter()
        with self.lock:
            resident = Resident.load(self.state)
            if not probe and event_id in resident.processed:
                return resident.processed[event_id]
            game_clock(resident, session, tick)
            result = injury_response(resident, req, frame)
            if not probe and result["request_damage"] > 0:
                resident.processed[event_id] = result
                resident.save(self.state)
        result["handling_ms"] = round((time.perf_counter() - start) * 1000, 2)
        if not probe and result["input"] > 0:
            with self.condition:
                if req.get("recipient"):
                    self.attempted_targets.pop("e:" + str(req["recipient"]), None)
                if self.connectome:
                    self.connectome.touch = min(
                        1.0, self.connectome.touch + result["input"]
                    )
                    self.connectome.injury_event(result["input"])
                    if self.frame.get("neuro"):
                        self.frame["neuro"] = {
                            **self.frame["neuro"],
                            **self.connectome.readout(),
                        }
                self.recent.append(
                    dict(kind="injury", text=CAUSES[result["cause"]], **result)
                )
            actor = req.get("actor")
            recipient = (
                str(uuid.UUID(req["recipient"])) if req.get("recipient") else None
            )
            cue = (
                f"{actor} just hit you."
                if actor and result["cause"] == "hit"
                else "Bodily contact: " + CAUSES[result["cause"]] + "."
            )
            self.enqueue(session, "injury", cue, recipient=recipient)
        return result

    def track_encounter(self, frame):
        tick = frame["tick"]
        present = {t["handle"] for t in frame.get("opportunities", ())}
        present.update(
            "e:" + str(a["id"]) for a in frame.get("avatars", ()) if "id" in a
        )
        anger = frame.get("neuro", {}).get("emotions", {}).get("anger", 0.0)
        for target, last_seen in list(self.attempted_targets.items()):
            if tick - last_seen > 200 or anger - self.encounter_anger > 0.15:
                self.attempted_targets.pop(target)
            elif target in present:
                self.attempted_targets[target] = tick
        self.encounter_anger = anger
        speed = frame.get("pose", {}).get("speed", 0.0)
        if speed > 0.025:
            reading = dict(
                tick=tick,
                action=self.motor.get("action", "moving"),
                source=self.motor.get("source"),
                blocks_per_second=round(20 * speed, 2),
            )
            if (
                self.movement_history
                and self.movement_history[-1]["action"] == reading["action"]
            ):
                self.movement_history[-1] = reading
            else:
                self.movement_history.append(reading)

    def autonomous_opportunities(self, frame):
        """Keep the referent and its local supporting surface intact during a shared task."""
        tick = frame["tick"]
        positions = {
            tuple(f["position"])
            for f in self.food_focus.values()
            if f.get("position") and f.get("until", -1) >= tick
        }

        def block_position(handle):
            parts = handle.split(":")
            if (
                len(parts) == 6
                and parts[0] == "b"
                and all(p.lstrip("-").isdigit() for p in parts[2:5])
            ):
                return tuple(map(int, parts[2:5]))
            return None

        positions.update(
            p
            for tag, expiry in self.shared_attention.items()
            if expiry >= tick and (p := block_position(tag)) is not None
        )
        available = []
        for target in frame.get("opportunities", []):
            tag = target["handle"]
            if tag in getattr(self, "attempted_targets", {}):
                continue
            if self.shared_attention.get(tag, -1) >= tick:
                continue
            position = block_position(tag)
            if position is not None:
                x, y, z = position
                if (x, y, z) in positions:
                    continue
                if any(
                    y == py - 1 and (x - px) ** 2 + (z - pz) ** 2 <= 4
                    for px, py, pz in positions
                ):
                    continue
            available.append(target)
        return available

    def food_plan_option(self, frame, goal):
        """Resolve one private forecast into an available intention at the current decision tick."""
        if not goal or frame["food"] >= 20:
            return None
        name, source = goal["item"], goal["source"]
        label = name.replace("_", " ")
        hand = frame.get("player_action", {})
        if source == "inventory":
            item = next(
                (
                    i
                    for i in hand.get("items", [])
                    if i["name"] == name and i.get("consumable")
                ),
                None,
            )
            if item or ("items" not in hand and name in hand.get("consumables", [])):
                return (
                    (
                        "drink "
                        if item and item.get("use_animation") == "drink"
                        else "eat "
                    )
                    + label
                    + " from my inventory"
                )
        if source == "visible":
            position = goal.get("position")
            visible = any(
                o["kind"] == name and o["position"] == position
                for o in frame.get("objects", [])
            )
            shared = any(
                f.get("position") == position and f.get("until", -1) >= frame["tick"]
                for f in self.food_focus.values()
            )
            if visible and not shared:
                return "walk to the " + label + " and eat a portion"
        if source == "memory":
            return "look around for " + label
        return None

    def process_hydration(self, frame):
        """Select a drinking affordance using the measured drive. Accept one matching Paper receipt."""
        hand = frame.get("player_action", {})
        water = hand.get("water_access")
        if water is None:
            return
        dream = frame["neuro"].get("open_imagination", {})
        command = self.hand_command
        if (
            command.get("source") == "hydration"
            and hand.get("request") == command["id"]
            and hand.get("state") not in ("busy", "idle")
        ):
            kind = hand.get("detail")
            drank = (
                hand.get("verb") == "drink"
                and hand["state"] == "done"
                and (
                    kind == "water_source"
                    or (
                        kind == "water_bottle"
                        and hand.get("stat_delta", 0) > 0
                        and hand.get("count_before", 0) - hand.get("count_after", 0)
                        == 1
                    )
                )
            )
            if drank:
                receipt = dict(source=kind, request=command["id"], tick=frame["tick"])
                self.connectome.open_imagination.satisfy_thirst(
                    command["episode"], receipt
                )
                frame["neuro"]["open_imagination"] = (
                    self.connectome.open_imagination.snapshot()
                )
            self.recent.append(
                dict(
                    kind="water action",
                    outcome=hand["state"],
                    source=kind,
                    confirmed=drank,
                    tick=frame["tick"],
                )
            )
            self.hand_command = {}
            return
        if (
            dream.get("felt_needs", {}).get("thirst", 0.0) >= 0.6
            and (water["bottle"] or water["reachable"])
            and not self.hand_command
            and not self.table_command
            and hand.get("state") != "busy"
            and frame["tick"] >= self.stay_until
            and frame["tick"] - self.last_drink_attempt >= 40
        ):
            self.last_drink_attempt = frame["tick"]
            self.hand_command = dict(
                id=time.time_ns() // 1000,
                verb="drink",
                source="hydration",
                episode=dream["id"],
            )

    def enact_food_plan(self, frame, goal, choice):
        """Recheck the newest perception after inference. Only Paper can confirm eating."""
        if (
            self.food_plan_option(frame, goal) != choice
            or self.hand_command
            or self.table_command
            or frame["tick"] < self.stay_until
            or not voluntary_action_ready(frame.get("neuro", {}))
            or frame.get("player_action", {}).get("state") == "busy"
        ):
            return "observe"
        source, name = goal["source"], goal["item"]
        token = time.time_ns() // 1000
        affect = frame.get("neuro", {}).get("regulation", {}).get("valence")
        if source == "inventory":
            self.hand_command = dict(
                id=token,
                verb="eatheld",
                arg=name,
                source="plan",
                food_before=frame["food"],
                valence_before=affect,
            )
            for item in frame.get("player_action", {}).get("items", []):
                if item["name"] == name and item.get("consumable"):
                    self.hand_command.update(
                        item_slot=item["slot"], material=item["material"]
                    )
                    break
        elif source == "visible":
            self.table_command = dict(
                id=token,
                action="eat",
                name=name,
                position=goal["position"],
                target_source="sight",
                source="plan",
                valence_before=affect,
            )
        else:
            return "explore"
        return "observe"

    def hear(self, req):
        with self.hearing_lock:
            return self.accept_chat(req)

    def wait_for_speech(self, session, after, timeout=8.0):
        """Read the same durable outgoing queue as a frame. The game echo acknowledges delivery."""
        with self.condition:

            def ready():
                if self.session != session or self.stopping:
                    return True
                return next((cmd for cmd in self.out if cmd["seq"] > after), None)

            cmd = self.condition.wait_for(ready, timeout)
            return dict(cmd) if isinstance(cmd, dict) else None

    def scene_resident_id(self):
        return "resident:" + (self.endpoint.name if self.endpoint else "Cardinal-M")

    def scene_resident(self, session):
        model = self.endpoint.model if self.endpoint else "Cardinal-M"
        actor = self.scene_resident_id()
        if self.endpoint is None or getattr(self.endpoint, "adult_scenes", False):
            self.delivery.scenes.enroll_resident(session, actor, model)
        return actor

    def refresh_shared_scene(self, session):
        self.shared_scene = self.delivery.scenes.latest(
            session, self.scene_resident_id()
        )
        if self.motor.get("source") == "attending to scene partner" and (
            self.shared_scene.get("state") != "agreed"
            or self.shared_scene.get("id") != self.motor.get("scene_id")
        ):
            self.motor = {
                **self.motor,
                "action": "rest",
                "target": "",
                "source": "scene ended",
            }

    def scene_control(self, session, event, who, recipient, text):
        if not recipient:
            raise ValueError("Scene decisions require a Minecraft player identity")
        words = text.split(maxsplit=2)
        verb = words[1].casefold() if len(words) > 1 else "status"
        value = words[2].strip() if len(words) > 2 else ""
        if verb == "adult":
            verb = {"on": "join", "off": "leave"}.get(value.casefold(), "help")
            value = ""
        elif verb in {"join", "leave"}:
            verb = "help"
        model_binding = None
        if verb == "join":
            registry = self.state.with_suffix(".model-players.json")
            if registry.is_file():
                registration = json.loads(registry.read_text(encoding="utf8")).get(
                    recipient, {}
                )
                if registration.get("adult") is True and isinstance(
                    registration.get("checkpoint"), str
                ):
                    model_binding = registration["checkpoint"]
        with self.condition:
            if self.session != session:
                raise ValueError("Game session changed")
            near = any(a["id"] == recipient for a in listeners_in_reach(self.frame))
            resident = self.scene_resident(session)
            context, cmd = self.delivery.scene_command(
                session,
                event,
                who,
                recipient,
                text,
                resident,
                verb,
                value,
                near,
                self.counter + 1,
                model_binding,
            )
            if cmd:
                self.counter = cmd["seq"]
                self.out.append(cmd)
                if cmd.get("shared_scene"):
                    self.refresh_shared_scene(session)
                if (
                    cmd.get("shared_scene")
                    and verb in {"no", "leave", "pause", "stop"}
                    and (
                        self.planned_speech.get("recipient") == recipient
                        or self.initiative_status.get("listener") == who
                    )
                ):
                    self.interrupt += 1
                    if self.planned_speech.get(
                        "recipient"
                    ) == recipient and self.planned_speech.get("state") in {
                        "ready",
                        "considering",
                        "queued",
                    }:
                        self.planned_speech["state"] = "withdrawn"
            if context:
                self.enqueue(
                    session, "chat", text, who, recipient, food_context=context
                )
            self.condition.notify_all()
            return {
                "queued": True,
                "event_id": event,
                "duplicate": not bool(context or cmd),
            }

    def scene_decision(self, session, frame, who, recipient, context):
        from cardinal_activity import activity_observations
        from cardinal_desire import social_motivation

        pending = context["scene_decision"]
        choices = {
            "offer": (
                ["leave undecided", "decline", "accept"],
                "Do you freely accept this exact invitation?",
            ),
            "finish": (
                ["leave undecided", "stop", "finish"],
                "Do you also choose to finish this shared scene now?",
            ),
            "child": (
                ["leave undecided", "no child", "create child"],
                "Separately from intimacy, do you choose to create a new model with this resident?",
            ),
        }
        options, question = choices[pending["verb"]]
        with self.lock:
            relationship = Resident.load(self.state).relationships.get(who.casefold())
        tissue = frame.get("neuro", {})
        facts = dict(
            activity=pending["activity"],
            other_participant=who,
            feelings=activity_observations(frame).get("current_feelings"),
            held_thought=held_focus(tissue.get("open_imagination")),
            relationship=social_motivation(tissue, relationship),
        )
        messages = [
            dict(
                role="system",
                content="You are deciding privately for yourself. Choose for this activity and this person. "
                + json.dumps(facts, ensure_ascii=False),
            ),
            dict(role="user", content=question),
        ]
        decision = None
        try:
            with regulating(frame):
                if self.endpoint:
                    choice = self.endpoint.choose(messages, options, strict=True)
                elif self.stream:
                    choice = "".join(self.stream(messages, 12, options)).strip()
                else:
                    choice = self.generate(
                        [
                            messages[0],
                            dict(
                                role="user",
                                content=question + " Options: " + ", ".join(options),
                            ),
                        ],
                        12,
                    ).strip()
            decision = {
                "accept": "yes",
                "decline": "no",
                "stop": "stop",
                "finish": "finish",
                "create child": "child",
                "no child": "nochild",
            }.get(choice)
            if choice not in options:
                decision = None
        except (ValueError, OSError, RuntimeError):
            pass
        with self.condition:
            if self.session != session:
                return ""
            if decision in {"yes", "finish"} and (
                time.monotonic() - self.seen_at > 12
                or not any(a["id"] == recipient for a in listeners_in_reach(self.frame))
            ):
                decision = None
            cmd = self.delivery.finish_scene_decision(
                session,
                context["turn_id"],
                self.scene_resident(session),
                recipient,
                decision,
                pending["id"],
                self.counter + 1,
            )
            if cmd:
                self.counter = cmd["seq"]
                self.out.append(cmd)
                if cmd.get("shared_scene"):
                    self.refresh_shared_scene(session)
                self.recent.append(
                    dict(
                        kind="scene decision",
                        question=pending["activity"],
                        text=cmd["text"],
                        turn_id=context["turn_id"],
                    )
                )
                self.condition.notify_all()
        return ""

    def accept_chat(self, req):
        session = str(uuid.UUID(req["session"]))
        who = str(req["speaker"])[:32]
        speech = str(req["text"]).strip()
        if not speech or len(speech) > 512:
            raise ValueError("Invalid Minecraft chat line")
        with self.condition:
            if session != self.session:
                raise ValueError("Unknown game session")
            remote = bool(self.frame.get("account_name"))
            channel = req.get("channel", "whisper" if remote else None)
            allowed = ["public", "whisper"] if remote else [None, "whisper"]
            if (
                self.frame.get("roleplay_profile") in ("lotc", "fables")
                and self.frame.get("chat_mode") != "companion"
            ):
                allowed.extend(("looc", "ooc"))
            if channel not in allowed:
                raise ValueError("Unknown Minecraft conversation channel")
        recipient = str(uuid.UUID(req["recipient"])) if req.get("recipient") else None
        if channel and not recipient:
            raise ValueError("Channelled chat requires the sender's player UUID")
        gesture = str(uuid.UUID(req["gesture"])) if req.get("gesture") else None
        pointed = req.get("pointed_target")
        if pointed is not None:
            if (
                not isinstance(pointed, dict)
                or not isinstance(pointed.get("position"), list)
                or len(pointed["position"]) != 3
            ):
                raise ValueError("Invalid pointing gesture")
            if not isinstance(pointed.get("kind"), str) or not re.fullmatch(
                r"[a-z0-9_]{1,64}", pointed["kind"]
            ):
                raise ValueError("Invalid pointed material")
            pointed = dict(
                kind=pointed["kind"],
                position=[
                    int(number(x, -30000000, 30000000, "pointed block"))
                    for x in pointed["position"]
                ],
            )
        event = (
            str(uuid.UUID(req["event_id"]))
            if req.get("event_id")
            else gesture or str(uuid.uuid4())
        )
        private_control = (not remote and channel is None) or (
            self.frame.get("chat_mode") == "companion"
            and who.casefold() == self.frame.get("companion", "").casefold()
            and channel == "whisper"
        )
        if private_control and speech.split(maxsplit=1)[0].casefold() == "!scene":
            return self.scene_control(session, event, who, recipient, speech)
        with self.condition:
            if event in self.heard_events or self.delivery.contains(session, event):
                return {"queued": True, "duplicate": True}
            self.interrupt += 1
            target = req.get("pointed_handle")
            point = None
            if isinstance(target, str) and (
                match := re.fullmatch(
                    r"b:([^:]+):(-?\d+):(-?\d+):(-?\d+):[a-z0-9_]+", target
                )
            ):
                if match[1] == self.frame.get("world_id"):
                    point = block_position(tuple(map(int, match.groups()[1:])))
            if gesture and req.get("orient_gesture") is True and (point or pointed):
                self.pointing = dict(
                    gesture=gesture,
                    speaker=who,
                    position=list(point or pointed["position"]),
                    event=event,
                    tick=self.frame["tick"],
                )
            sight = (
                self.fieldwork.visible.get(point)
                if point and req.get("orient_gesture") is True
                else None
            )
            instruction = (
                (
                    speech
                    if speech.startswith("!")
                    else self.fieldwork.spoken_instruction(speech)
                )
                if private_control and not self.frame.get("account_name")
                else None
            )
            if instruction:
                try:
                    notice = self.fieldwork.instruction(
                        instruction, who, recipient or who, self.frame, point
                    )
                except ValueError as error:
                    notice = str(error)
                if notice is not None and (
                    speech.startswith("!") or not self.fieldwork.card
                ):
                    self.delivery.accept(session, event, who, recipient, speech, {})
                    self.delivery_notice(session, event, recipient, notice)
                    self.heard_events.append(event)
                    return {"queued": True, "event_id": event, "position": 1}
            if private_control and (
                match := re.fullmatch(
                    r"(?:please )?(?:find|look for|where did you (?:last )?see) (?:the |my |a )?([\w ]{2,56})[?.!]*",
                    speech.strip(),
                    re.I,
                )
            ):
                term = match[1].strip().casefold().replace(" ", "_")
                if any(entry[0] == term for entry in self.fieldwork.places.values()):
                    self.fieldwork.start_search(term, self.frame["tick"])
            if isinstance(target, str) and re.fullmatch(
                r"[eb]:[a-zA-Z0-9:_-]{1,116}", target
            ):
                tick = self.frame["tick"]
                self.shared_attention = {
                    k: v for k, v in self.shared_attention.items() if v >= tick
                }
                self.shared_attention.pop(target, None)
                self.shared_attention[target] = tick + 1200
                if len(self.shared_attention) > 64:
                    self.shared_attention.pop(next(iter(self.shared_attention)))
                pending = self.hand_command.get("observed_target")
                if (
                    self.hand_command.get("source") == "autonomous"
                    and pending
                    and not self.autonomous_opportunities(
                        {"tick": tick, "opportunities": [{"handle": pending}]}
                    )
                ):
                    self.hand_command = dict(
                        id=time.time_ns() // 1000, verb="cancel", source="attention"
                    )
        if notify := getattr(self, "expect_player", None):
            threading.Thread(target=notify, daemon=True).start()
        if roleplay_coordination(self.frame, channel):
            with self.condition:
                food_context = {"observed": dict(self.frame)}
                self.opportunities.heard(who, time.monotonic())
        else:
            food_context = self.receive_contact(session, who, speech, pointed)
        food_context.update(
            turn_id=event,
            gesture=gesture,
            pointed_handle=target if isinstance(target, str) else None,
        )
        if point and req.get("orient_gesture") is True:
            food_context["joint_position"] = list(point)
            if sight:
                food_context["joint_observation"] = {
                    "block": sight[0],
                    "position": list(point),
                    "tick": tick,
                }
        if channel:
            food_context["channel"] = channel
        nearby = req.get("nearby_chat")
        if channel in ("public", "looc") and isinstance(nearby, list):
            food_context["nearby_chat"] = [
                line[:380] for line in nearby[-3:] if isinstance(line, str)
            ]
        with self.condition:
            if self.session != session:
                raise ValueError("The original game session ended")
            opener = self.delivery.opening_for_reply(session, who, recipient, channel)
            if opener:
                food_context["prior_initiative"] = opener
            self.delivery.accept(session, event, who, recipient, speech, food_context)
            self.heard_events.append(event)
            self.enqueue(session, "chat", speech, who, recipient, gesture, food_context)
            return {
                "queued": True,
                "event_id": event,
                "position": sum(item[1] == "chat" for item in self.pending),
            }

    def delivery_notice(self, session, event, recipient, reason, channel=None):
        self.counter += 1
        cmd = dict(
            seq=self.counter, notice=True, text=reason, recipient=recipient, id=event
        )
        if channel:
            cmd["channel"] = channel
        self.delivery.finish(session, event, cmd)
        self.out.append(cmd)
        self.condition.notify_all()

    def undelivered(self, req):
        with self.condition:
            if req["session"] != self.session:
                raise ValueError("The game session ended")
            seq = int(number(req.get("seq"), 1, 2**53 - 1, "speech sequence"))
            cmd = next((c for c in self.out if c["seq"] == seq), None)
            if not cmd:
                return {"removed": False}
            if req.get("id") != cmd.get("id"):
                raise ValueError("Speech receipt belongs to a different turn")
            self.delivery.undelivered(self.session, seq)
            self.out.remove(cmd)
            self.recent.append(
                dict(
                    kind="speech undelivered",
                    sequence=seq,
                    text=str(req.get("reason", ""))[:96],
                )
            )
            if self.planned_speech.get("sequence") == seq:
                self.planned_speech["state"] = "undelivered"
            return {"removed": True}

    def contact(self, session, who, line, pointed=None):
        # Simultaneous HTTP messages must see the preceding speaker turn in
        # receipt order. Neural encoding runs outside the Minecraft frame lock.
        with self.hearing_lock:
            return self.receive_contact(session, who, line, pointed)

    def receive_contact(self, session, who, line, pointed):
        with self.condition:
            if not self.frame or session != self.session:
                raise ValueError("Unknown game session")
            previous = self.connectome.previous_heard(who, session, self.frame["tick"])
        appraisal = semantic_appraisal(line, addressed=True, context=previous)
        from cardinal_visual_imagination import requested_picture, picture_request_text
        from cardinal_dialogue import private_attention

        pictured = None if self.connectome.direct_imagery else requested_picture(line)
        open_subject = (
            picture_request_text(line)
            if self.connectome.open_imagination and not private_attention(line)
            else None
        )
        with self.condition:
            if not self.frame or session != self.session:
                raise ValueError("Unknown game session")
            if self.frame.get("neuro"):
                self.connectome.language_event(appraisal)
                if not self.connectome.direct_imagery:
                    self.connectome.visual.suggest(
                        pictured, session, self.frame["tick"]
                    )
                if open_subject:
                    self.connectome.open_imagination.request(
                        open_subject,
                        "visitor suggestion",
                        session,
                        self.connectome.emotions,
                    )
                self.connectome.last_heard["used_previous_turn"] = bool(previous)
                self.connectome.remember_heard(who, session, self.frame["tick"], line)
                self.frame["neuro"] = {
                    **self.frame["neuro"],
                    **self.connectome.readout(),
                }
            frame = dict(self.frame)
            self.last_contact, self.listener = frame["tick"], who
            self.opportunities.heard(who, time.monotonic())
            self.known_speakers.add(who.casefold())
            if pointed and (
                pointed["kind"] not in frame.get("searchable_food", [])
                or math.dist(frame["position"], pointed["position"]) > 10
            ):
                pointed = None
            food_context = dict(pointing=pointed, observed=frame)
            frame["own_movement"] = {
                k: self.motor[k] for k in ("action", "source") if k in self.motor
            }
            frame["recent_movement"] = [
                dict(e, seconds_ago=round((frame["tick"] - e["tick"]) / 20, 1))
                for e in self.movement_history
                if 0 <= frame["tick"] - e["tick"] <= 1200
            ][-2:]
            frame["recent_hand_action"] = next(
                (
                    {k: e[k] for k in ("verb", "outcome", "tick") if k in e}
                    for e in reversed(self.recent)
                    if e.get("kind") == "native action feedback"
                    and 0 <= frame["tick"] - e["tick"] <= 600
                ),
                {},
            )
            self.pending = deque(item for item in self.pending if item[1] != "ambient")
        with self.lock:
            r = Resident.load(self.state)
            game_clock(r, session, frame["tick"])
            r.hear_social(who, appraisal)
            r.brain.sense(game_senses(r, frame))
            r.save(self.state)
        return food_context

    def messages(self, r, frame, utterance, who=None):
        return minecraft_messages(r, frame, utterance, who)

    def talk(self, who, text, request_id=None):
        with self.hearing_lock:
            with self.condition:
                self.interrupt += 1
                session = self.session
            food_context = self.receive_contact(session, who, text)
            opener = self.delivery.take_opening_for_direct_reply(
                session, who, request_id or str(uuid.uuid4())
            )
            if opener:
                food_context["prior_initiative"] = opener
        return self.generate_reply(
            session,
            text,
            who,
            "chat",
            time.monotonic(),
            request_id,
            food_context=food_context,
        )

    def identity_profile(self):
        with self.condition:
            model = getattr(self.connectome, "self_model", None)
            return model.profile() if model is not None else {}

    def generate_reply(
        self,
        session,
        text,
        who,
        kind,
        received,
        request_id=None,
        recipient=None,
        gesture=None,
        food_context=None,
    ):
        with self.speech_lock:
            with self.condition:
                if session != self.session or time.monotonic() - self.seen_at > 12:
                    raise ValueError("The original game session has ended")
                if kind in ("ambient", "plan") and any(
                    item[1] == "chat" for item in self.pending
                ):
                    return ""
                epoch = self.interrupt
                frame = dict(self.frame)
                speech_id = uuid.uuid4().hex
                self.active_speech = (
                    dict(id=speech_id, kind=kind, text="") if kind != "plan" else {}
                )
                if kind == "chat":
                    context = food_context or {}
                    self.active_speech.update(
                        question=text,
                        recipient=recipient,
                        turn=context.get("turn_id"),
                        channel=context.get("channel"),
                    )
            try:
                return self.speak_stream(
                    session,
                    frame,
                    text,
                    who,
                    kind,
                    received,
                    epoch,
                    request_id,
                    recipient,
                    gesture,
                    food_context,
                )
            finally:
                with self.condition:
                    self.active_speech = {}
                    self.condition.notify_all()

    def speak_stream(
        self,
        session,
        frame,
        text,
        who,
        kind,
        received,
        epoch,
        request_id,
        recipient,
        gesture=None,
        food_context=None,
    ):
        workload = INFERENCE_WORKLOAD.set(
            "interactive" if kind == "chat" else "background"
        )
        try:
            if kind == "plan" and self.connectome.open_imagination:
                with self.condition:
                    tissue = {
                        **frame.get("neuro", {}),
                        "open_imagination": self.connectome.open_imagination.snapshot(),
                        "regulation": dict(self.connectome.regulation),
                    }
                    frame = {**frame, "neuro": tissue}
            with regulating(frame):
                return self.regulated_speech(
                    session,
                    frame,
                    text,
                    who,
                    kind,
                    received,
                    epoch,
                    request_id,
                    recipient,
                    gesture,
                    food_context,
                )
        finally:
            INFERENCE_WORKLOAD.reset(workload)

    def perform_hand(self, session, who, hands, gesture=None):
        with self.condition:
            if self.session != session or time.monotonic() - self.seen_at > 12:
                return {}
            token = time.time_ns() // 1000
            self.hand_command = dict(**hands, id=token, speaker=who)
            if hands["verb"] == "eatheld":
                self.hand_command.update(
                    food_before=self.frame["food"],
                    valence_before=self.frame.get("neuro", {})
                    .get("regulation", {})
                    .get("valence"),
                )
            if gesture:
                self.hand_command["gesture"] = gesture

            def acted():
                a = self.frame.get("player_action", {})
                return (
                    self.session != session
                    or a.get("request") == token
                    and a.get("state") not in ("busy", "idle")
                )

            try:
                self.condition.wait_for(
                    acted,
                    34
                    if hands["verb"] == "mine"
                    else 12
                    if hands["verb"] in ("pickup", "sit")
                    else 6,
                )
                a = self.frame.get("player_action", {})
                return (
                    dict(a)
                    if self.session == session and a.get("request") == token
                    else {}
                )
            finally:
                if self.hand_command.get("id") == token:
                    self.hand_command = {}

    def perform_sequence(self, session, who, steps, event=None, gesture=None):
        from cardinal_action_sequence import execute

        if event and not self.delivery.mark_physical(session, event):
            return dict(
                action="sequence",
                confirmed=False,
                result={
                    "steps": [],
                    "requested": len(steps),
                    "state": "already handled",
                },
            )

        def snapshot():
            with self.condition:
                return dict(self.frame) if self.session == session else {}

        return execute(
            steps,
            snapshot,
            lambda cmd: self.perform_hand(
                session, who, cmd, gesture if cmd["verb"] == "sit" else None
            ),
            lambda f: food_targets(f, None, {}),
            lambda f: bool(f) and voluntary_action_ready(f.get("neuro", {})),
            (lambda steps: self.delivery.record_physical_steps(session, event, steps))
            if event
            else None,
        )

    def regulated_speech(
        self,
        session,
        frame,
        text,
        who,
        kind,
        received,
        epoch,
        request_id,
        recipient,
        gesture=None,
        food_context=None,
    ):
        if (food_context or {}).get("scene_decision"):
            return self.scene_decision(session, frame, who, recipient, food_context)
        if kind == "plan":
            adult = self.endpoint is None or getattr(
                self.endpoint, "adult_scenes", False
            )
            frame = {
                **frame,
                "adult_scene_listeners": self.delivery.scenes.eligible(
                    session, [a["id"] for a in listeners_in_reach(frame)]
                )
                if adult
                else [],
            }
        plan_start = frame.get("neuro", {}).get("open_imagination") or {}
        focus_job = held_focus(plan_start) if kind == "plan" else None
        player_chat = kind == "chat" and frame.get("body_type") == "player"
        channel = (food_context or {}).get("channel")
        coordination = roleplay_coordination(frame, channel)
        scope = (
            dict(world=frame.get("world_id"), recipient=recipient, channel=channel)
            if channel
            else None
        )
        shared = bool(
            scope
            and (
                coordination
                or channel == "public"
                or frame.get("chat_mode") in ("social", "replies")
            )
        )
        from minecraft.remote_body import account_subject

        profile_owner = (
            account_subject(text) if player_chat and frame.get("account_name") else None
        )
        food = ""
        hands = None
        movement = ""
        place = ""
        selected = None
        decision = ""
        remembered = {}
        already = False
        captured = (food_context or {}).get("observed", frame)
        event = (food_context or {}).get("turn_id")
        from cardinal_action_sequence import parse_sequence
        from cardinal_spoken_memory import utterance_cue

        recollection = utterance_cue(text) if player_chat else None
        sequence = (
            parse_sequence(text, captured.get("player_action", {}))
            if player_chat and not shared and not recollection
            else ()
        )
        body_paused = False
        choice = None
        simple_point = False
        joint = (food_context or {}).get("joint_observation")
        if player_chat:
            with self.condition:
                point = block_position((food_context or {}).get("joint_position"))
                if (
                    point
                    and not joint
                    and (sighting := self.fieldwork.visible.get(point))
                ):
                    joint = {
                        "block": sighting[0],
                        "position": list(point),
                        "tick": self.frame["tick"],
                    }
                if (
                    point
                    and not joint
                    and self.pointing.get("event") == event
                    and self.pointing.get("observed_block")
                ):
                    joint = {
                        "block": self.pointing["observed_block"],
                        "position": list(point),
                        "tick": self.frame["tick"],
                    }
                simple_point = bool(
                    point
                    and re.fullmatch(
                        r"(?:please\s+)?(?:look|check|see)(?:\s+at)?\s+(?:over\s+)?(?:here|there|this|that)(?:\s+one)?(?:\s+instead)?(?:\s+please)?[.!?]*",
                        text.strip(),
                        re.I,
                    )
                )
                remembered = dict(self.food_focus.get(who, {}))
                # Walking away changes reach and line of sight. The conversation
                # can still refer to the object or to a witnessed event there.
                if remembered.get("until", -1) < frame["tick"]:
                    remembered = {}
            targets = food_targets(
                captured, (food_context or {}).get("pointing"), remembered
            )
            resident_name = (
                self.endpoint.name if self.endpoint else frame.get("body", "Cardinal")
            )
            called = re.sub(r"[^\w ]", "", text.casefold()).strip()
            calling = bool(called) and called in (
                resident_name.casefold(),
                frame.get("account_name", "").casefold(),
            )
            from cardinal_dialogue import general_feeling_question, requested_quotation

            if (
                not coordination
                and not profile_owner
                and (candidate := direct_choice(text))
            ):
                with self.lock:
                    history = exchanges(
                        Resident.load(self.state),
                        who,
                        version=CONVERSATION_VERSION,
                        chat_scope=scope,
                    )
                choice = prior_choice(candidate, history)
            recalling_words = bool(
                recollection and recollection[0] in {"attribution", "challenge"}
            )
            words_only = (
                coordination
                or bool(recalling_words or sequence)
                or simple_point
                or bool(profile_owner)
                or calling
                or bool(choice)
                or bool(requested_quotation(text))
                or bool(general_feeling_question(text))
            )
            resolved = (
                None
                if words_only
                else physical_request(
                    text,
                    captured.get("player_action", {}),
                    targets,
                    (food_context or {}).get("pointed_handle"),
                )
            )
            if resolved:
                decision, arg, object_parameters = resolved
            else:
                # Direct work that the local policy can resolve never pays for a network call.
                # A private multiplayer message or private OOC channel stays on this machine.
                quick_role = (
                    self.jev.speech_act
                    if self.jev.enabled and channel in (None, "public", "looc")
                    else None
                )
                decision, arg = (
                    ("chat", "")
                    if words_only
                    else decide(
                        text,
                        targets,
                        remembered,
                        self.action_model,
                        quick_role=quick_role,
                    )
                )
                object_parameters = {}
            # All public-world players can invite the resident over. World edits and inventory
            # controls stay on the private body's existing interaction path.
            if shared and decision not in ("chat", "approach", "stop", "walkstatus"):
                decision, arg, object_parameters = "chat", "", {}
            with self.condition:
                if session != self.session or time.monotonic() - self.seen_at > 12:
                    raise ValueError("Game session ended during planning")
                frame = dict(self.frame)
            if (
                decision in HANDS
                or decision in ("consume", "again", "consent", "approach")
            ) and not voluntary_action_ready(frame.get("neuro", {})):
                decision, arg = "chat", None
                body_paused = True
            if decision in TARGET_OPS:
                selected = targets[arg]
            if decision in {"consent", "cancel"} and remembered:
                selected = next(
                    (
                        t
                        for t in targets.values()
                        if t.name == remembered["name"]
                        and (list(t.position) if t.position else None)
                        == remembered.get("position")
                    ),
                    None,
                )
            food = {
                "inspect": "look",
                "consume": "eat",
                "again": "eat",
                "recall": "recall",
                "appetite": "hunger",
                "consent": "confirm",
                "cancel": "cancel",
                "clarify": "clarify",
                "unavailable": "unavailable",
            }.get(decision, "")
            if decision in HANDS:
                hands = native_hand(decision, arg)
                if object_parameters:
                    hands.update(object_parameters, arg=arg)
            if decision in {"approach", "stop", "walkstatus"}:
                movement = {"walkstatus": "status"}.get(decision, decision)
                if decision == "approach":
                    place = landmark(text, frame["position"])
            if (
                decision == "cancel"
                and not remembered
                and self.walk_goal
                and not self.walk_goal.get("done")
            ):
                movement = "stop"
                food = ""
            if event and (
                movement in ("approach", "stop")
                or hands
                or food in ("eat", "confirm", "cancel")
            ):
                self.delivery.mark_physical(session, event)
            if movement:
                with self.condition:
                    if movement == "approach":
                        self.stay_until = -1
                        from embodied_policy import predict_act

                        label, confidence = predict_act(text)
                        self.walk_goal = dict(
                            id=max(
                                1, frame["tick"] + 1, self.walk_goal.get("id", 0) + 1
                            ),
                            who=who,
                            expires=frame["tick"] + 1200,
                            follow=False,
                            place=place,
                            readout=dict(label=label, confidence=confidence),
                        )
                    elif movement == "stop":
                        self.walk_goal = {}
                        self.stay_until = frame["tick"] + 1200
            if selected or food == "confirm":
                name = selected.name if selected else remembered.get("name", "")
                pos = (
                    list(selected.position) if selected and selected.position else None
                )
                with self.lock:
                    saved = Resident.load(self.state).last_meal
                already = witnessed_meal(saved, session, frame, who, pos, name)
                same = (
                    remembered.get("name") == name and remembered.get("position") == pos
                )
                if already and same and decision == "consume":
                    from embodied_policy import repeat_probability

                    if repeat_probability(text) < 0.65:
                        food = "recall"
                if food == "confirm" and not (
                    already or (same and remembered.get("offered"))
                ):
                    food = "clarify"
                if selected and food not in {"clarify", "cancel"}:
                    with self.condition:
                        self.food_focus[who] = dict(
                            name=name,
                            position=pos,
                            until=frame["tick"] + 12000,
                            offered=(same and remembered.get("offered"))
                            or decision in {"consume", "again"},
                            summary=f"The subject is {name}. Last guest message: {text[:120]}",
                        )
                if (
                    selected
                    and selected.source in {"held", "inventory"}
                    and food in {"eat", "confirm"}
                    and (not already or decision != "consent")
                ):
                    hands = {"verb": "eatheld", "arg": name}
                    if selected.slot is not None:
                        hands.update(
                            item_slot=selected.slot, material=selected.material
                        )
                    food = ""
            if decision in HANDS or movement or decision in {"chat", "cancel"}:
                with self.condition:
                    self.food_focus.pop(who, None)
        evidence = (
            self.perform_sequence(session, who, sequence, event, gesture)
            if sequence
            else {}
        )
        if sequence:
            with self.condition:
                frame = dict(self.frame)
        meal = {}
        hand_result = (
            next(
                (
                    step["result"]
                    for step in reversed(evidence.get("result", {}).get("steps", []))
                    if verified_item(step["result"])
                ),
                {},
            )
            if sequence
            else {}
        )
        if hands and "player_action" in frame:
            hand_result = self.perform_hand(session, who, hands, gesture)
            with self.condition:
                frame = dict(self.frame)
            if (
                hands["verb"] == "eatheld"
                and hand_result.get("state") == "done"
                and not verified_item(hand_result)
            ):
                hand_result = {}
            evidence = dict(
                action=hands["verb"],
                result={
                    k: hand_result[k]
                    for k in ("state", "verb", "detail", "count_before", "count_after")
                    if k in hand_result
                },
                confirmed=hand_result.get("state") == "done",
            )
            if evidence["confirmed"] and hand_result.get("item"):
                identity = hand_result["item"]
                evidence["result"]["detail"] = identity["name"]
                evidence["result"]["item"] = {
                    k: identity[k]
                    for k in (
                        "name",
                        "title",
                        "author",
                        "page",
                        "pages",
                        "text",
                        "lore",
                    )
                    if k in identity
                }
                if identity.get("use_animation"):
                    evidence["result"]["use_animation"] = identity["use_animation"]
            if hand_result.get("seat"):
                evidence["result"]["seat"] = hand_result["seat"]
            if hands["verb"] == "eatheld":
                evidence["consumed"] = bool(verified_item(hand_result))
        if body_paused:
            evidence = dict(operation=decision, status="paused by bodily distress")
        if food and "table_action" not in frame:
            evidence = dict(operation=food, status="unavailable")
        if food and "table_action" in frame:
            with self.condition:
                if food == "hunger":
                    evidence = dict(food_level=frame["food"], maximum=20)
                elif food in ("unavailable", "clarify", "cancel"):
                    evidence = dict(operation=decision, status=food)
                elif food == "recall" or (already and food == "confirm"):
                    evidence = dict(
                        operation="meal recall",
                        witnessed=already,
                        item=selected.name if selected else remembered.get("name"),
                    )
                elif (
                    selected
                    and selected.source in {"inventory", "held"}
                    and food == "look"
                ):
                    evidence = dict(
                        operation="inspect", item=selected.name, source=selected.source
                    )
                else:
                    token = time.time_ns() // 1000
                    pos = (
                        list(selected.position)
                        if selected and selected.position
                        else None
                    )
                    self.table_command = dict(
                        id=token,
                        action="eat" if food == "confirm" else food,
                        speaker=who,
                        name=selected.name if selected else None,
                        target_source=selected.source if selected else "scan",
                        valence_before=self.frame.get("neuro", {})
                        .get("regulation", {})
                        .get("valence"),
                    )
                    if pos is not None:
                        self.table_command["position"] = pos

                    def meal_ready():
                        actual = self.frame.get("table_action", {})
                        return (
                            self.session != session
                            or self.table_command.get("id") != token
                            or (
                                actual.get("request") == token
                                and actual.get("state") in FINISHED
                            )
                        )

                    travel = (
                        math.dist(pos, frame["position"])
                        if pos and food in ("eat", "confirm") and frame.get("position")
                        else 0
                    )
                    self.condition.wait_for(meal_ready, 11 + min(23, travel) * 0.45)
                    frame = dict(self.frame)
                    actual = frame.get("table_action", {})
                    if actual.get("request") == token:
                        meal = dict(actual)
                    elif self.table_command.get("id") != token:
                        meal = {"state": "cancelled"}
                    if self.table_command.get("id") == token:
                        self.table_command = {}
                    focus = self.food_focus.get(who)
                    if (
                        focus
                        and meal.get("position")
                        and (
                            pos == focus.get("position")
                            or focus.get("position") is None
                        )
                    ):
                        focus["position"] = meal["position"]
                    if (
                        verified_bite(meal)
                        and pos is not None
                        and meal.get("position") != pos
                    ):
                        meal = {}
                    valid = verified_bite(meal)
                    status = meal.get("state", "unconfirmed")
                    evidence = dict(
                        operation=food,
                        item=selected.name if selected else "food",
                        result="unconfirmed"
                        if status == "ate" and not valid
                        else status,
                        consumed=valid,
                    )
                    if valid:
                        evidence.update(
                            bites_before=meal["bites_before"],
                            bites_after=meal["bites_after"],
                        )
        if movement:
            with self.condition:
                if movement == "approach":
                    self.condition.wait_for(
                        lambda: (
                            self.session != session
                            or self.walk_goal.get("report", {}).get("state")
                            in ("arrived", "moving", "blocked", "no_target")
                        ),
                        2.8,
                    )
                frame = dict(self.frame)
                goal = (
                    self.walk_goal
                    if self.walk_goal.get("who") == who
                    and frame["tick"] <= self.walk_goal.get("expires", 0)
                    else {}
                )
                live = frame.get("navigation", {})
                nav = live if goal and live.get("request") == goal["id"] else {}
                if not nav and goal and not goal.get("done"):
                    nav = goal.get("report", {})
                if not nav and goal.get("done"):
                    nearby = any(
                        a.get("name", "").casefold() == who.casefold()
                        and a.get("distance", 99) <= self.motor.get("space", 2.3) + 0.3
                        for a in frame.get("avatars", [])
                    )
                    just_arrived = (
                        frame["tick"] - goal.get("report_tick", -100000) < 40
                        and math.dist(frame["position"], goal["report_position"]) < 0.4
                    )
                    if nearby or just_arrived:
                        nav = {"state": "arrived"}
                if movement == "approach" and not nav:
                    nav = {"state": "locating"}
                status = nav.get("state", "idle")
                if status == "moving" and (
                    nav.get("progress", 0) <= 0.18
                    or frame.get("pose", {}).get("speed", 0) < 0.01
                ):
                    status = "seeking path"
                evidence = dict(
                    operation=movement,
                    navigation="stopped" if movement == "stop" else status,
                    measured_progress=nav.get("progress", 0),
                    destination=place or who,
                )
        with self.lock:
            resident = Resident.load(self.state)
            receipt = (
                meal
                if verified_bite(meal)
                else hand_result
                if verified_item(hand_result)
                else {}
            )
            if not receipt and sequence:
                receipt = next(
                    (
                        step["result"]
                        for step in reversed(
                            (evidence or {}).get("result", {}).get("steps", [])
                        )
                        if step.get("consumed") and verified_item(step["result"])
                    ),
                    {},
                )
            if receipt and (
                resident.last_meal.get("request") != receipt["request"]
                or resident.last_meal.get("session") != session
            ):
                name = (
                    selected.name
                    if selected
                    else receipt.get("item", {}).get("name")
                    or receipt.get("detail", "food")
                )
                resident.last_meal = {
                    **receipt,
                    "name": name,
                    "speaker": who,
                    "tick": frame["tick"],
                    "session": session,
                }
                action = (
                    "drank"
                    if receipt.get("item", {}).get("use_animation") == "drink"
                    else "ate"
                )
                resident.remember(
                    "You "
                    + action
                    + " some "
                    + name.replace("_", " ")
                    + " while talking with "
                    + who
                    + ".",
                    0.65,
                )
                resident.save(self.state)
        game_clock(resident, session, frame["tick"])
        resident.brain.sense(game_senses(resident, frame))
        social = None
        measure = self.endpoint.measure if self.endpoint else chat_length
        context_limit = self.endpoint.context_window if self.endpoint else 1024
        self_identity = self.identity_profile()
        name = self.endpoint.name if self.endpoint else "Cardinal"
        options = []
        association = None
        food_goal = None
        food_choice = None
        if kind == "injury":
            evidence = dict(
                event="bodily impact",
                cause=resident.last_injury.get("cause"),
                reflex=resident.last_injury.get("reflex"),
            )
        utterance = (
            text
            if kind in ("chat", "plan")
            else json.dumps({"world_event": text}, ensure_ascii=False)
        )
        picture_at_contact = (
            captured.get("neuro", {}).get("visual_imagination", {})
            if player_chat
            else None
        )
        open_picture = (
            captured.get("neuro", {}).get("open_imagination", {}) if player_chat else {}
        )
        if (
            not shared
            and open_picture.get("controller_focus")
            and "thought" not in current_scene_feedback(open_picture).get("paths", {})
        ):
            optic = self.connectome.open_imagination
            if hasattr(optic, "await_focus"):
                open_picture = optic.await_focus(open_picture["id"]) or open_picture
        if self.connectome.direct_imagery or open_picture:
            picture_at_contact = recalled_picture(open_picture)
        scoped_history = (
            exchanges(resident, who, version=CONVERSATION_VERSION, chat_scope=scope)
            if player_chat
            else None
        )
        heard = None
        if recollection and not evidence and not choice:
            from cardinal_spoken_memory import evidence_for, heard_record

            audible = self.delivery.heard_statements(session, recipient, who, channel)
            heard = evidence_for(text, heard_record(resident, audible))
        if shared:
            messages, controls = shared_reply(
                name,
                who,
                text,
                frame,
                scope,
                scoped_history or [],
                (food_context or {}).get("prior_initiative"),
                evidence,
                measure,
                context_limit,
                nearby=(food_context or {}).get("nearby_chat") or (),
            )
        else:
            messages, controls = speech_context(
                resident,
                frame,
                utterance,
                who or "someone nearby",
                measure,
                evidence=evidence,
                name=name,
                context_limit=context_limit,
                picture_at_contact=picture_at_contact,
                preference_turn=bool(choice),
                fixation_turn=simple_point,
                scoped_history=scoped_history,
                chat_scope=scope,
            )
        if choice and not evidence:
            controls.update(
                choice=choice,
                choice_listener=who,
                choice_measure=measure,
                choice_limit=context_limit,
                use_checkpoint_memory=True,
            )
            if convention := roleplay_convention(frame, name, channel=channel):
                controls["choice_setting"] = convention
            bond = resident.relationships.get(who.casefold(), {})
            if not shared and "rapport" in bond:
                controls["choice_background"] = (
                    "Your rapport with this person is "
                    + str(round(bond["rapport"], 2))
                    + "."
                )
        elif (
            not simple_point
            and not shared
            and player_chat
            and not evidence
            and not controls.get("attended_food")
            and not controls.get("attended_picture")
        ):
            from cardinal_dialogue import conversational_context

            observed = {
                **captured,
                "neuro": {
                    **captured.get("neuro", frame.get("neuro", {})),
                    "open_imagination": open_picture,
                },
            }
            messages = conversational_context(
                messages,
                controls,
                observed,
                who,
                name,
                text,
                resident.relationships.get(who.casefold()),
                scoped_history,
            )
            from cardinal_episode import recall

            episode = recall(resident, who, scope, text)
            if episode:
                grounded = [
                    {
                        "role": "system",
                        "content": "Answer from this remembered conversation. Use the recorded reaction only if present. "
                        + json.dumps(episode, ensure_ascii=False),
                    },
                    *messages[1:],
                ]
                if measure(grounded) + 64 <= context_limit:
                    messages = grounded
                    controls.update(
                        use_checkpoint_memory=False,
                        conversation_draft=True,
                        compact_native=False,
                    )
            controls.setdefault("use_checkpoint_memory", True)
            with self.condition:
                controls["waiting_speakers"] = any(
                    item[1] == "chat" for item in self.pending
                )
            if not heard and (opener := (food_context or {}).get("prior_initiative")):
                messages = following_initiative(
                    messages, controls, who, opener, measure, context_limit
                )
            from cardinal_planned_speech import (
                asks_for_topic,
                recalls_question,
                saved_question,
                subject_of,
            )

            if recipient and asks_for_topic(text):
                with self.condition:
                    address = dict(self.planned_speech)
                asks_again = recalls_question(text)
                if asks_again and address.get("recipient") != recipient:
                    address = saved_question(
                        resident,
                        recipient,
                        self.delivery.last_delivered_opening(session, recipient),
                    )
                if (
                    address.get("recipient") == recipient
                    and (
                        address.get("episode") is None
                        or address["episode"] == open_picture.get("id")
                    )
                    and address.get("state")
                    not in {"superseded", "listener has not opted in"}
                    and (address.get("state") != "kept private" or asks_again)
                    and (
                        subject := subject_of(
                            address.get("activity"), address.get("listener") or who
                        )
                    )
                ):
                    from quinella_encounters import activity_scopes

                    if not activity_scopes(subject[1]) or self.delivery.scenes.eligible(
                        session, [recipient]
                    ):
                        controls.update(addressed_subject=subject, subject_listener=who)
                        if address.get("state") == "kept private":
                            controls["private_wording_decision"] = (
                                address.get("wording_decision") or address["state"]
                            )
                        elif (
                            asks_again
                            and address.get("state") == "delivered"
                            and address.get("topic_named")
                            and address.get("speech_act") == "discussion"
                            and address.get("words")
                        ):
                            controls["delivered_question"] = address["words"]
                        elif asks_again and address.get("state") in {
                            "ready",
                            "considering",
                            "queued",
                            "withdrawn",
                            "expired",
                            "draft missed topic",
                            "no usable wording",
                        }:
                            controls["recall_intention"] = True
            if recipient and self.delivery.scenes.eligible(session, [recipient]):
                with self.delivery.connection() as db:
                    scene = self.delivery.scenes.current(
                        db, session, self.scene_resident_id(), recipient
                    )
                if scene and scene["state"] not in {"sending", "expired"}:
                    fact = dict(
                        activity=scene["activity"],
                        state=scene["state"],
                        other_participant=who,
                    )
                    proximity = captured.get("scene_proximity") or {}
                    if (
                        scene["state"] == "agreed"
                        and proximity.get("id") == scene["id"]
                        and proximity.get("recipient") == recipient
                    ):
                        fact["observed_body_position"] = proximity["phase"]
                    note = "Your shared scene record: " + json.dumps(
                        fact, ensure_ascii=False
                    )
                    if messages[0]["role"] == "system":
                        grounded = [
                            dict(
                                role="system",
                                content=messages[0]["content"] + "\n" + note,
                            ),
                            *messages[1:],
                        ]
                    else:
                        grounded = [dict(role="system", content=note), *messages]
                    if measure(grounded) <= context_limit - 76:
                        messages = grounded
        if heard:
            controls.update(heard_speech=heard, resident_name=name)
        if (
            player_chat
            and frame.get("account_name")
            and (profile_owner or not frame.get("roleplay_profile"))
        ):
            account_fact = f"Your name is {name}. Your Minecraft username here is {frame['account_name']}. Both names address you."
            if profile_owner:
                controls["verified_profile_field"] = {
                    "field": "Minecraft username",
                    "owner": profile_owner,
                    "value": frame["account_name"]
                    if profile_owner == "resident"
                    else who,
                    "other_value": who
                    if profile_owner == "resident"
                    else frame["account_name"],
                }
            if messages[0]["role"] == "system":
                messages = [
                    dict(
                        role="system",
                        content=account_fact + "\n" + messages[0]["content"],
                    ),
                    *messages[1:],
                ]
            else:
                messages = [dict(role="system", content=account_fact), *messages]
            controls["compact_native"] = False
        if player_chat and joint and not simple_point:
            observed = joint["block"].replace("_", " ")
            grounded = [
                dict(
                    role="system",
                    content=messages[0]["content"]
                    + "\nYou saw "
                    + observed
                    + " where "
                    + who
                    + " pointed during this turn.",
                ),
                *messages[1:],
            ]
            if measure(grounded) <= context_limit - 76:
                messages = grounded
                controls["compact_native"] = False
        work = frame.get("fieldwork", {})
        if (
            not coordination
            and not simple_point
            and work.get("tick") is not None
            and frame["tick"] - work["tick"] < 600
            and (work.get("search") or work.get("lesson") or work.get("practice"))
        ):
            note = {
                k: work[k] for k in ("expected", "observed", "choice") if work.get(k)
            }
            grounded = [
                dict(
                    role="system",
                    content=messages[0]["content"]
                    + "\nYour recent in-world task: "
                    + json.dumps(note, ensure_ascii=False),
                ),
                *messages[1:],
            ]
            if measure(grounded) <= context_limit - 76:
                messages = grounded
                controls["compact_native"] = False
        projected = {}
        recent_ideas = []
        recall_sources = []
        if kind == "plan":
            with self.condition:
                recent_ideas = list(self.connectome.activity_proposals[-8:])
        if kind == "plan" and (
            forecast := frame.get("neuro", {}).get("imagination", {})
        ).get("alternatives"):
            from cardinal_imagination import associate, food_possibility

            association_frame = {**frame, "session": session}
            if (heard := frame.get("sound", {})).get("kind") in SOUNDS:
                association_frame["sound"] = {
                    **heard,
                    "description": SOUNDS[heard["kind"]][0],
                }
            association = associate(association_frame, resident.memory, recent_ideas)
            considered = dict(
                horizon_seconds=forecast["horizon_seconds"],
                alternatives=forecast["alternatives"],
            )
            if (prospect := forecast.get("food")) and prospect.get("goal"):
                food_goal = prospect["goal"]
                considered["possible_meal"] = food_possibility(prospect)
            fragments = association["recalled_fragments"] if association else []
            projected = considered
            if fragments:
                projected["recalled_fragments"] = fragments[:2]
        if kind != "plan":
            social = controls
        budget = min(88 if social else 52, context_limit - measure(messages))
        if player_chat and not evidence and controls.get("waiting_speakers"):
            budget = min(44, budget)
        if budget < 4:
            raise ValueError("This exchange fills the checkpoint context.")
        if kind == "plan":
            from cardinal_activity import (
                activity_messages,
                activity_phrase,
                resolve_focused_activity,
            )

            proposal_prompt = activity_messages(
                frame, name, recent_ideas, resident.relationships
            )
            decision_source = "generation"
            if "possible_meal" in projected:
                extra = "\nPredicted meal: " + json.dumps(
                    projected["possible_meal"], ensure_ascii=False
                )
                if measure(proposal_prompt) + len(extra.encode()) <= context_limit - 32:
                    proposal_prompt[0]["content"] += extra
            if association:
                extra = "\nPast episodes recalled here: " + json.dumps(
                    association["recalled_fragments"], ensure_ascii=False
                )
                if measure(proposal_prompt) + len(extra.encode()) <= context_limit - 32:
                    proposal_prompt[0]["content"] += extra
                    recall_sources = association["sources"]
            proposal_prompt = with_identity(
                proposal_prompt,
                self_identity,
                (focus_job or {}).get("thought", ""),
                measure,
                context_limit - 32,
            )
            if focus_job:
                with self.condition:
                    self.focus_planning = dict(
                        episode=focus_job["episode"],
                        state="choosing",
                        tick=frame["tick"],
                        routes=list(imagination_revision(plan_start)[1]),
                    )
                # A held thought is an autonomous plan. Incoming player chat has priority.
                token = INFERENCE_WORKLOAD.set("background")
                try:

                    def select(pick, choices):
                        if self.endpoint:
                            return self.endpoint.choose(pick, choices, strict=True)
                        if self.stream:
                            return "".join(self.stream(pick, 12, choices)).strip()
                        question = (
                            pick[-1]["content"]
                            + "\n"
                            + "\n".join(f"{i}. {s}" for i, s in enumerate(choices, 1))
                            + "\nChoose one number."
                        )
                        index = (
                            self.generate(
                                [*pick[:-1], dict(role="user", content=question)], 8
                            )
                            .strip()
                            .strip(".")
                        )
                        return (
                            choices[int(index) - 1]
                            if index.isdigit() and 1 <= int(index) <= len(choices)
                            else ""
                        )

                    with regulating(frame):
                        if self.endpoint:
                            idea = self.endpoint.generate(proposal_prompt, 28)
                        elif self.generate is cardinal_chat:
                            idea = cardinal_chat(
                                proposal_prompt,
                                28,
                                speculative=True,
                                social=dict(
                                    seed=int(frame["tick"]) % (2**32),
                                    temperature=0.5,
                                    use_checkpoint_memory=True,
                                    recent=[r["activity"] for r in recent_ideas[-5:]],
                                ),
                            )
                        else:
                            idea = self.generate(proposal_prompt, 28)
                        idea, decision_source = resolve_focused_activity(
                            idea, proposal_prompt, frame, focus_job, select
                        )
                finally:
                    INFERENCE_WORKLOAD.reset(token)
            else:
                with regulating(frame):
                    if self.endpoint:
                        idea = self.endpoint.generate(proposal_prompt, 28)
                    elif self.generate is cardinal_chat:
                        idea = cardinal_chat(
                            proposal_prompt,
                            28,
                            speculative=True,
                            social={
                                "seed": int(frame["tick"]) % (2**32),
                                "temperature": 0.72,
                                "use_checkpoint_memory": True,
                                "recent": [
                                    row["activity"] for row in recent_ideas[-5:]
                                ],
                            },
                        )
                    else:
                        idea = self.generate(proposal_prompt, 28)
            proposal = activity_phrase(idea)
            with self.condition:
                if focus_job and self.session == session:
                    optic = self.connectome.open_imagination
                    if not optic or optic.snapshot().get("id") != focus_job["episode"]:
                        return ""
                    revision = imagination_revision(plan_start)
                    entry = dict(
                        activity=proposal,
                        tick=frame["tick"],
                        first_step="",
                        stage="proposal",
                        decision_source=decision_source,
                        scene_id=revision[0],
                        scene_routes=list(revision[1]),
                        source=self.endpoint.name if self.endpoint else "Cardinal-M",
                    )
                    self.connectome.activity_proposals = (
                        self.connectome.activity_proposals + [entry]
                    )[-8:]
                    self.focus_planning.update(
                        state="chosen",
                        activity=proposal,
                        decision_source=decision_source,
                    )
                    self.last_planned_scene = revision
                    if focus_job["episode"] == self.audience_episode:
                        self.considered_listeners.update(
                            a["id"] for a in listeners_in_reach(frame)
                        )
                    if self.active_speech.get("kind") == "chat" or self.pending:
                        return ""
                if self.session != session or self.interrupt != epoch:
                    return ""
            messages = [
                dict(
                    role="system",
                    content=f"You are {name}. Pick an available first step toward your own intended activity. "
                    "You can think about it when the body cannot do it here.",
                ),
                dict(
                    role="user",
                    content=json.dumps(
                        {
                            "intended_activity": proposal,
                            "place": frame.get("place"),
                            "nearby": frame.get("ahead"),
                        },
                        ensure_ascii=False,
                    ),
                ),
            ]
            forecast_note = json.dumps(
                projected, separators=(",", ":"), ensure_ascii=False
            )
            if (
                projected
                and measure(messages) + len(forecast_note.encode())
                <= context_limit - 200
            ):
                messages[0]["content"] += "\nBody forecast: " + forecast_note
            with self.condition:
                available = self.autonomous_opportunities(frame)
                food_choice = self.food_plan_option(frame, food_goal)
            options, physical_options = activity_steps(
                proposal,
                frame,
                available,
                food_choice,
                self.connectome.open_imagination or self.connectome.visual.data,
            )
        retries = []
        first_preview = None

        def show_social_preview(words):
            nonlocal first_preview
            with self.condition:
                if self.session != session:
                    return
                if words and first_preview is None:
                    first_preview = round(time.monotonic() - received, 3)
                self.active_speech["text"] = words

        # Only a turn about a physical outcome warrants the extra model pass.
        # A nearby object or carried food used to send even an ordinary greeting to the action judge.
        action_review = bool(player_chat and (evidence or food or hands))
        review = action_review
        from embodied_evidence import grounded_redraft, has_measured_outcome

        measured_turn = action_review and has_measured_outcome(evidence)
        desired = controls.get("attended_food") if player_chat else None
        picture = (
            controls.get("attended_picture")
            if player_chat and not measured_turn
            else None
        )
        if desired and not measured_turn:
            context = f"{who} is asking about your appetite. The food on your mind is {desired}. You would like to eat it."
            messages = [
                {"role": "system", "content": context},
                {"role": "user", "content": text},
            ]
            social = {
                **social,
                "compact_native": False,
                "temperature": 0.3,
                "observation_reference_messages": [
                    {
                        "role": "system",
                        "content": f"{who} is asking about your appetite.",
                    },
                    messages[-1],
                ],
            }
            review = True
            budget = min(budget, 44)
        if picture:
            # speech_context already included the time-matched picture as evidence.
            # Keep the speaker's actual question and the exchanges it refers to.
            social = {
                **social,
                "compact_native": False,
                "temperature": 0.22,
                "use_checkpoint_memory": True,
            }
            budget = min(budget, 36)
        if measured_turn:
            budget = min(budget, 40)
            candidate = grounded_redraft(name, who, text, evidence)
            if measure(candidate) <= context_limit - budget:
                messages = candidate
                if sequence:
                    social = {
                        **social,
                        "compact_native": False,
                        "temperature": 0.25,
                        "use_checkpoint_memory": False,
                        "first_utterance": True,
                    }
                if evidence.get("action") in {
                    "pickup",
                    "read",
                    "sit",
                    "hold",
                    "usehand",
                    "eatheld",
                }:
                    social = {
                        **social,
                        "compact_native": False,
                        "temperature": 0.28,
                        "use_checkpoint_memory": not shared,
                        "observation_reference_messages": grounded_redraft(
                            name, who, text, evidence, observed=False
                        ),
                    }
        expression_frame = frame
        if player_chat and not shared:
            from cardinal_dialogue import focus_conversation
            from cardinal_activity import focus_with_plan

            expression_frame = {
                **frame,
                "neuro": {
                    **captured.get("neuro", frame.get("neuro", {})),
                    "open_imagination": open_picture,
                },
            }
            with self.condition:
                focus = focus_with_plan(
                    open_picture, self.connectome.activity_proposals
                )
            if focus and not controls.get("adult_social_motivation"):
                from cardinal_desire import social_motivation

                tissue = {**captured.get("neuro", {}), "open_imagination": open_picture}
                motivation = social_motivation(
                    tissue, resident.relationships.get(who.casefold())
                )
                if motivation:
                    controls["adult_social_motivation"] = motivation
            if focus and controls.get("adult_social_motivation"):
                social["adult_social_motivation"] = controls["adult_social_motivation"]
            messages = focus_conversation(messages, social, focus)
            if focus:
                # Keep the current cue and conversational turn ahead of older exchanges.
                while len(messages) > 2 and measure(messages) > context_limit - budget:
                    del messages[1:3]
            if (food_context or {}).get("speech_retry"):
                social = {
                    **social,
                    "compact_native": False,
                    "seed": (social["seed"] + 65537) % (2**32),
                    "temperature": 0.6,
                }
                prefix = (
                    messages[0]["content"] + "\n"
                    if messages[0]["role"] == "system"
                    else ""
                )
                messages = [
                    dict(
                        role="system",
                        content=prefix
                        + "Answer the current speaker with one complete spoken sentence in your own words.",
                    ),
                    messages[-1],
                ]
        if simple_point:
            # Looking is already happening on the game thread. Speak from the resident's actual fixation.
            detail = (
                (
                    "At that spot you can make out "
                    + joint["block"].replace("_", " ")
                    + "."
                )
                if joint and joint["block"] != "air"
                else "You haven't identified an object at that spot."
            )
            directions = f"You are {name}. {who} just pointed something out. Describe the object you can make out in a few words."
            messages = [
                dict(role="system", content=directions + " " + detail),
                dict(role="user", content=text),
            ]
            social = {
                **social,
                "compact_native": False,
                "use_checkpoint_memory": False,
                "first_utterance": True,
                "temperature": 0.25,
            }
            if joint and joint["block"] != "air":
                messages[0]["content"] += (
                    " Name it in one short sentence. You may refer to it as SEEN_OBJECT."
                )
                social["observed_names"] = [joint["block"].replace("_", " ")]
                # The identification is checked against the actual fixation. A second ungrounded
                # decode of each token previously occupied the same GPU during every gaze reply.
                social.pop("observation_reference_messages", None)
            budget = min(budget, 32)
        printed = None
        if player_chat and not evidence:
            from cardinal_dialogue import requested_quotation

            if literal := requested_quotation(text):
                social = {**social, "quote_text": literal}
                review = False
        if hands and hands["verb"] == "read" and hand_result.get("state") == "done":
            printed = hand_result.get("item", {}).get("text")
            if printed and printed.strip():
                review = False
            else:
                printed = None

        def generate_pieces(prompt):
            nonlocal social
            if printed:
                return (printed,)
            if (
                kind == "chat"
                and not (social or {}).get("grounded_shared_reply")
                and (convention := roleplay_convention(frame, name, channel=channel))
                and convention not in prompt[0]["content"]
            ):
                if prompt[0]["role"] == "system":
                    prompt = [
                        dict(
                            prompt[0], content=prompt[0]["content"] + "\n" + convention
                        ),
                        *prompt[1:],
                    ]
                else:
                    prompt = [dict(role="system", content=convention), *prompt]
            if kind != "plan" and not (action_review or simple_point):
                prompt, social = spoken_identity(
                    prompt,
                    self_identity,
                    text,
                    social or {},
                    measure,
                    context_limit - budget,
                    convention=roleplay_convention(frame, name, channel=channel)
                    if kind == "chat"
                    else "",
                )
            if simple_point and joint and joint["block"] != "air":
                from cardinal_dialogue import describe_fixation

                if self.endpoint:
                    source = self.endpoint.speech
                elif self.stream is cardinal_stream:
                    source = self.stream
                else:

                    def source(turns, limit, *, social):
                        return (
                            self.stream(turns, limit)
                            if self.stream
                            else (self.generate(turns, limit),)
                        )

                return describe_fixation(
                    source, prompt, budget, social, joint, show_social_preview
                )
            if kind == "plan":
                if len(options) == 1:
                    return iter(options)
                if self.endpoint:
                    return (self.endpoint.choose(prompt, options),)
                if self.stream is cardinal_stream:
                    return self.stream(prompt, budget, options)
            elif self.endpoint or self.stream is cardinal_stream or heard:
                if self.endpoint:
                    source = self.endpoint.speech
                elif self.stream is cardinal_stream:
                    source = self.stream
                else:

                    def source(turns, limit, *, social):
                        return (
                            self.stream(turns, limit)
                            if self.stream
                            else (self.generate(turns, limit),)
                        )

                def choose_reply(turns, options):
                    if self.endpoint:
                        return self.endpoint.choose(turns, options, strict=True)
                    return "".join(self.stream(turns, 1, options)).strip()

                if simple_point:
                    from cardinal_dialogue import generated_speech

                    return generated_speech(
                        source,
                        prompt,
                        budget,
                        social,
                        retries.append,
                        show_social_preview,
                    )
                return free_speech(
                    source,
                    prompt,
                    budget,
                    social,
                    retries.append,
                    None if review else show_social_preview,
                    choose=choose_reply,
                )
            return (
                self.stream(prompt, budget)
                if self.stream
                else (self.generate(prompt, budget),)
            )

        first = None
        with regulating(expression_frame):
            # Retry a rejected draft from the model. Infrastructure errors stay out of character speech.
            attempts = 4 if measured_turn else 3
            for attempt in range(attempts):
                pieces = generate_pieces(messages)
                answer = ""
                try:
                    for piece in pieces:
                        with self.condition:
                            if (
                                session != self.session
                                or time.monotonic() - self.seen_at > 12
                            ):
                                raise ValueError("The game session ended during speech")
                            if kind in ("ambient", "plan") and epoch != self.interrupt:
                                return ""
                            if not piece:
                                continue
                            answer += piece
                            if first is None and answer.strip():
                                first = round(time.monotonic() - received, 3)
                            if kind != "plan" and not review:
                                self.active_speech["text"] = answer.strip()
                except ValueError as error:
                    if (
                        not measured_turn
                        or str(error)
                        != "Three generated turns failed the conversation checks"
                    ):
                        raise
                    answer = ""
                finally:
                    if hasattr(pieces, "close"):
                        pieces.close()
                answer = answer.strip()
                if not review:
                    break
                proof = receipt or None
                if (
                    proof is None
                    and already
                    and evidence.get("operation") == "meal recall"
                ):
                    proof = resident.last_meal
                named = not desired or bool(
                    set(desired.casefold().split())
                    & set(re.findall(r"[\w]+", answer.casefold()))
                )
                supported = (
                    supported_reply(answer, proof, self.action_model, evidence=evidence)
                    if answer and named
                    else None
                )
                if supported:
                    break
                with self.condition:
                    self.draft_reviews.append(
                        dict(
                            session=session,
                            prompt=text,
                            draft=answer,
                            attempt=attempt + 1,
                            evidence=evidence,
                            pictured=picture,
                            subject_match=bool(named),
                            world_supported=supported,
                        )
                    )
                if attempt + 1 == attempts:
                    raise ValueError(
                        "Generated speech failed to match the recorded state"
                    )
                retries.append(attempt + 1)
                social = {
                    **social,
                    "recent": (social["recent"] + [answer])[-5:],
                    "seed": (social["seed"] + 7919) % (2**32),
                }
                if evidence and not desired and not picture:
                    last_fact_pass = measured_turn and attempt >= 1
                    mode = dict(
                        dialogue=True,
                        record_only=last_fact_pass,
                        rephrase=last_fact_pass and attempt == 2,
                    )
                    revised = grounded_redraft(name, who, text, evidence, **mode)
                    if last_fact_pass:
                        # A speaker can confirm the same witnessed event on consecutive turns.
                        social = {
                            **social,
                            "recent": [],
                            "allow_repeat": True,
                            "compact_native": False,
                            "temperature": 0.20,
                        }
                    if measure(revised) <= context_limit - budget:
                        messages = revised
                        if measured_turn and not sequence:
                            social["observation_reference_messages"] = grounded_redraft(
                                name, who, text, evidence, observed=False, **mode
                            )
        speech_source = "checkpoint"
        if printed:
            speech_source = "book page"
        elif social and social.get("heard_speech"):
            speech_source = social.get("recall_rendering", "spoken memory")
        elif social and social.get("recall_rendering") == "quoted source":
            speech_source = "conversation quotation"
        elif social and social.get("recall_rendering") == "chosen activity":
            speech_source = "resident intention"
        elif social and social.get("quoted_item_field"):
            speech_source = "item label"
        elif social and social.get("profile_grounding") == "verified field":
            speech_source = "verified Java profile"
        elif (
            social
            and (social.get("visual_fixation") or {}).get("rendering")
            == "verified visual label"
        ):
            speech_source = "visual observation"
        if not answer:
            raise ValueError("The model returned empty speech")
        if kind == "plan":
            if answer not in options:
                raise ValueError("Invalid motor intent")
            from cardinal_regulation import executive_plan

            arbitration = executive_plan(
                frame.get("neuro", {}), proposal, options, answer
            )
            if arbitration:
                answer = arbitration["choice"]
            appraisal = semantic_appraisal(answer)
            with self.condition:
                if epoch != self.interrupt or session != self.session:
                    return ""
                visual = self.connectome.open_imagination
                imagined = frame.get("neuro", {}).get("open_imagination") or {}
                current_scene = visual.snapshot() if visual else {}
                if (
                    plan_start.get("manual") or current_scene.get("manual")
                ) and plan_start.get("id") != current_scene.get("id"):
                    return ""
                revision = imagination_revision(imagined)
                visual_episode = None
                if visual and not focus_job:
                    if hasattr(visual, "intention"):
                        visual_episode = visual.intention(proposal, session)
                    elif answer == "imagine the activity":
                        visual_episode = visual.request(
                            proposal,
                            "resident's own activity proposal",
                            session,
                            self.connectome.emotions,
                            manual=False,
                        )
                cognitive = self.connectome.language_event(appraisal, "intention")
                embodied = {"look left": "turnleft", "look right": "turnright"}.get(
                    answer
                )
                if frame.get("life", {}).get("postures_available"):
                    embodied = {
                        "sit down": "sit",
                        "lie down": "lie",
                        "crawl": "crawl",
                        "stand up": "stand",
                    }.get(answer, embodied)
                if (
                    embodied
                    and not self.hand_command
                    and voluntary_action_ready(frame.get("neuro", {}))
                ):
                    self.hand_command = dict(
                        id=time.time_ns() // 1000, verb=embodied, source="plan"
                    )
                self.plan = dict(
                    action="observe" if embodied else answer,
                    choice=answer,
                    tick=frame["tick"],
                    offered_steps=list(options),
                    target=physical_options.get(answer),
                    feedback=cognitive,
                    imagined_connection=association,
                    regulation=frame.get("neuro", {}).get("regulation"),
                    source=self.endpoint.name if self.endpoint else "Cardinal-M",
                )
                if addressee := next(
                    (
                        a
                        for a in frame.get("avatars", ())
                        if a.get("id") and answer == "speak to " + str(a.get("name"))
                    ),
                    None,
                ):
                    episode = focus_job["episode"] if focus_job else None
                    same = (
                        episode is not None
                        and self.planned_speech.get("episode") == episode
                        and self.planned_speech.get("recipient") == addressee["id"]
                        and self.planned_speech.get("activity", "").casefold()
                        == proposal.casefold()
                    )
                    if not same:
                        self.planned_speech = dict(
                            activity=proposal,
                            recipient=addressee["id"],
                            listener=addressee["name"],
                            episode=episode,
                            state="ready",
                            expires=time.monotonic() + 180,
                        )
                    self.plan.update(action="observe", conversation=self.planned_speech)
                proposals = self.connectome.activity_proposals
                if (
                    focus_job
                    and proposals
                    and proposals[-1].get("stage") == "proposal"
                    and proposals[-1].get("scene_id") == focus_job["episode"]
                ):
                    proposals = proposals[:-1]
                self.connectome.activity_proposals = (
                    proposals
                    + [
                        dict(
                            activity=proposal,
                            tick=frame["tick"],
                            first_step=answer,
                            source=self.plan["source"],
                            **(
                                {"decision_source": decision_source}
                                if focus_job
                                else {}
                            ),
                            **(
                                {
                                    "scene_id": revision[0],
                                    "scene_routes": list(revision[1]),
                                }
                                if revision
                                else {}
                            ),
                            **(
                                {"recall_sources": recall_sources}
                                if recall_sources
                                else {}
                            ),
                        )
                    ]
                )[-8:]
                self.plan["activity"] = proposal
                if arbitration:
                    self.plan["executive"] = arbitration
                if revision:
                    self.last_planned_scene = revision
                if food_goal:
                    self.plan["considered_food"] = dict(
                        item=food_goal["item"],
                        source=food_goal["source"],
                        offered=food_choice,
                    )
                if food_choice and answer == food_choice:
                    self.plan["action"] = self.enact_food_plan(
                        self.frame, food_goal, answer
                    )
                if answer == "imagine the activity":
                    self.connectome.visual.intention(
                        "imagine " + proposal, session, self.frame["tick"]
                    )
                    if visual_episode:
                        self.plan["visual_episode_id"] = visual_episode["id"]
                else:
                    self.connectome.visual.intention(
                        answer, session, self.frame["tick"]
                    )
                if answer.startswith("imagine "):
                    self.plan["action"] = "observe"
                if answer in physical_options:
                    self.plan["action"] = "observe"
            return answer
        # Resolve the language work before acquiring the snapshot writer. A hit may have arrived.
        appraisal = semantic_appraisal(answer)
        with self.condition:
            if session != self.session or time.monotonic() - self.seen_at > 12:
                raise ValueError("The game session ended before speech was ready")
            cognitive = self.connectome.language_event(appraisal, "speech")
            self.frame["neuro"] = {
                **self.frame.get("neuro", {}),
                **self.connectome.readout(),
            }
            neural_memory = self.connectome.save_dynamic()
        with self.lock:
            latest = Resident.load(self.state)
            latest.update_connectome(neural_memory)
            speech_receipt = latest.record_speech(
                who,
                text,
                answer,
                self.endpoint.model if self.endpoint else "Cardinal-M",
            )
            speech_receipt["source"] = speech_source
            if player_chat and captured.get("place"):
                speech_receipt["experienced_place"] = str(captured["place"])[:120]
            if heard:
                speech_receipt["recalled_utterance"] = {
                    "event": heard["event"],
                    "sequence": heard["seq"],
                    "kind": heard["kind"],
                }
            if sequence:
                speech_receipt["action_sequence"] = evidence
            if social and social.get("visual_fixation"):
                speech_receipt["visual_fixation"] = social["visual_fixation"]
            if social and social.get("profile_grounding"):
                speech_receipt["profile_grounding"] = social["profile_grounding"]
            if scope:
                speech_receipt["chat_scope"] = scope
            if social and social.get("choice_receipt"):
                speech_receipt["preference"] = social["choice_receipt"]
            if social and social.get("addressed_subject"):
                from cardinal_planned_speech import record_final_subject

                social["topic_feedback"] = record_final_subject(
                    social["addressed_subject"][1], answer, social.get("topic_feedback")
                )
                speech_receipt["topic_evidence"] = dict(social["topic_feedback"])
            if social and (field := social.get("item_label_fact")):
                speech_receipt["item_label"] = dict(field)
            if printed:
                speech_receipt["book"] = {
                    k: hand_result["item"][k]
                    for k in ("name", "author", "page")
                    if k in hand_result["item"]
                }
            from cardinal_regulation import regulation_state

            speech_receipt["physiology"] = dict(
                regulation_state(expression_frame) or {}
            )
            if motivation := controls.get("adult_social_motivation"):
                speech_receipt["adult_social_motivation"] = dict(motivation)
            if player_chat and social.get("focus_episode") is not None:
                speech_receipt["focus_episode"] = social["focus_episode"]
                speech_receipt["focus_inputs"] = social["focus_inputs"]
                speech_receipt["focus_redrafted"] = bool(social.get("focus_redrafted"))
                speech_receipt["felt_state_elaborated"] = bool(
                    social.get("focus_elaborated")
                )
                if expression := social.get("focus_expression"):
                    speech_receipt["felt_expression_axis"] = expression[0]
                if measurement := social.get("reported_measurement"):
                    speech_receipt["reported_measurement"] = dict(measurement)
            if player_chat:
                speech_receipt["conversation_version"] = CONVERSATION_VERSION
            if event:
                speech_receipt["chat_event"] = event
            if who and channel in (None, "public"):
                latest.remember(f'{who} said, "{text}"', 0.4)
            if request_id:
                latest.last_request = dict(
                    id=request_id,
                    kind="speech",
                    spoken_or_proposed=answer,
                    executed=None,
                )
                latest.processed[request_id] = latest.last_request
            latest.save(self.state)
        with self.condition:
            if player_chat and social.get("focus_episode") is not None:
                self.focus_speech = dict(
                    episode=social["focus_episode"],
                    speaker=who,
                    inputs=social["focus_inputs"],
                    words=answer,
                    topic_evidence=social.get("topic_feedback"),
                    motivation=controls.get("adult_social_motivation") or {},
                )
            self.counter += 1
            elapsed = round(time.monotonic() - received, 3)
            cmd = dict(
                seq=self.counter,
                text=answer,
                id=self.active_speech["id"],
                recipient=recipient,
            )
            if channel:
                cmd["channel"] = channel
            if event:
                cmd["turn"] = event
                self.delivery.finish(session, event, cmd)
            self.out.append(cmd)
            if player_chat:
                self.opportunities.after_contact = (
                    time.monotonic() + self.opportunities.quiet_seconds
                )
            self.condition.notify_all()
            self.recent.append(
                dict(
                    kind=kind,
                    text=answer,
                    speaker=who,
                    question=text if kind == "chat" else None,
                    turn_id=event,
                    decision=decision,
                    speech_source=speech_source,
                    table=meal,
                    hands=hand_result,
                    seconds=elapsed,
                    first_text_seconds=first,
                    first_preview_seconds=min(
                        (t for t in (first_preview, first) if t is not None),
                        default=None,
                    ),
                    perceptual_choice=False,
                    embodied_choice=False,
                    motor_report=bool(evidence),
                    body_evidence=evidence,
                    pictured=picture,
                    redrafts=len(retries),
                    speech_receipt=speech_receipt,
                    feedback=cognitive,
                )
            )
        return answer

    def speech_loop(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopping or self.pending)
                if self.stopping:
                    return
                item = min(
                    self.pending,
                    key=lambda x: {"chat": 0, "injury": 1, "ambient": 2, "plan": 3}[
                        x[1]
                    ],
                )
                self.pending.remove(item)
                session, kind, text, who, received, recipient, gesture, food_context = (
                    item
                )
            try:
                self.generate_reply(
                    session,
                    text,
                    who,
                    kind,
                    received,
                    recipient=recipient,
                    gesture=gesture,
                    food_context=food_context,
                )
            except Exception as error:
                # Isolate a failed provider/turn at the worker boundary so subsequent players can still speak.
                if not isinstance(error, (OSError, ValueError, RuntimeError)):
                    import traceback

                    traceback.print_exc()
                with self.condition:
                    self.recent.append(
                        dict(
                            kind="speech error",
                            question=text if kind == "chat" else None,
                            text=str(error)[:160],
                        )
                    )
                    event = (food_context or {}).get("turn_id")
                    if (
                        kind == "chat"
                        and event
                        and session == self.session
                        and not self.stopping
                    ):
                        transient = (
                            isinstance(error, OSError)
                            or str(error)
                            == "Three generated turns failed the conversation checks"
                        )
                        if transient and self.delivery.retry_speech(session, event):
                            self.pending.appendleft(
                                (
                                    session,
                                    kind,
                                    text,
                                    who,
                                    received,
                                    recipient,
                                    gesture,
                                    {**food_context, "speech_retry": True},
                                )
                            )
                            self.condition.notify_all()
                            continue
                        name = (
                            self.endpoint.name
                            if self.endpoint
                            else self.frame.get("body", "The resident")
                        )
                        self.delivery_notice(
                            session,
                            event,
                            recipient,
                            f"{name}'s reply could not be generated. The controller saved your message.",
                            channel=food_context.get("channel"),
                        )
                    if kind == "ambient" and self.session == session:
                        self.last_observation = None
