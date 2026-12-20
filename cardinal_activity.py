"""Open-ended private activity proposals from a resident's current observations."""

import json
from functools import lru_cache


def audible_event(frame):
    sound = frame.get("sound") or {}
    tick = sound.get("tick")
    if (
        isinstance(tick, int)
        and 0 <= frame.get("tick", -1) - tick < 100
        and sound.get("strength", 1) > 0
    ):
        return sound
    return {}


def current_scene_feedback(dream):
    attention = (dream or {}).get("scene_attention") or {}
    if attention.get("episode") is not None and attention["episode"] == dream.get("id"):
        return attention
    return {}


def held_focus(dream):
    """Join the controller's episode to the actual associative and visual recordings."""
    if not dream or not dream.get("controller_focus"):
        return None
    paths = current_scene_feedback(dream).get("paths", {})
    recalled = paths.get("thought", {}).get("recalled")
    if not recalled or recalled != dream.get("subject"):
        return None
    focus = {"episode": dream["id"], "thought": recalled}
    if dream.get("felt_needs"):
        focus["drives"] = dict(dream["felt_needs"])
    if dream.get("drink_receipt"):
        focus["drink"] = dict(dream["drink_receipt"])
    impression = paths.get("image", {}).get("description")
    if impression:
        focus["image"] = impression
    if subjects := paths.get("image", {}).get("associations"):
        focus["visual_subjects"] = list(subjects[:3])
    return focus


def focus_with_plan(dream, proposals):
    focus = held_focus(dream)
    if focus:
        routes = current_scene_feedback(dream).get("paths", {})
        latest = next(
            (
                row
                for row in reversed(proposals)
                if row.get("scene_id") == focus["episode"]
                and row.get("decision_source")
                and set(row.get("scene_routes", ())) <= routes.keys()
            ),
            None,
        )
        if latest:
            focus["plan"] = latest["activity"]
    return focus


def salient_need(focus):
    """Pick a clearly dominant measured drive when a question leaves the subject open."""
    needs = sorted((focus or {}).get("drives", {}).items(), key=lambda pair: -pair[1])
    if (
        needs
        and needs[0][1] >= 0.60
        and (len(needs) == 1 or needs[0][1] - needs[1][1] >= 0.15)
    ):
        return needs[0]
    return None


def listeners_in_reach(frame):
    return [
        a
        for a in frame.get("avatars", ())
        if a.get("id")
        and a.get("name")
        and a.get("detail") == "clear"
        and a.get("distance", 99) <= 10
    ]


def imagination_revision(dream):
    """Identify the feedback actually available when a plan starts."""
    attention = current_scene_feedback(dream)
    paths = attention.get("paths", {})
    available = tuple(name for name in ("thought", "image") if name in paths)
    return (attention["episode"], available) if available else None


def recalled_picture(dream):
    image = current_scene_feedback(dream).get("paths", {}).get("image", {})
    description = image.get("description")
    if not description or dream.get("status") != "Ready":
        return {}
    return dict(
        decoded_subject=description,
        description=description,
        origin=dream.get("origin"),
        tick=dream.get("signal_tick"),
    )


def activity_observations(frame):
    """Summarize the resident's current situation for voluntary activity or speech."""
    brain = frame.get("neuro", {})
    emotions = sorted(brain.get("emotions", {}).items(), key=lambda pair: -pair[1])
    dream = brain.get("open_imagination") or {}
    facts = {
        key: frame[key]
        for key in ("place", "day", "surroundings", "ahead", "food", "health")
        if key in frame
    }
    eye = dream.get("resident_eye") or {}
    if eye.get("interpretation"):
        facts["visual_impression"] = eye["interpretation"]["description"]
    hand = frame.get("player_action", {})
    held = next(
        (
            i["name"]
            for i in hand.get("items", [])
            if i.get("slot") == hand.get("hotbar", 1) - 1
        ),
        hand.get("held"),
    )
    if held and held != "air":
        facts["holding"] = held
    if hand.get("ground_items"):
        facts["items_within_sight_or_reach"] = [
            i["name"] for i in hand["ground_items"][:4]
        ]
    sound = audible_event(frame)
    if sound.get("kind"):
        facts["recent_sound"] = {
            k: sound[k] for k in ("kind", "direction", "muffled") if k in sound
        }
    facts["current_feelings"] = {
        key: round(float(value), 2) for key, value in emotions[:3]
    }
    if frame.get("avatars"):
        facts["nearby"] = [a.get("name", "someone") for a in frame["avatars"][:3]]
    if frame.get("objects"):
        facts["nearby_objects"] = [o.get("kind") for o in frame["objects"][:4]]
    if picture := recalled_picture(dream):
        facts["decoded_mental_image"] = picture["description"][:180]
    scene = current_scene_feedback(dream)
    thought = scene.get("paths", {}).get("thought", {}).get("recalled")
    if thought:
        facts["thought_in_working_memory"] = thought
    for route, field in (
        ("thought", "working_thought_associations"),
        ("image", "associations_from_imagery"),
    ):
        ideas = scene.get("paths", {}).get(route, {}).get("associations")
        if ideas:
            facts[field] = ideas
    rises = [s["activity"] for s in scene.get("shifts", ()) if s["delta"] > 0]
    if rises:
        facts["activities_brought_to_mind"] = rises
    return facts


def activity_messages(frame, name, recent, relationships=None):
    # Prior plans are supplied to the decoder's native repetition control. They
    # are not sensory input and must not become examples in the proposal prompt.
    facts = activity_observations(frame)
    focus = held_focus(frame.get("neuro", {}).get("open_imagination"))
    if relationships is not None:
        from cardinal_desire import social_motivation

        present = [a["name"] for a in listeners_in_reach(frame)]
        feelings = {
            person: measured
            for person in present[:3]
            if (
                measured := social_motivation(
                    frame.get("neuro", {}), relationships.get(person.casefold())
                )
            )
        }
        if feelings:
            facts["my_feelings_around_each_person"] = feelings
    if focus:
        scene = {
            k: facts[k]
            for k in (
                "current_feelings",
                "place",
                "nearby",
                "my_feelings_around_each_person",
            )
            if k in facts
        }
        scene.update(focus)
        scene.pop("episode")
        if "adult_scene_listeners" in frame:
            scene["people_open_to_adult_invitations"] = [
                a["name"]
                for a in listeners_in_reach(frame)
                if a["id"] in frame["adult_scene_listeners"]
            ]
        return [
            dict(
                role="system",
                content=f"You are {name}, writing a private plan. These are your current experiences.\n"
                + json.dumps(scene, ensure_ascii=False),
            ),
            dict(
                role="user",
                content="Choose one concrete thing you want to do next. Use a detail of your present feeling or imagined scene. You can explore a fantasy privately, speak, or propose a specific shared activity to someone who is open to it. Write your own activity in a few words beginning with the action.",
            ),
        ]
    observations = json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
    return [
        dict(
            role="system",
            content=f"You are {name}. Here are your current surroundings and feelings.\n"
            + observations,
        ),
        dict(
            role="user",
            content="What do you feel like doing or imagining next? Give the activity in a few words. Start with the action.",
        ),
    ]


def activity_phrase(text):
    # Display and store plain model output. It can never become an executable command.
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if not lines:
        raise ValueError("The resident proposed no activity")
    return " ".join(lines[0].strip("*").split())[:200]


@lru_cache(maxsize=1)
def action_readout():
    """Fit a small ridge head on sentence embeddings. Its labels describe form, never a resident's preferences."""
    import torch
    from embodied_policy import features

    examples = (
        (
            1,
            (
                "Draw a map of the garden",
                "Swim",
                "Read",
                "Sleep",
                "Walk",
                "Wait a moment",
                "Dance",
                "Rest",
                "I want to tell her how I feel",
                "Find somewhere to drink",
                "Decide how much closeness I want",
                "Take a walk outside",
                "Sketch a new pattern",
                "Ask my friend what they'd like",
                "Think about the idea",
                "Sit alone and watch the leaves",
                "I'd rather spend some time to myself",
                "I will care for the plants",
                "Swimming through the shallows",
                "Work out what I want to say",
                "Compose a tune for the rain",
            ),
        ),
        (
            -1,
            (
                "No.",
                "Yes.",
                "No thanks",
                "Okay",
                "Possibly",
                "Sure thing",
                "No way",
                "I don't know",
                "Nothing.",
                "You're right",
                "I can't help with that request",
                "I'm not interested in that",
                "It looks nice",
                "You asked me that already",
                "What do you mean?",
                "Maybe later",
                "That's kind of you",
                "Absolutely",
                "I can't answer that",
                "I'm a language model",
                "I feel happy",
            ),
        ),
    )
    sentences = [line for _, group in examples for line in group]
    x = torch.nn.functional.normalize(
        torch.cat(
            [features(sentences[i : i + 12]) for i in range(0, len(sentences), 12)]
        ),
        dim=1,
    )
    y = torch.tensor([score for score, group in examples for _ in group], dtype=x.dtype)
    mean = x.mean(0)
    centered = x - mean
    weights = centered.T @ torch.linalg.solve(
        centered @ centered.T + 0.15 * torch.eye(len(y)), y - y.mean()
    )
    return weights, y.mean() - mean @ weights


def focused_activity_supported(proposal, focus):
    """Check for a real activity with evidence of a link to the current thought. The model supplies the words."""
    import torch.nn.functional as F
    from embodied_policy import vector

    if not proposal or proposal.endswith("?"):
        return False
    normalized = F.normalize(vector(proposal), dim=0)
    weights, bias = action_readout()
    if float(normalized @ weights + bias) <= 0:
        return False
    # A generic scene colour or the room décor alone cannot establish relevance to the subject.
    subjects = [focus["thought"]]
    if need := salient_need(focus):
        subjects.append(need[0].replace("_", " "))
    return (
        max(float(normalized @ F.normalize(vector(topic), dim=0)) for topic in subjects)
        >= 0.22
    )


def focus_options(frame, focus):
    """Generate available private and social choices from this episode when free generation fails."""
    scene = current_scene_feedback(frame.get("neuro", {}).get("open_imagination"))
    image = scene.get("paths", {}).get("image", {}).get("associations", ())
    listeners = listeners_in_reach(frame)[:3]
    people = [a["name"] for a in listeners]
    options = [
        "Explore what draws me to the idea",
        "Decide which part of this thought I'd like to act on",
        "Take a little space to sort out my feelings",
    ]
    need = salient_need(focus)
    if need:
        feeling = need[0].replace("_", " ")
        options = [
            f"Explore what my {feeling} feels like",
            f"Take a quiet moment with my {feeling}",
        ]
        if need[0] == "sexual_desire":
            from quinella_encounters import suggested_scopes

            options.append("Daydream privately about a moment of intimacy")
            eligible = [
                a
                for a in listeners
                if a["id"] in frame.get("adult_scene_listeners", ())
            ]
            if eligible:
                scopes = suggested_scopes(focus["thought"])[
                    : 3 if len(eligible) == 1 else 2
                ]
                for listener in eligible:
                    options.extend(
                        f"Ask {listener['name']} about {scope}" for scope in scopes
                    )
    if image and isinstance(image[0], str):
        options.append("Picture " + image[0][:74] + " more closely")
    if people:
        subject = (
            "my " + need[0].replace("_", " ") if need else "what I've been imagining"
        )
        options.extend([f"Tell {person} about {subject}" for person in people[:3]])
    if focus.get("drives", {}).get("thirst", 0) >= 0.5 and not focus.get("drink"):
        water = frame.get("player_action", {}).get("water_access", {})
        options.append(
            "Drink from my water bottle"
            if water.get("bottle")
            else "Find some drinking water"
        )
    return options


def resolve_focused_activity(draft, messages, frame, focus, select):
    if draft and draft.strip():
        proposed = activity_phrase(draft)
        if focused_activity_supported(proposed, focus):
            return proposed, "generation"
    options = focus_options(frame, focus)
    prompt = [
        messages[0],
        dict(
            role="user",
            content="Which of these activities would you choose next, given your present thought and feelings?",
        ),
    ]
    chosen = select(prompt, options)
    if chosen not in options:
        raise ValueError("The checkpoint did not select an available activity")
    return chosen, "model choice from available activities"
