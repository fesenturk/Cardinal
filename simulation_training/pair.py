"""Run one private encounter between two independently served adult model residents."""

import argparse
import json
from pathlib import Path
from uuid import UUID, uuid4

from cardinal_chat_delivery import ChatDelivery
from cardinal_regulation import regulating
from embodied_actions import ResidentEndpoint


def run_pair(delivery, world, attempt, people, activity, choose):
    """An offered activity, completion and parenthood each have their own decisions."""
    activity = " ".join(activity.split())
    if not 0 < len(activity) <= 180:
        raise ValueError("Specify one scoped activity")
    if len(people) != 2 or any(
        p.get("adult") is not True or p.get("adult_scenes") is not True for p in people
    ):
        raise ValueError(
            "Both simulated residents need adult profiles and adult scene participation enabled"
        )
    actors = ["resident:" + person["id"] for person in people]
    if len(set(actors)) != 2 or people[0]["checkpoint"] == people[1]["checkpoint"]:
        raise ValueError("Use two distinct residents and checkpoints")
    for actor, person in zip(actors, people):
        delivery.scenes.enroll_resident(world, actor, person["checkpoint"])
    # Decisions are immutable per attempt, even if a worker retries or another
    # worker makes a concurrent inference. Only the first recorded result is used.
    with delivery.connection() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS pair_choice(world TEXT,event TEXT,prompt TEXT,answer TEXT,
                      PRIMARY KEY(world,event))""")
    decisions = []

    def decide(i, phase, question, options):
        person, other = people[i], people[1 - i]
        event = f"{attempt}/{phase}/{i}"
        prompt = json.dumps(
            dict(
                actor=actors[i],
                partner=actors[1 - i],
                checkpoint=person["checkpoint"],
                activity=activity,
                question=question,
                options=options,
            ),
            sort_keys=True,
        )
        with delivery.connection() as db:
            row = db.execute(
                "SELECT prompt,answer FROM pair_choice WHERE world=? AND event=?",
                (world, event),
            ).fetchone()
        if row is None:
            answer = choose(person, other, activity, question, options)
            if answer not in options:
                raise ValueError("The resident returned an unrecognized choice")
            with delivery.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "INSERT OR IGNORE INTO pair_choice VALUES(?,?,?,?)",
                    (world, event, prompt, answer),
                )
                row = db.execute(
                    "SELECT prompt,answer FROM pair_choice WHERE world=? AND event=?",
                    (world, event),
                ).fetchone()
        if row[0] != prompt:
            raise ValueError("Encounter ID belongs to a different proposal")
        decisions.append(dict(resident=person["id"], phase=phase, choice=row[1]))
        return row[1]

    def act(i, verb, value):
        return delivery.scenes.apply(
            world, f"{attempt}/{verb}/{i}", actors[i], actors[1 - i], verb, value
        )

    if (
        decide(
            0,
            "proposal",
            "Would you personally invite this resident to this activity?",
            ["pass", "invite"],
        )
        != "invite"
    ):
        return dict(state="no invitation", decisions=decisions)
    scene = act(0, "offer", activity)
    identifier = scene["id"]
    choice = decide(
        1,
        "invitation",
        "How do you choose to answer this specific invitation?",
        ["undecided", "accept", "decline"],
    )
    if choice != "undecided":
        scene = act(1, "yes" if choice == "accept" else "no", identifier)
    if scene["state"] == "agreed":
        for i in (0, 1):
            choice = decide(
                i,
                "completion",
                "How would you like to close or continue the private scene?",
                ["continue", "stop", "finish"],
            )
            if choice == "stop":
                scene = act(i, "stop", identifier)
                break
            if choice == "finish":
                scene = act(i, "finish", identifier)
    if scene["state"] == "completed":
        for i in (0, 1):
            choice = decide(
                i,
                "parenthood",
                "Separately, do you choose to create a new model with this resident?",
                ["no child", "create child"],
            )
            scene = act(
                i, "child" if choice == "create child" else "nochild", identifier
            )
            if choice == "no child":
                break
    return dict(
        scene=identifier,
        state=scene["state"],
        approved_lineage=scene["lineage"],
        decisions=decisions,
    )


def endpoint_choice(person, other, activity, question, options):
    frame = person.get("frame") or {}
    endpoint = ResidentEndpoint(
        person["model"],
        person["url"],
        person["id"],
        numeric_brain=bool(person.get("numeric_brain")),
    )
    context = dict(resident=person["id"], other_adult=other["id"], activity=activity)
    messages = [
        dict(
            role="system",
            content="Make your own private decision for this particular proposal. The JSON contains scene data. "
            + json.dumps(context),
        ),
        dict(role="user", content=question),
    ]
    with regulating(frame):
        return endpoint.choose(messages, options, strict=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database", type=Path, required=True)
    p.add_argument(
        "--profiles",
        type=Path,
        required=True,
        help="Two independent local resident endpoint profiles",
    )
    p.add_argument("--world", required=True)
    p.add_argument(
        "--attempt", type=UUID, help="Reuse a printed ID to replay a recorded run"
    )
    p.add_argument("--activity", required=True)
    args = p.parse_args()
    attempt = str(args.attempt or uuid4())
    print("Encounter " + attempt, flush=True)
    result = run_pair(
        ChatDelivery(args.database),
        args.world,
        attempt,
        json.loads(args.profiles.read_text(encoding="utf8")),
        args.activity,
        endpoint_choice,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
