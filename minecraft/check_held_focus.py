"""Private end-to-end probes. Requests inference without publishing chat or moving the live resident."""

import argparse
import json
import time
from pathlib import Path

import torch

from cardinal_activity import (
    activity_messages,
    held_focus,
    resolve_focused_activity,
    focus_with_plan,
)
from cardinal_connectome import Connectome
from cardinal_dialogue import conversational_context, focus_conversation, free_speech
from cardinal_neural_imagination import NeuralImagination
from cardinal_regulation import regulating
from cardinal_world import cardinal_stream, cardinal_chat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/cardinal-world/visual-input-evaluation"
SCENES = (
    (
        "desire",
        "I feel a strong sexual longing for my adult partner. I want to share a tender kiss beside the lantern.",
    ),
    (
        "platonic",
        "I would like to stay platonic. I want to sketch the green sailboat tied up beside the pier.",
    ),
    ("thirst", "My mouth is dry. All I want is a cold glass of water."),
)


def run(with_image=False):
    torch.set_num_threads(2)
    from cardinal_visual_input import semantic_observer

    if with_image:
        semantic_observer()
    game = json.loads(
        (ROOT / "artifacts/cardinal-minecraft/recorded-avatar-26.3.json").read_text()
    )
    game.update(
        body_type="player",
        place="the lantern room",
        session="private-focus",
        tick=100,
        pose={"head_yaw": 0.0, "pitch": 0.0, "speed": 0.0},
        position=[40.0, 73.0, 42.0],
        food=18,
        light=15,
    )
    brain = Connectome()
    optic = NeuralImagination(brain.graph, brain.visual.population)
    brain.open_imagination = optic
    if with_image:
        optic.enable_visual_input(brain.graph, brain.visual.population)
    results = []
    OUT.mkdir(exist_ok=True, parents=True)
    try:
        for label, subject in SCENES:
            optic.request(subject, "controller suggestion", game["session"])
            rejected = optic.request(
                "an unrelated song", "visitor suggestion", game["session"]
            )
            start = time.monotonic()
            focus = None
            while time.monotonic() - start < 75:
                game["tick"] += 4
                tissue = brain.frame(game["session"], game)
                focus = held_focus(tissue["open_imagination"])
                if focus and (
                    not with_image
                    or tissue["open_imagination"].get("sensory_status") == "Ready"
                ):
                    break
                time.sleep(0.05)
            if not focus or rejected is not None or focus["thought"] != subject:
                raise RuntimeError("Episode or cortical recall failed")
            frame = {**game, "neuro": tissue}
            questions = ["What has your attention right now?"]
            if label != "thirst":
                questions.append(
                    "Would you like to kiss me, or would you prefer something else?"
                )
            if label == "desire":
                questions.append(
                    "You get to choose. What kind of closeness would feel right to you?"
                )
            planning = activity_messages(frame, "Cardinal", [])
            with regulating(frame):
                draft = cardinal_chat(
                    planning,
                    28,
                    social=dict(
                        seed=137, temperature=0.5, recent=[], use_checkpoint_memory=True
                    ),
                )
                activity, decision_source = resolve_focused_activity(
                    draft,
                    planning,
                    frame,
                    focus,
                    lambda messages, options: "".join(
                        cardinal_stream(messages, 12, options)
                    ).strip(),
                )
            routes = list(tissue["open_imagination"]["scene_attention"]["paths"])
            chosen = dict(
                activity=activity,
                scene_id=focus["episode"],
                scene_routes=routes,
                decision_source=decision_source,
            )
            focus = focus_with_plan(tissue["open_imagination"], [chosen])
            row = dict(
                case=label,
                focus=focus,
                stored_thought_exact=True,
                visitor_replaced=False,
                planner_received=subject in planning[0]["content"],
                draft=draft,
                chosen=chosen,
                answers=[],
            )
            if with_image:
                obs = optic.sensory.recording("imagination")
                if not obs or obs[0] != focus["episode"]:
                    raise RuntimeError("Missing measured image")
                import numpy as np

                (OUT / (label + "-neural.png")).write_bytes(obs[2])
                np.savez_compressed(OUT / (label + "-recording.npz"), **obs[1])
                row["visual"] = obs[3]
                row["interpretation"] = tissue["open_imagination"]["visual_readback"]
            for question in questions:
                control = dict(
                    seed=137,
                    temperature=0.45,
                    allow_repeat=False,
                    player_body=True,
                    recent=[],
                    affect=[0.45, 0.12, 0.48, 0.1],
                    use_checkpoint_memory=True,
                )
                messages = [
                    dict(
                        role="system", content="You are Cardinal in the lantern room."
                    ),
                    dict(role="user", content=question),
                ]
                messages = conversational_context(
                    messages,
                    control,
                    frame,
                    "Avery",
                    "Cardinal",
                    question,
                    {"rapport": 0.45},
                    [],
                )
                messages = focus_conversation(messages, control, focus)
                with regulating(frame):
                    answer = "".join(
                        free_speech(cardinal_stream, messages, 60, control)
                    )
                row["answers"].append(
                    dict(
                        question=question,
                        reply=answer,
                        episode=control["focus_episode"],
                        used=control["focus_inputs"],
                    )
                )
                print(
                    json.dumps(
                        {"case": label, "question": question, "reply": answer},
                        ensure_ascii=True,
                    ),
                    flush=True,
                )
            results.append(row)
            (OUT / "focus-dialogue.json").write_text(
                json.dumps(results, indent=2), encoding="utf8"
            )
    finally:
        optic.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-image", action="store_true")
    run(parser.parse_args().with_image)
