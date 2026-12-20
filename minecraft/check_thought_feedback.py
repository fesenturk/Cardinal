"""Paired interventions on the actual recurrent brain, with fixed sensor readings and noise."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_activity import (
    activity_observations,
    imagination_revision,
    recalled_picture,
)
from cardinal_connectome import Connectome
from cardinal_neural_imagination import NeuralImagination
from cardinal_optic_recognition import describe
from cardinal_scene_attention import SceneAttention


@torch.inference_mode()
def exchange_recorded_images(eye, recordings, baseline):
    """Substitute only the already-recorded optical field at its return to cognition."""
    trials = []
    for thought, working in recordings.items():
        responses = []
        for source, sensory in recordings.items():
            attention = SceneAttention(eye.working_pattern)
            attention.thought(1, working["cortical"], eye.concepts)
            observed = describe(
                sensory["field"], eye.read_image, include_distribution=True
            )
            attention.image(
                1, observed["distribution"], eye.read_image[1], eye.concepts
            )
            rows = {r["activity"]: r for r in attention.rank(baseline)}
            responses.append(
                dict(
                    image_source=source,
                    image_sha256=sensory["sha256"],
                    visual_matches=observed["nearest"],
                    activities=rows,
                )
            )
        left, right = (r["activities"] for r in responses)
        assert all(left[k]["thought_delta"] == right[k]["thought_delta"] for k in left)
        differences = {k: round(right[k]["share"] - left[k]["share"], 5) for k in left}
        strongest = max(differences, key=lambda k: abs(differences[k]))
        if abs(differences[strongest]) < 0.001:
            raise AssertionError(
                "The two different optic recordings produced indistinguishable choices"
            )
        trials.append(
            dict(
                working_thought=thought,
                input_pattern_sha256=hashlib.sha256(
                    working["cortical"].contiguous().numpy().tobytes()
                ).hexdigest(),
                images=responses,
                largest_activity_change=dict(
                    activity=strongest, delta=differences[strongest]
                ),
            )
        )
    return trials


def run():
    torch.set_num_threads(2)
    room = json.loads(
        (ROOT / "artifacts/cardinal-minecraft/recorded-avatar-26.3.json").read_text()
    )
    room.update(
        tick=0,
        pose={"head_yaw": 0.0, "speed": 0.0},
        interoception={},
        player_action={"held": "air"},
    )
    results = []
    recordings = {}
    for subject in (
        "Fishing at a river with a friend",
        "Reading a book quietly in the library",
    ):
        for direct, image in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            brain = Connectome()
            eye = NeuralImagination(brain.graph, brain.visual.population)
            brain.open_imagination = eye
            tissue = eye.attention

            def clamp_thought(episode, cortex, names):
                tissue.episode = episode
                tissue.phase = "thought"
                tissue.cortex = torch.zeros_like(cortex)

            def clamp_image(episode, posterior, labels, names):
                tissue.episode = episode
                tissue.phase = "image"

            try:
                with (
                    patch.object(
                        tissue, "thought", tissue.thought if direct else clamp_thought
                    ),
                    patch.object(
                        tissue, "image", tissue.image if image else clamp_image
                    ),
                ):
                    eye.generator.manual_seed(1521)
                    eye.request(subject, "controlled suggestion", "test")
                    deadline = time.monotonic() + 30
                    while eye.cue is None and time.monotonic() < deadline:
                        time.sleep(0.02)
                    if eye.cue is None:
                        raise RuntimeError(eye.info)
                    phases = []
                    revisions = []
                    for tick in range(1, 81):
                        state = brain.frame("test", {**room, "tick": tick})
                        info = state["open_imagination"]
                        attention = info["scene_attention"]
                        if attention and (
                            not phases or phases[-1] != attention["phase"]
                        ):
                            phases.append(attention["phase"])
                        revision = imagination_revision(info)
                        if revision and (
                            not revisions or revisions[-1]["routes"] != revision[1]
                        ):
                            revisions.append(
                                dict(
                                    tick=tick,
                                    routes=revision[1],
                                    picture_ready=info["status"] == "Ready",
                                )
                            )
                        if info["status"] == "Ready":
                            break
                    else:
                        raise RuntimeError("Image did not complete")
                    facts = activity_observations({**room, "neuro": state})
                    rows = brain.visual.activity_estimates
                    if direct != ("thought_in_working_memory" in facts):
                        raise AssertionError("Thought recall isolation")
                    if image != ("image" in attention["paths"]):
                        raise AssertionError("Image isolation")
                    if image != ("decoded_mental_image" in facts) or image != bool(
                        recalled_picture(info)
                    ):
                        raise AssertionError(
                            "A displayed image bypassed its return path to cognition"
                        )
                    if not direct and any(
                        abs(r["thought_delta"]) > 0.00002 for r in rows
                    ):
                        raise AssertionError("Direct route leak")
                    if not image and any(abs(r["image_delta"]) > 0.00002 for r in rows):
                        raise AssertionError("Visual route leak")
                    if direct and not any(
                        abs(r["thought_delta"]) > 0.001 for r in rows
                    ):
                        raise AssertionError("Missing direct effect")
                    if image and not any(abs(r["image_delta"]) > 0.0001 for r in rows):
                        raise AssertionError("Missing visual effect")
                    if (
                        direct
                        and image
                        and attention["paths"]["thought"]["step"]
                        >= attention["paths"]["image"]["step"]
                    ):
                        raise AssertionError("Events arrived out of order")
                    if (
                        direct
                        and image
                        and not all(
                            p["peak_rate_change"] > 0
                            for p in attention["paths"].values()
                        )
                    ):
                        raise AssertionError("Missing writeback into brain")
                    if (
                        direct
                        and image
                        and (
                            not revisions
                            or revisions[0]["routes"] != ("thought",)
                            or revisions[0]["picture_ready"]
                        )
                    ):
                        raise AssertionError(
                            "Planner never received the thought until the image was ready"
                        )
                    if direct and image:
                        recordings[subject] = dict(
                            cortical=eye.working_read.clone(),
                            field=eye.history[-1].copy(),
                            sha256=hashlib.sha256(eye.png).hexdigest(),
                        )
                    results.append(
                        dict(
                            subject=subject,
                            direct=direct,
                            image=image,
                            phases=phases,
                            frame_sha256=hashlib.sha256(eye.png).hexdigest(),
                            attention=attention,
                            decision_inputs=revisions,
                            contextual_facts=facts,
                            preferences=rows,
                            regulation=state["regulation"],
                        )
                    )
                    print(subject, direct, image, attention["shifts"][:1], flush=True)
            finally:
                eye.close()
                eye.worker.join(3)
    output = ROOT / "artifacts/cardinal-minecraft/thought-image-intervention.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf8")
    cross = exchange_recorded_images(eye, recordings, results[0]["preferences"])
    output.with_name("thought-image-exchange.json").write_text(
        json.dumps(
            dict(
                method="Fixed working-memory population and fixed room priors. The blinded observer receives a real recorded neural image from each of two different episodes.",
                trials=cross,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    for comparison in cross:
        print(
            comparison["working_thought"],
            comparison["largest_activity_change"],
            flush=True,
        )


def live(
    subject="Walking beside a river at dawn", output=None, screenshot=None, timeout=95
):
    import struct
    import subprocess
    import tempfile
    from urllib.request import urlopen
    from audit_direct_imagery import submit

    def read():
        with urlopen("http://127.0.0.1:8084/brain/activity", timeout=10) as response:
            data = response.read()
        return json.loads(data[4 : 4 + struct.unpack_from("<I", data)[0]])

    start = read()
    if not start["connected"]:
        raise RuntimeError("Minecraft body is offline")
    previous = start.get("open_imagination") or {}
    started = time.monotonic()
    job = submit(subject)["request"]
    report = dict(episode=job, subject=subject, first_observed_seconds={})
    try:
        deadline = started + timeout
        while time.monotonic() < deadline:
            packet = read()
            scene = packet.get("open_imagination") or {}
            if scene.get("id") == job:
                for route in (scene.get("scene_attention") or {}).get("paths", {}):
                    report["first_observed_seconds"].setdefault(
                        route, round(time.monotonic() - started, 2)
                    )
            if scene.get("id") == job and scene.get("status") == "Ready":
                attention = scene["scene_attention"]
                if set(attention["paths"]) != {"thought", "image"}:
                    raise AssertionError("Live route missing")
                report.update(
                    brain=attention,
                    estimates=packet["activity_estimates"],
                    tick=packet["tick"],
                    working_parcels=scene["working_memory_parcels"],
                    image_update_ms=scene.get("ready_ms"),
                    image_sha256=scene.get("image_sha256"),
                    visual_readback=scene.get("visual_readback"),
                )
                report["plans_for_episode"] = [
                    p for p in packet["activity_proposals"] if p.get("scene_id") == job
                ]
                ideas = [
                    p
                    for p in report["plans_for_episode"]
                    if "image" in p.get("scene_routes", ())
                ]
                if ideas:
                    report["proposal"] = ideas[-1]
                    report["first_observed_seconds"]["proposal"] = round(
                        time.monotonic() - started, 2
                    )
                    break
            elif scene.get("id") not in (previous.get("id"), job):
                report["interrupted"] = True
                break
            time.sleep(0.6)
        report["elapsed_seconds"] = round(time.monotonic() - started, 2)
        if screenshot and "brain" in report:
            from shutil import which

            chrome = next(
                (
                    p
                    for p in (
                        which("chromium"),
                        which("google-chrome"),
                        "C:/Program Files/Google/Chrome/Application/chrome.exe",
                    )
                    if p and Path(p).is_file()
                ),
                None,
            )
            if not chrome:
                raise RuntimeError("No local browser for the requested screenshot")
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                subprocess.run(
                    [
                        "node",
                        str(ROOT / "minecraft/capture_manager.mjs"),
                        chrome,
                        tmp,
                        str(screenshot.resolve()),
                    ],
                    check=True,
                    timeout=55,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            if not screenshot.is_file():
                raise RuntimeError("Screenshot was not written")
            report["screenshot"] = screenshot.name
    finally:
        now = read().get("open_imagination") or {}
        if now.get("id") == job:
            if previous.get("manual") and previous.get("mode") == "recall":
                submit("", True)
            else:
                submit(previous.get("subject", "") if previous.get("manual") else "")
    (
        output or ROOT / "artifacts/cardinal-minecraft/live-thought-feedback.json"
    ).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(
        json.dumps(
            {
                k: report.get(k)
                for k in ("episode", "working_parcels", "proposal", "elapsed_seconds")
            }
        ),
        flush=True,
    )
    if "brain" not in report:
        raise RuntimeError("No completed live measurement")


def conversations():
    from urllib.request import Request
    from check_live_whole_brain import open_probe, served_checkpoint
    from cardinal_dialogue import conversational_context

    folder = ROOT / "artifacts/cardinal-minecraft"
    observations = json.loads(
        (folder / "thought-image-intervention.json").read_text(encoding="utf8")
    )
    checkpoint = served_checkpoint("Cardinal-M")
    line = "What were you thinking about just now?"
    replies = []
    for trace in observations:
        if not trace["subject"].startswith("Reading"):
            continue
        neural = {
            "open_imagination": {
                "id": trace["attention"]["episode"],
                "scene_attention": trace["attention"],
            },
            "regulation": trace["regulation"],
        }
        messages = conversational_context(
            [
                dict(role="system", content="Current room."),
                dict(role="user", content=line),
            ],
            {},
            {"place": "the mansion", "neuro": neural},
            "Visitor",
            "Cardinal",
            line,
        )
        payload = dict(
            model="Cardinal-M",
            messages=messages,
            temperature=0,
            top_p=1,
            seed=799,
            max_tokens=40,
            stream=False,
            metadata=dict(
                cardinal_mode="checkpoint",
                resident_brain=trace["regulation"],
                cardinal_trial_checkpoint=Path(checkpoint["directory"]).name,
                cardinal_priority="background",
                yield_to_player=True,
            ),
        )
        req = Request(
            "http://127.0.0.1:8083/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with open_probe(req, 420) as stream:
            answer = json.load(stream)
        if (
            answer.get("cardinal_trial_checkpoint")
            != Path(checkpoint["directory"]).name
        ):
            raise ValueError("Speech checkpoint differed from the measured incumbent")
        choice = answer["choices"][0]
        replies.append(
            dict(
                direct=trace["direct"],
                image=trace["image"],
                input=messages,
                physiology=trace["regulation"],
                reply=choice["message"]["content"],
                finish=choice["finish_reason"],
            )
        )
        print(trace["direct"], trace["image"], replies[-1]["reply"], flush=True)
    path = folder / "thought-feedback-dialogues.json"
    path.write_text(
        json.dumps(
            dict(checkpoint=checkpoint, room="mansion", question=line, cases=replies),
            indent=2,
        ),
        encoding="utf8",
    )


def numeric_probe():
    import numpy as np
    from check_live_whole_brain import sample, served_checkpoint

    folder = ROOT / "artifacts/cardinal-minecraft"
    trials = json.loads(
        (folder / "thought-image-intervention.json").read_text(encoding="utf8")
    )
    question = "What were you thinking about just now?"
    checkpoint = served_checkpoint("Cardinal-M")
    records = []
    for row in (r for r in trials if r["subject"].startswith("Reading")):
        result = sample(row["regulation"], prompt=question, max_tokens=1)
        records.append(
            dict(
                direct=row["direct"],
                image=row["image"],
                state=row["regulation"],
                **result,
            )
        )
    repeat = sample(records[0]["state"], prompt=question, max_tokens=1)

    def difference(a, b):
        return float(
            np.abs(np.asarray(a["first_logits"]) - np.asarray(b["first_logits"])).max()
        )

    by = {(r["direct"], r["image"]): r for r in records}
    effects = {
        "identical_input_repeat": difference(records[0], repeat),
        "thought_only": difference(by[False, False], by[True, False]),
        "image_only": difference(by[False, False], by[False, True]),
        "image_after_thought": difference(by[True, False], by[True, True]),
        "thought_with_image": difference(by[False, True], by[True, True]),
    }
    out = dict(
        question=question,
        checkpoint=checkpoint,
        sampled_logit_rows=len(repeat["first_logits"]),
        settings={"system_messages": 0, "temperature": 0, "max_tokens": 1},
        max_absolute_logit_change=effects,
        records=records,
        repeat=repeat,
    )
    (folder / "thought-feedback-numeric.json").write_text(
        json.dumps(out, indent=2), encoding="utf8"
    )
    print(json.dumps(effects), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--conversations",
        action="store_true",
        help="Generate replies to the same question under four recorded interventions",
    )
    parser.add_argument(
        "--logits",
        action="store_true",
        help="Compare numerical brain regulation alone using identical language input",
    )
    parser.add_argument("--subject", default="Walking beside a river at dawn")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--timeout", type=float, default=95)
    args = parser.parse_args()
    if args.logits:
        numeric_probe()
    elif args.conversations:
        conversations()
    elif args.live:
        live(args.subject, args.output, args.screenshot, args.timeout)
    else:
        run()
