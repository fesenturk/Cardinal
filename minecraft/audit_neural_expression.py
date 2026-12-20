"""Exercise the complete Minecraft speech path on matched, isolated resident instances."""

import json
import os
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
import threading
import time
import uuid
from unittest.mock import patch

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_connectome import Connectome
from cardinal_minecraft import MinecraftBridge
from cardinal_world import Resident, native_messages
from cardinal_profile import chat_messages
from neural_impulse_trial import baseline, pooled, OUTPUT
from check_live_whole_brain import sample, served_checkpoint
from cardinal_regulation import AXES, semantic_appraisal
from cardinal_dialogue import speech_context, free_speech
from embodied_actions import ResidentEndpoint


def neural_cases():
    circuit = Connectome()
    original, happy, tick = baseline(True, circuit.graph)
    schedules = (
        ("quiet", (), 0, 0),
        ("sensory", ("fast_injury",), 4, 0),
        ("aversion", ("unease", "aversion"), 4, 0),
        ("reward", ("reward",), 4, 0),
        ("sustained reward", ("reward",), 220, 9),
        ("loss", ("loss",), 4, 0),
        ("startle", ("startle",), 4, 0),
        ("warmth", ("warmth",), 4, 0),
        ("curiosity", ("curiosity",), 4, 0),
    )
    for name, routes, count, wash in schedules:
        brain = Connectome()
        brain.rates.copy_(original)
        brain.happiness.fill_(happy)
        brain.update_regulation(0.0)
        indices = pooled(brain.graph, routes) if routes else None
        for step in range(max(4, count + wash)):
            if step < count:
                brain.apply_impulse(indices, 0.85)
            brain.step(0.2)
        yield name, tick, brain.save_dynamic()


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def main(args):
    torch.set_num_threads(1)
    model = args.model or "Cardinal-M"
    endpoint = (
        ResidentEndpoint(model, args.base_url, "Cardinal", direct_chat=args.direct_chat)
        if args.model
        else None
    )
    opts = (
        dict(
            endpoint=endpoint,
            generate=endpoint.generate,
            action_model=endpoint.generate,
        )
        if endpoint
        else {}
    )
    label = "".join(c if c.isalnum() else "-" for c in model).lower()
    report = OUTPUT / (
        "speech-transfer-"
        + label
        + ("-neutral-contrast" if args.contrast_body else "")
        + ".json"
    )
    records = json.loads(report.read_text(encoding="utf8")) if report.exists() else []
    sources = (
        "cardinal_dialogue.py",
        "cardinal_regulation.py",
        "cardinal_connectome.py",
        "cardinal_spiking.py",
        "cardinal_social_pragmatics.py",
        "cardinal_minecraft.py",
        "embodied_actions.py",
        "embodied_evidence.py",
        "cardinal_world.py",
        "artifacts/embodied-action-policy/social-appraisal.safetensors",
        "artifacts/embodied-action-policy/readout.safetensors",
        "artifacts/embodied-action-policy/interoceptive-attention.safetensors",
        "minecraft/audit_neural_expression.py",
    )
    learned = "artifacts/embodied-action-policy/social-pragmatics.safetensors"
    if (ROOT / learned).is_file():
        sources = (*sources, learned)
    runtime = (
        served_checkpoint(model)
        if not endpoint or args.base_url.rstrip("/") == "http://127.0.0.1:8083/v1"
        else {"endpoint": args.base_url, "direct_chat": args.direct_chat}
    )
    version = fingerprint(
        [
            runtime,
            args.contrast_body,
            *[hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sources],
        ]
    )
    # Keep completed questions from earlier builds. Each row identifies its own source version.
    records = [r for r in records if "heard_feedback" in r]
    for name, tick, dynamic in neural_cases():
        if args.cases and name not in args.cases:
            continue
        question = args.question
        same = lambda r: r["perturbation"] == name and r["question"] == question
        if any(
            same(r) and r.get("version") == version and r.get("reply") for r in records
        ):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "resident.pt"
            Resident().save(state)
            bridge = MinecraftBridge(state, threading.Lock(), Path(tmp) / "key", **opts)
            bridge.connectome.restore(dynamic)
            heard = bridge.connectome.language_event(
                semantic_appraisal(question, addressed=True), "heard"
            )
            neural = bridge.connectome.readout()
            session = str(uuid.uuid4())
            done = threading.Event()
            frame = dict(
                tick=tick,
                body_type="player",
                place="hall",
                sheltered=True,
                position=[0, 1, 0],
                food=20,
                health=20,
                players=0,
                avatars=[],
                objects=[],
                pose={},
                neuro=neural,
            )
            with bridge.condition:
                bridge.frame = frame
                bridge.session = session
                bridge.seen_at = time.monotonic()

            def heartbeat():
                while not done.wait(1):
                    with bridge.condition:
                        bridge.seen_at = time.monotonic()

            beat = threading.Thread(target=heartbeat, daemon=True)
            beat.start()
            card = dict(
                perturbation=name,
                question=question,
                model=model,
                version=version,
                emotions=neural["emotions"],
                regulation=neural["regulation"],
                brain_sha256=fingerprint(neural["regulation"]),
                heard_feedback=heard,
                direct_chat=bool(endpoint and endpoint.direct_chat),
                checkpoint=runtime,
            )

            def capture(*pargs, **kwargs):
                messages, control = speech_context(*pargs, **kwargs)
                if args.contrast_body:
                    from cardinal_regulation import body_control_context

                    reference = body_control_context(messages, neural["regulation"])
                    if not reference or len(reference) != 2 or endpoint:
                        raise ValueError(
                            "Paired probe requires an isolated native speech turn"
                        )
                    control.update(
                        observation_reference_messages=reference, compact_native=False
                    )
                return messages, control

            def witness(stream, messages, budget, control, *callbacks):
                wire = (
                    messages
                    if endpoint
                    else chat_messages(
                        native_messages(messages, control),
                        profile=runtime["default_chat_profile"],
                    )
                )
                card.update(
                    prompt_sha256=fingerprint(messages),
                    transport_prompt_sha256=fingerprint(wire),
                    seed=control["seed"],
                    paired_neutral_context=args.contrast_body,
                    context_encoding="compact with native hidden-state input"
                    if not endpoint and control.get("compact_native")
                    else "resident context",
                )
                return free_speech(stream, messages, budget, control, *callbacks)

            try:
                with (
                    patch("cardinal_minecraft.speech_context", side_effect=capture),
                    patch("cardinal_minecraft.free_speech", side_effect=witness),
                ):
                    answer = bridge.generate_reply(
                        session, question, "a friend", "chat", time.monotonic()
                    )
                event = bridge.snapshot()["events"][-1]
                if (
                    event["speech_source"] != "checkpoint"
                    or event["perceptual_choice"]
                    or event["embodied_choice"]
                ):
                    raise AssertionError("Reply bypassed the checkpoint")
                receipt = event["speech_receipt"]
                if (
                    receipt["model"] != model
                    or receipt["sha256"] != hashlib.sha256(answer.encode()).hexdigest()
                ):
                    raise AssertionError("Reply and origin record disagree")
                card.update(
                    reply=answer,
                    redrafts=event["redrafts"],
                    seconds=event["seconds"],
                    source=event["speech_source"],
                    reply_sha256=receipt["sha256"],
                    speech_feedback=event["feedback"],
                    decision=event.get("decision"),
                    body_evidence=event.get("body_evidence"),
                    withheld_drafts=list(bridge.draft_reviews),
                )
                if card["decision"] != "chat" or card["body_evidence"]:
                    raise ValueError(
                        f"The visitor's question reached a device instead of ordinary chat: {card['decision']}"
                    )
            except (RuntimeError, OSError, ValueError) as error:
                card["error"] = str(error)
            finally:
                done.set()
                beat.join(2)
                bridge.close()
                bridge.worker.join(2)
            records = [
                r for r in records if not (same(r) and r.get("version") == version)
            ] + [card]
            report.write_text(
                json.dumps(records, indent=2, ensure_ascii=False), encoding="utf8"
            )
            print(name, card.get("error", card.get("reply")), flush=True)
    if any(
        "error" in r
        for r in records
        if r["version"] == version
        and r["question"] == args.question
        and (not args.cases or r["perturbation"] in args.cases)
    ):
        raise RuntimeError("A speech trial did not reach chat. See the trace.")


def native_axes():
    state = {**dict.fromkeys(AXES, 0.0), "arousal": 0.01}
    prompt = "I'm here."

    def read(s):
        return np.array(sample(s, prompt, max_tokens=1)["first_logits"])

    base = read(state)
    repeated = read(state)
    noise = float(np.abs(base - repeated).max())
    delta = {key: read({**state, key: 0.5}) - base for key in AXES}
    matrix = np.vstack(list(delta.values()))
    evidence = dict(
        checkpoint=served_checkpoint("Cardinal-M"),
        probed_vocab_rows=len(base),
        repeat_max=noise,
        delta_by_axis={k: float(np.abs(v).max()) for k, v in delta.items()},
        independent_directions=int(
            np.linalg.matrix_rank(matrix, tol=max(1.0e-4, noise * 3))
        ),
    )
    (OUTPUT / "native-emotion-channels.json").write_text(json.dumps(evidence, indent=2))
    if min(evidence["delta_by_axis"].values()) <= max(1.0e-4, noise * 3):
        raise AssertionError("An axis was below repeat noise")
    print(evidence, flush=True)


def numerical_only(args):
    """Hold every text token fixed. Only the measured brain vector changes between conditions."""
    torch.set_num_threads(1)
    wanted = args.cases or ("sensory", "aversion", "sustained reward")
    records = []
    reference = None
    for name, tick, dynamic in neural_cases():
        if name not in wanted:
            continue
        brain = Connectome()
        brain.restore(dynamic)
        state = brain.readout()["regulation"]
        trial = sample(state, args.question, max_tokens=28)
        logits = np.asarray(trial.pop("first_logits"))
        if reference is None:
            reference = logits
        trial.update(
            condition=name,
            regulation=state,
            peak_logit_difference_from_first=float(np.abs(logits - reference).max()),
        )
        records.append(trial)
        print(name, trial["reply"], flush=True)
    evidence = dict(
        checkpoint=served_checkpoint("Cardinal-M"),
        question=args.question,
        system_messages=0,
        seed=77,
        temperature=0,
        cases=records,
    )
    (OUTPUT / "numerical-only-expression.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    os.environ["CARDINAL_INFERENCE_WORKLOAD"] = "background"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--axes",
        action="store_true",
        help="Isolate each numerical channel on the live Cardinal-M decoder",
    )
    parser.add_argument(
        "--numerical-only",
        action="store_true",
        help="No verbal body measurements or situational context",
    )
    parser.add_argument(
        "--cases", nargs="+", help="Run a subset of matched brain states"
    )
    parser.add_argument("--question", default="How are you?")
    parser.add_argument(
        "--contrast-body",
        action="store_true",
        help="Isolate the effect of a matched neutral interoceptive context on first-person speech",
    )
    parser.add_argument(
        "--model",
        help="Independent replacement model ID on a local chat-completions service",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    parser.add_argument(
        "--direct-chat",
        action="store_true",
        help="Use a provider template's visible-output mode",
    )
    args = parser.parse_args()
    if args.axes:
        native_axes()
    elif args.numerical_only:
        numerical_only(args)
    else:
        main(args)
