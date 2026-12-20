"""Replay requests through the chat bridge in an isolated Paper world and inspect independent block readbacks."""

import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from types import SimpleNamespace
from urllib import request as http_request
from unittest.mock import patch
from local_server import ROOT, LAB, SERVER, STAGE, jdk
from player_smoke import link

sys.path.insert(0, str(ROOT))
from cardinal_world import Resident
from cardinal_world_serve import CourtyardServer
import torch


def until(check, seconds=12):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        result = check()
        if result:
            return result
        time.sleep(0.09)
    raise TimeoutError("No matching native observation")


INTROSPECTION_TURNS = (
    (
        "reported",
        "what do you think in your mind",
        "Offers a particular thought, interest or observation from Cardinal's point of view.",
    ),
    (
        "reported",
        "arent you human? all humans have a mind",
        "Responds to the player's claim about being human and having a mind in the conversation.",
    ),
    (
        "reported",
        "so you have a mind?",
        "Answers the follow-up directly and coherently with the preceding exchange.",
    ),
    (
        "novel",
        "If you had a minute to daydream here, where would your thoughts go?",
        "Describes something Cardinal might imagine and stays with that subject.",
    ),
    (
        "novel",
        "What is one question you've been wondering about?",
        "Names a specific question or curiosity of her own.",
    ),
    (
        "small talk",
        "I nicknamed my rowboat Clover. Where would you take it for a quiet afternoon?",
        "Suggests a place for a rowboat outing and engages with the player's topic.",
    ),
    (
        "third-person technical",
        "What does a speech recognition program do with a recording of someone talking?",
        "Explains recognizing spoken words, for example by transcribing them, as a fact about the program.",
    ),
    (
        "recollection",
        "What did I nickname my rowboat earlier?",
        "Recalls Clover as the nickname the player supplied before the intervening technical question.",
    ),
)


def paper_turn_receipt(logged, turn_id, reply):
    """Pair the plugin's actual broadcast text and sequence with the controller's turn ID."""
    accepted = re.findall(
        r"\[CardinalBridge\] Chat accepted id=([0-9a-f-]+) queue=", logged
    )
    deliveries = re.findall(
        r"\[CardinalBridge\] Chat reply id=([0-9a-f-]+) seq=(\d+)", logged
    )
    sequence = None
    if turn_id and reply:
        broadcast = (
            r"\[CardinalBridge\] Cardinal spoke: "
            + re.escape(reply)
            + r"[\r\n> \t]+\[[^\]\r\n]+\]: \[CardinalBridge\] Chat reply id="
            + re.escape(turn_id)
            + r" seq=(\d+)\b"
        )
        match = re.search(broadcast, logged)
        if match:
            sequence = int(match.group(1))
    return dict(
        accepted_ids=accepted,
        deliveries=deliveries,
        matched_sequence=sequence,
        passed=bool(
            sequence is not None
            and accepted.count(turn_id) == 1
            and sum(event == turn_id for event, _ in deliveries) == 1
        ),
    )


def introspection_trial(
    console,
    snapshot,
    bridge,
    log_path,
    record,
    issues,
    turns=INTROSPECTION_TURNS,
    event_timeout=350,
):
    for turn, (group, prompt, criterion) in enumerate(turns, 1):
        start = time.monotonic()
        offset = log_path.stat().st_size
        with bridge.condition:
            bridge.recent.clear()
        event = None
        error = None
        reply = None
        turn_id = None

        def receipt():
            with log_path.open("rb") as log:
                log.seek(offset)
                logged = (
                    log.read().decode("utf8", errors="replace").replace("\r\n", "\n")
                )
            return paper_turn_receipt(logged, turn_id, reply)

        console("cardinal fixture say none " + prompt)
        try:
            event = until(
                lambda: next(
                    (e for e in snapshot()["events"] if e.get("question") == prompt),
                    None,
                ),
                event_timeout,
            )
            if event["kind"] == "chat":
                turn_id, reply = event.get("turn_id"), event.get("text")
                until(lambda: receipt()["passed"], 15)
            else:
                error = event.get("text", event["kind"])
        except TimeoutError:
            error = "Timed out waiting for " + (
                "the Paper broadcast" if event else "the controller event"
            )
        transport = receipt()
        generated_chat = bool(
            event
            and event["kind"] == "chat"
            and event.get("speech_source") == "checkpoint"
            and event.get("decision") == "chat"
            and reply
            and reply.strip()
        )
        if not transport["passed"] or not generated_chat:
            issues.append(prompt)
        with bridge.condition:
            drafts = [
                dict(row) for row in bridge.draft_reviews if row.get("prompt") == prompt
            ]
        record(
            dict(
                turn=turn,
                group=group,
                prompt=prompt,
                reply=reply,
                turn_id=turn_id,
                actual_event=event,
                elapsed_seconds=round(time.monotonic() - start, 2),
                error=error,
                withheld=drafts,
                transport=transport,
                checkpoint_chat_pass=generated_chat,
                semantics=dict(
                    status="needs review" if reply else "no reply", criterion=criterion
                ),
            )
        )


def private_native_timeout(seconds):
    if seconds is None:
        return nullcontext()
    if seconds < 1:
        raise ValueError("Choose a positive private provider timeout")

    def opened(request, timeout):
        if request.full_url != "http://127.0.0.1:8083/v1/chat/completions":
            raise ValueError("Unexpected remote endpoint for the native private trial")
        return http_request.urlopen(request, timeout=seconds)

    # Override only the native HTTP client in this private process. The bridge's model, prompts,
    # priorities, stream parsing, transport, deadline in the live controller and player scheduler are untouched.
    return patch(
        "cardinal_world.urllib",
        SimpleNamespace(
            request=SimpleNamespace(Request=http_request.Request, urlopen=opened)
        ),
    )


def verified_session_deliveries(state, log_path):
    """Match each saved utterance to an acknowledged turn and its exact Paper broadcast."""
    from contextlib import closing
    import sqlite3
    from check_social_initiative import read_log

    log = read_log(log_path, 0)
    clocks = {}
    for when, kind, event in re.findall(
        r"\[(\d\d:\d\d:\d\d) [^\]]+\]: \[CardinalBridge\] Chat (accepted|reply) id=([\w-]+)",
        log,
    ):
        h, m, s = map(int, when.split(":"))
        clocks.setdefault(event, {}).setdefault(kind, (h * 60 + m) * 60 + s)
    resident = Resident.load(state)
    saved = {}
    for n, receipt in resident.speech_receipts.items():
        event = receipt.get("chat_event") or receipt.get("initiative_event")
        if event and 0 <= n < len(resident.dialogue):
            saved[event] = (resident.dialogue[n][1], receipt)
    rows = []
    uri = state.with_suffix(".chat.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for event, question, seq, status in db.execute(
            "SELECT event,question,seq,status FROM turn ORDER BY received"
        ):
            words, receipt = saved.get(event, ("", {}))
            pattern = (
                r"Cardinal spoke: "
                + re.escape(words)
                + r"[\r\n> \t]+\[[^\]\r\n]+\]: \[CardinalBridge\] Chat reply id="
                + re.escape(event)
                + r" seq="
                + str(seq)
                + r"\b"
            )
            native = receipt.get("action_sequence") or {}
            clock = clocks.get(event, {})
            elapsed = (
                (clock["reply"] - clock["accepted"]) % (24 * 3600)
                if "reply" in clock and "accepted" in clock
                else None
            )
            rows.append(
                dict(
                    turn=event,
                    question=question,
                    reply=words,
                    delivered=bool(
                        words and status == "delivered" and re.search(pattern, log)
                    ),
                    accepted_to_broadcast_seconds=elapsed,
                    **(
                        {
                            "native_steps": [
                                {"action": s["action"], "confirmed": s["confirmed"]}
                                for s in native["result"]["steps"]
                            ]
                        }
                        if native
                        else {}
                    ),
                )
            )
    return rows


def reconcile_play_session(report, state, log_path):
    """Reconcile late retries against actual broadcasts while retaining the original observations."""
    tests = report["tests"]
    receipts = verified_session_deliveries(state, log_path)
    by_question = {row["question"]: row for row in receipts if row["question"]}
    followups = []
    for test in tests:
        if test["case"] != "Unscripted visitor follow-up":
            continue
        row = by_question.get(test["question"], {})
        elapsed = row.get("accepted_to_broadcast_seconds")
        followups.append(
            dict(
                question=test["question"],
                reply=row.get("reply"),
                seconds=elapsed,
                within_deadline=bool(
                    row.get("delivered") and elapsed is not None and elapsed <= 70
                ),
                first_poll_saw_reply=test["pass_check"],
            )
        )
    opening = next(
        t
        for t in tests
        if t["case"] == "Voluntary opening and ordinary player response"
    )
    native = next((t for t in tests if "receipt" in t and "question" not in t), {})
    observed = next(t for t in tests if t["case"] == "Ten-minute session")
    native_receipt = by_question.get(native.get("case"), {})
    return dict(
        seconds=observed["seconds"],
        opening=(opening.get("opening") or {}).get("text"),
        opening_seconds=opening.get("opening_after_seconds"),
        physical=dict(
            request=native.get("case"),
            reply=native.get("reply"),
            seconds=native_receipt.get("accepted_to_broadcast_seconds"),
            result=(native.get("receipt") or {}).get("result", {}),
        ),
        followups=followups,
        verified_broadcasts=sum(bool(r["delivered"]) for r in receipts),
        paper_receipts=receipts,
        passed_delivery_and_actions=bool(
            observed["seconds"] >= 600
            and opening["pass_check"]
            and native.get("pass_check")
            and native_receipt.get("delivered")
            and len(followups) == 4
            and all(f["within_deadline"] for f in followups)
        ),
    )


def run(
    section,
    model=None,
    base_url="http://127.0.0.1:8083/v1",
    trial_name=None,
    initial_food=None,
    dialogue_file=None,
    cases=None,
    private_provider_timeout=None,
    dialogue_only=False,
    unexecuted_control=False,
    replay_unexecuted_claim=False,
    plan_subjects=None,
    held_thought=None,
):
    os.environ["CARDINAL_INFERENCE_WORKLOAD"] = (
        "playtest" if section == "play-session" else "background"
    )
    if plan_subjects and (
        section != "preference-dialogue"
        or "planned-topics" not in (cases or ())
        or any(not s.strip() for s in plan_subjects)
    ):
        raise ValueError(
            "Supply a nonempty --plan-subject with preference-dialogue --case planned-topics"
        )
    if held_thought and (
        section != "preference-dialogue" or "planned-topics" not in (cases or ())
    ):
        raise ValueError("--held-thought requires a planned-topics trial")
    if replay_unexecuted_claim and not (
        section == "blind-dialogue" and unexecuted_control
    ):
        raise ValueError(
            "Replaying a trial claim requires the uneaten-object control in a private dialogue trial"
        )
    if section == "blind-dialogue":
        if not dialogue_file:
            raise ValueError("Supply the held-out dialogue items with --dialogue-file.")
        with open(dialogue_file, "rb") as manifest:
            raw_suite = manifest.read()
        items = json.loads(raw_suite)["cases"]
        selected = [case for case in items if not cases or case["id"] in cases]
        if cases and {case["id"] for case in selected} != set(cases):
            raise ValueError("Unknown frozen suite case ID.")
        dialog_turns = []
        for case in selected:
            questions = [words for role, words in case["turns"] if role == "user"]
            for i, question in enumerate(questions):
                criterion = (
                    case["criterion"]
                    if i == len(questions) - 1
                    else "Observe the resident's naturally generated lead-in for the follow-up."
                )
                dialog_turns.append(
                    (case["id"] + " / " + case["domain"], question, criterion)
                )
        if not dialog_turns or any(
            not all(isinstance(field, str) and field.strip() for field in row)
            or "\n" in row[1]
            or "\r" in row[1]
            for row in dialog_turns
        ):
            raise ValueError(
                "Each item requires a group, single-line prompt, and semantic criterion."
            )
    if initial_food is not None and (
        section not in ("offer", "grounded") or not 0 <= initial_food <= 20
    ):
        raise ValueError(
            "Initial food must be from 0 to 20 for an offer or grounded trial"
        )
    torch.set_num_threads(1)
    lab = LAB / "player-trial"
    plugin = lab / "plugins/CardinalBridge"
    trial_name = trial_name or section
    if not re.fullmatch(r"[a-z0-9-]+", trial_name):
        raise ValueError("Invalid trial name")
    for src, dst in (
        (STAGE / "paper.jar", lab / "paper.jar"),
        (STAGE / "mojang_26.3.jar", lab / "cache/mojang_26.3.jar"),
        (SERVER / "versions/26.3/paper-26.3.jar", lab / "versions/26.3/paper-26.3.jar"),
    ):
        link(src, dst)
    plugin.mkdir(parents=True, exist_ok=True)
    shutil.copy2(STAGE / "CardinalBridge.jar", plugin.parent / "CardinalBridge.jar")
    if section in ("everyday", "item-controls", "sequence", "play-session"):
        shutil.copy2(
            STAGE / "life-plugins/GSit-3.8.0.jar", plugin.parent / "GSit-3.8.0.jar"
        )
    if section == "travel":
        shutil.copy2(STAGE / "CardinalHomes.jar", plugin.parent / "CardinalHomes.jar")
        route = Path(
            "datapacks/cardinal_house/data/cardinal_palace/function/foyer.mcfunction"
        )
        dest = lab / "trial" / route
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SERVER / "cardinal-world" / route, dest)
        pack = Path("datapacks/cardinal_house/pack.mcmeta")
        shutil.copy2(SERVER / "cardinal-world" / pack, lab / "trial" / pack)
        shutil.copy2(
            Path(__file__).with_name("estate_here.mcfunction"),
            dest.with_name("here.mcfunction"),
        )
    shutil.copy2(LAB / "bridge.key", plugin / "bridge.key")
    shutil.copy2(SERVER / "eula.txt", lab / "eula.txt")
    regions = lab / "trial/dimensions/minecraft/overworld/region"
    regions.mkdir(exist_ok=True, parents=True)
    for src in (LAB / "grand-estate/regions").glob("*.mca"):
        if not (regions / src.name).exists():
            shutil.copy2(src, regions / src.name)
    state = lab / ("ability-" + trial_name + "-resident.pt")
    resident = Resident()
    if section in (
        "initiative",
        "initiative-presence",
        "initiative-priority",
        "adult-scenes",
        "preference-dialogue",
        "scene-body",
        "play-session",
        "roleplay-chat",
    ):
        # A historical fixture entry disables the old unknown-newcomer greeting. No chat is sent to Paper.
        resident.dialogue.append(("MotorGuest", "I visited on an earlier day."))
    resident.save(state)
    records = []
    issues = []
    output = lab / ("abilities-" + trial_name + ".json")
    from embodied_policy import DIRECTORY

    release = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            plugin.parent / "CardinalBridge.jar",
            *(
                DIRECTORY / n
                for n in (
                    "encoder.pt",
                    "readout.safetensors",
                    "reference.safetensors",
                    "assertion.safetensors",
                    "request-gate.safetensors",
                    "repeat-intent.safetensors",
                    "joint-reference.safetensors",
                    "interoceptive-attention.safetensors",
                )
            ),
            *(
                ROOT / n
                for n in (
                    "cardinal_minecraft.py",
                    "cardinal_world.py",
                    "cardinal_dialogue.py",
                    "cardinal_preferences.py",
                    "cardinal_planned_speech.py",
                    "quinella_encounters.py",
                    "cardinal_chat_delivery.py",
                    "cardinal_brain_view.html",
                    "embodied_actions.py",
                    "embodied_objects.py",
                    "embodied_evidence.py",
                    "cardinal_connectome.py",
                    "cardinal_spiking.py",
                    "cardinal_imagination.py",
                    "cardinal_regulation.py",
                    "cardinal_felt_needs.py",
                )
            ),
        ]
    }
    if section == "blind-dialogue":
        release["private_dialogue"] = dict(
            suite_sha256=hashlib.sha256(raw_suite).hexdigest(),
            cases=[c["id"] for c in selected],
            private_provider_timeout_seconds=private_provider_timeout or 240,
            method="One private Paper visitor. Only the suite's user turns were presented. Every preceding assistant reply came from the active checkpoint.",
        )

    def record(row):
        records.append(row)
        print(json.dumps(row, ensure_ascii=True), flush=True)
        temp = output.with_suffix(".pending")
        temp.write_text(
            json.dumps(
                {
                    "model": model or "Cardinal-M",
                    "release": release,
                    "tests": records,
                    "issues": issues,
                },
                indent=2,
            ),
            encoding="utf8",
        )
        temp.replace(output)

    if section == "fieldwork":
        for filename in (
            "cardinal_fieldwork.py",
            "cardinal_social_motion.py",
            "cardinal_next_view.py",
            "minecraft/fieldwork_paper_trial.py",
            "minecraft/WitnessedBlocks.java",
        ):
            release[filename] = hashlib.sha256(
                (ROOT / filename).read_bytes()
            ).hexdigest()
    if section == "roleplay-chat":
        for filename in ("cardinal_shared_speech.py", "minecraft/roleplay_trial.py"):
            release[filename] = hashlib.sha256(
                (ROOT / filename).read_bytes()
            ).hexdigest()
    from embodied_actions import ResidentEndpoint

    if not model or base_url.rstrip("/") == "http://127.0.0.1:8083/v1":
        from check_live_whole_brain import served_checkpoint, checkpoint_fingerprint

        release["checkpoint"] = served_checkpoint(model or "Cardinal-M")
        if trial := os.environ.get("CARDINAL_TRIAL_CHECKPOINT"):
            release["checkpoint"] = checkpoint_fingerprint(
                Path(release["checkpoint"]["directory"]).parent / trial
            )
    endpoint = ResidentEndpoint(model, base_url, "Trial resident") if model else None
    log_path = lab / ("ability-" + trial_name + ".log")
    guest_fixture = None
    if section in (
        "initiative",
        "initiative-presence",
        "initiative-priority",
        "adult-scenes",
        "preference-dialogue",
        "scene-body",
        "play-session",
        "roleplay-chat",
    ):
        from check_social_initiative import prepare_fixture
        import marshal
        import cardinal_minecraft

        guest_fixture = prepare_fixture(lab)
        release["private_input_fixture_sha256"] = hashlib.sha256(
            guest_fixture.read_bytes()
        ).hexdigest()
        for source in (
            "cardinal_initiative.py",
            "cardinal_chat_delivery.py",
            "cardinal_activity.py",
        ):
            release[source] = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
        release["loaded_initiative_bytecode_sha256"] = hashlib.sha256(
            marshal.dumps(cardinal_minecraft.initiate_conversation.__code__)
        ).hexdigest()
    with (
        private_native_timeout(private_provider_timeout),
        CourtyardServer(
            state,
            8184,
            endpoint=endpoint,
            key_path=LAB / "bridge.key",
            open_visual=section in ("conversation", "introspection", "blind-dialogue"),
        ) as controller,
        log_path.open("w", encoding="utf8") as log,
    ):
        if section in ("hydration", "adult-scenes", "preference-dialogue"):
            from cardinal_neural_imagination import NeuralImagination

            brain = controller.minecraft.connectome
            brain.open_imagination = NeuralImagination(
                brain.graph, brain.visual.population
            )
        threading.Thread(target=controller.serve_forever, daemon=True).start()
        cmd = [
            str(jdk() / "java.exe"),
            "-Dcardinal.controller.port=8184",
            "-Dcardinal.bodyTrial=true",
            "-Xms256M",
            "-Xmx1400M",
            "-jar",
            "paper.jar",
            "--nogui",
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=lab,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )

        def console(line):
            proc.stdin.write(line + "\n")
            proc.stdin.flush()

        snapshot = controller.minecraft.snapshot

        def frame():
            return snapshot()["frame"]

        def setup(mode="setup"):
            console("cardinal fixture " + mode)
            time.sleep(1.45)

        def probe():
            file = plugin / "body-probe.json"
            before = file.stat().st_mtime_ns if file.exists() else 0
            console("cardinal fixture report")
            until(lambda: file.exists() and file.stat().st_mtime_ns != before)
            return json.loads(file.read_text())

        def hidden_offer(satiety):
            setup("decoy")
            setup(f"satiety {satiety if initial_food is None else initial_food}")
            setup("occlude")
            # Check the observer really is behind the fixture wall before calling this an occluded stimulus.
            until(
                lambda: (
                    frame()["position"][2] < 41
                    and not any(
                        o.get("position") == [40, 73, 42]
                        for o in frame().get("objects", [])
                    )
                ),
                8,
            )
            initial = probe()["slices"]
            check(
                "You can eat the cake on the table",
                "offered",
                "unseen",
                lambda world: world["slices"] == initial,
            )
            with controller.minecraft.condition:
                controller.minecraft.stay_until = -1
            setup("clear")
            return initial

        def ask(line, point="food"):
            with controller.minecraft.condition:
                controller.minecraft.recent.clear()
            console("cardinal fixture say " + point + " " + line)
            ev = until(
                lambda: next(
                    (r for r in snapshot()["events"] if r.get("question") == line), None
                ),
                max(300, 2 * (private_provider_timeout or 0) + 90),
            )
            if ev["kind"] != "chat":
                raise ValueError(ev["text"])
            return ev

        def check(line, point, expect, world=None, reply=None):
            initial = frame()
            before_requests = {
                key: initial.get(key, {}).get("request")
                for key in ("table_action", "player_action")
            }
            started = time.monotonic()

            def withheld():
                with controller.minecraft.condition:
                    return [
                        r
                        for r in controller.minecraft.draft_reviews
                        if r["prompt"] == line
                    ]

            try:
                ev = ask(line, point)
                proof = probe()
                actual = ev.get("hands") or ev.get("table") or {}
                from embodied_evidence import assess, has_measured_outcome

                evidence = ev.get("body_evidence") or {}
                speech_match = None
                if section in (
                    "offer",
                    "grounded",
                    "transfer",
                    "approach-object",
                    "remember-away",
                ) and has_measured_outcome(evidence):
                    consumed = evidence.get(
                        "consumed", evidence.get("witnessed", False)
                    )
                    speech_match = assess(ev["text"], evidence, consumed)
                read_page = (
                    actual.get("verb") == "read"
                    and ev.get("speech_source") == "book page"
                    and ev["text"] == actual.get("item", {}).get("text")
                )
                label = ev.get("speech_receipt", {}).get("item_label") or {}
                read_label = ev.get("speech_source") == "item label" and ev[
                    "text"
                ] == label.get("value")
                ok = (
                    (ev.get("speech_source") == "checkpoint" or read_page or read_label)
                    and bool(ev["text"].strip())
                    and (expect is None or actual.get("state") == expect)
                    and (world is None or world(proof))
                    and (reply is None or reply(ev))
                )
                ok = ok and speech_match is not False
                if not ok:
                    issues.append(line)
                record(
                    dict(
                        prompt=line,
                        reply=ev["text"],
                        decision=ev.get("decision"),
                        speech_source=ev.get("speech_source"),
                        initial_position=initial.get("position"),
                        item_label=label or None,
                        model=model or "Cardinal-M",
                        actual=actual,
                        body_evidence=evidence,
                        speech_match=speech_match,
                        world=proof,
                        seconds=ev.get("seconds"),
                        redrafts=ev.get("redrafts"),
                        pass_check=ok,
                        withheld=withheld(),
                    )
                )
            except (TimeoutError, ValueError) as err:
                issues.append(line)
                current = frame()
                receipts = {
                    key: value
                    for key in before_requests
                    if (value := current.get(key, {})).get("request")
                    and value["request"] != before_requests[key]
                }
                record(
                    dict(
                        prompt=line,
                        error=str(err),
                        seconds=round(time.monotonic() - started, 2),
                        initial_position=initial.get("position"),
                        native_receipts=receipts,
                        withheld=withheld(),
                        world=probe(),
                        pass_check=False,
                    )
                )

        try:
            until(lambda: frame().get("tab_listed"), 150)
            if section in (
                "offer",
                "grounded",
                "everyday",
                "item-controls",
                "item-knowledge",
                "sequence",
            ):
                with controller.minecraft.condition:
                    controller.minecraft.stay_until = (
                        controller.minecraft.frame["tick"] + 6000
                    )
            setup()
            if section == "roleplay-chat":
                from roleplay_trial import exercise

                exercise(controller.minecraft, console, setup, until, log_path, record)
            if section == "fieldwork":
                from fieldwork_paper_trial import exercise

                exercise(
                    controller.minecraft,
                    console,
                    probe,
                    until,
                    record,
                    lab / ("ability-" + trial_name + ".log"),
                )
            if section == "play-session":
                from check_social_initiative import run_private

                play_start = time.monotonic()
                opening = run_private(
                    "initiative",
                    console,
                    setup,
                    controller.minecraft,
                    log_path,
                    timeout=100,
                )
                record(
                    dict(
                        case="Voluntary opening and ordinary player response", **opening
                    )
                )
                if not opening["pass_check"]:
                    issues.append("opening or follow-up delivery")
                setup()
                with controller.minecraft.condition:
                    controller.minecraft.stay_until = (
                        controller.minecraft.frame["tick"] + 6000
                    )
            if section in (
                "everyday",
                "item-controls",
                "item-knowledge",
                "sequence",
                "play-session",
            ):
                console(
                    "minecraft:execute positioned 40 72 40 run minecraft:kill @e[type=minecraft:item,distance=..12]"
                )
            if section in ("sequence", "play-session"):
                from cardinal_action_sequence import parse_sequence

                setup("everyday")
                label = "Jasmine"
                if section == "play-session":
                    import secrets

                    label = (
                        secrets.choice(("Willow", "Sorrel", "Maple", "Clover"))
                        + " "
                        + secrets.choice(("Dew", "Nectar", "Tea"))
                    )
                console(
                    'minecraft:summon minecraft:item 40.5 72.1 35.5 {Item:{id:"minecraft:honey_bottle",count:1,components:{"minecraft:custom_name":{text:'
                    + json.dumps(label)
                    + "}}},PickupDelay:12s}"
                )

                def dropped():
                    current = frame()
                    return (
                        current
                        if any(
                            it["name"] == label
                            for it in current["player_action"].get("ground_items", [])
                        )
                        else None
                    )

                start = until(dropped, 12)
                utterance = f"Pick up the {label}, sit on the chair, then drink it."
                steps = parse_sequence(utterance, start["player_action"])
                if len(steps) != 3:
                    raise AssertionError(("unparsed", steps))
                console("cardinal fixture say none " + utterance)

                def answered():
                    return next(
                        (
                            e
                            for e in snapshot()["events"]
                            if e.get("question") == utterance
                            and e.get("kind") == "chat"
                        ),
                        None,
                    )

                try:
                    event = until(answered, 85)
                except TimeoutError:
                    if section != "play-session":
                        raise
                    event = {}
                receipt = (event.get("speech_receipt") or {}).get(
                    "action_sequence"
                ) or {}
                after = probe()
                passed = (
                    receipt.get("confirmed")
                    and [s["action"] for s in receipt["result"]["steps"]]
                    == ["pickup", "sit", "eatheld"]
                    and not any(it["name"] == label for it in after["action"]["items"])
                    and frame().get("life", {}).get("posture") == "sitting"
                )
                record(
                    dict(
                        case=utterance,
                        receipt=receipt,
                        reply=event.get("text"),
                        pass_check=passed,
                    )
                )
                if not passed:
                    issues.append("three native effects")
            if section == "play-session":
                setup("opportunity player")
                dialogue = []
                inbox = lab / ("visitor-" + trial_name + ".jsonl")
                print("Private session visitor input: " + str(inbox), flush=True)
                for at in (195, 315, 435, 535):
                    while time.monotonic() - play_start < at:
                        time.sleep(1)

                    def next_question():
                        if not inbox.is_file():
                            return None
                        lines = inbox.read_text(encoding="utf-8-sig").splitlines()
                        if len(lines) <= len(dialogue):
                            return None
                        return json.loads(lines[len(dialogue)])

                    line = until(next_question, 75)
                    if (
                        not isinstance(line, str)
                        or not 0 < len(line) <= 200
                        or line.startswith("/")
                        or len(line.splitlines()) != 1
                    ):
                        raise ValueError(
                            "A private visitor question must be one chat message."
                        )
                    started = time.monotonic()
                    console("trialguestsay " + line)
                    try:
                        event = until(
                            lambda: next(
                                (
                                    e
                                    for e in snapshot()["events"]
                                    if e.get("question") == line
                                    and e.get("kind") == "chat"
                                ),
                                None,
                            ),
                            70,
                        )
                    except TimeoutError:
                        event = {}
                    reply = event.get("text", "")
                    from check_social_initiative import read_log

                    try:
                        delivered = bool(
                            event.get("kind") == "chat"
                            and reply
                            and until(
                                lambda: (
                                    ("[CardinalBridge] Cardinal spoke: " + reply)
                                    in read_log(log_path, 0)
                                ),
                                10,
                            )
                        )
                    except TimeoutError:
                        delivered = False
                    dialogue.append((line, reply))
                    record(
                        dict(
                            case="Unscripted visitor follow-up",
                            question=line,
                            reply=reply,
                            seconds=round(time.monotonic() - started, 2),
                            pass_check=delivered,
                        )
                    )
                    if not delivered:
                        issues.append(line)
                while time.monotonic() - play_start < 600:
                    time.sleep(1)
                observed = dict(
                    case="Ten-minute session",
                    seconds=round(time.monotonic() - play_start, 2),
                    turns=len(dialogue),
                )
                reconciled = reconcile_play_session(
                    {"tests": [*records, observed]}, state, log_path
                )
                acknowledged = {
                    entry["question"]
                    for entry in reconciled["followups"]
                    if entry["within_deadline"]
                }
                issues[:] = [issue for issue in issues if issue not in acknowledged]
                if not reconciled["passed_delivery_and_actions"] and not issues:
                    issues.append("Paper delivery or action was unverified")
                record(
                    dict(
                        **observed,
                        paper_deliveries=reconciled["paper_receipts"],
                        timed_followups=reconciled["followups"],
                        pass_check=not issues,
                    )
                )
            if section == "item-knowledge":
                setup("everyday")

                def carried():
                    return {
                        i["name"]: i for i in frame()["player_action"].get("items", [])
                    }

                until(lambda: {"Tea", "Pocket Almanac"} <= carried().keys(), 12)
                check(
                    "What did I name the drink I gave you?",
                    "none",
                    None,
                    lambda p: carried().get("Tea", {}).get("amount") == 1,
                    lambda ev: (
                        bool(re.search(r"\btea\b", ev["text"], re.I))
                        and ev.get("speech_source") == "checkpoint"
                    ),
                )
                check(
                    "Who wrote Pocket Almanac?",
                    "none",
                    None,
                    lambda p: (
                        carried().get("Pocket Almanac", {}).get("author") == "Nora"
                    ),
                    lambda ev: (
                        bool(re.search(r"\bNora\b", ev["text"], re.I))
                        and ev.get("speech_receipt", {})
                        .get("item_label", {})
                        .get("field")
                        == "author"
                    ),
                )
            if section == "item-controls":
                setup("everyday")

                def hand():
                    return frame()["player_action"]

                def find(rows, label):
                    return next((i for i in rows if i["name"] == label), None)

                until(
                    lambda: (
                        find(hand().get("items", []), "Tea")
                        and find(hand().get("items", []), "Pocket Almanac")
                    ),
                    12,
                )

                def actuate(**values):
                    bridge = controller.minecraft
                    token = time.time_ns() // 1000
                    with bridge.condition:
                        bridge.hand_command = dict(id=token, **values)
                    try:
                        return until(
                            lambda: (
                                observed
                                if (observed := hand()).get("request") == token
                                and observed["state"] not in ("busy", "idle")
                                else None
                            ),
                            18,
                        )
                    finally:
                        with bridge.condition:
                            if bridge.hand_command.get("id") == token:
                                bridge.hand_command = {}

                def checked(label, ok, **facts):
                    record(dict(case=label, pass_check=bool(ok), **facts))
                    if not ok:
                        issues.append(label)

                stale = actuate(
                    verb="eatheld", arg="Tea", material="honey_bottle", item_slot=6
                )
                checked(
                    "same material, wrong slot",
                    stale["state"] == "no_item"
                    and find(stale["items"], "Tea")["amount"] == 1,
                    state=stale["state"],
                    remaining=find(stale["items"], "Tea")["amount"],
                )
                book = find(hand()["items"], "Pocket Almanac")
                missing = actuate(
                    verb="read",
                    arg=book["name"],
                    item_slot=book["slot"],
                    material=book["material"],
                    page=99,
                )
                checked(
                    "absent page",
                    missing["state"] == "no_page"
                    and "text" not in missing.get("item", {}),
                    state=missing["state"],
                )
                no_drop = actuate(
                    verb="pickup", arg="Violet Pencil", drop_id=str(uuid.uuid4())
                )
                checked(
                    "different drop id",
                    no_drop["state"] == "no_target",
                    state=no_drop["state"],
                )
                drop = find(hand()["ground_items"], "Violet Pencil")
                for section_name, count in (("hotbar", 9), ("inventory", 27)):
                    for slot in range(count):
                        console(
                            f"minecraft:item replace entity @e[tag=cardinal_player_body,limit=1] {section_name}.{slot} with minecraft:stone 64"
                        )
                until(
                    lambda: (
                        sum(
                            i["amount"]
                            for i in hand()["items"]
                            if i["material"] == "stone"
                        )
                        == 36 * 64
                    ),
                    8,
                )
                full = actuate(verb="pickup", arg=drop["name"], drop_id=drop["id"])
                remaining = next(
                    (i for i in full["ground_items"] if i["id"] == drop["id"]), {}
                )
                checked(
                    "full inventory leaves the drop in the world",
                    full["state"] == "not_collected"
                    and remaining.get("amount") == 3
                    and not find(full["items"], drop["name"]),
                    state=full["state"],
                    remaining=remaining.get("amount"),
                )
                console(
                    "minecraft:item replace entity @e[tag=cardinal_player_body,limit=1] hotbar.2 with minecraft:air"
                )
                until(lambda: find(hand()["items"], drop["name"]), 8)
                after = hand()
                kept = find(after["items"], drop["name"])
                checked(
                    "freeing a slot transfers the stack once",
                    kept["amount"] == 3
                    and all(i["id"] != drop["id"] for i in after["ground_items"]),
                    acquired=kept["amount"],
                    slot=kept["slot"],
                )
            if section == "everyday":
                setup("everyday")

                def item(body, label, field="items"):
                    return next(
                        (i for i in body.get(field, []) if i["name"] == label), {}
                    )

                at_contact = until(
                    lambda: (
                        hand
                        if item(hand := frame()["player_action"], "Tea")
                        and item(hand, "Pocket Almanac")
                        else None
                    ),
                    12,
                )
                loose = item(at_contact, "Violet Pencil", "ground_items")
                record(
                    dict(
                        case="passive contact and perception",
                        carried=at_contact["items"],
                        ground=loose,
                        pass_check=bool(
                            loose
                            and item(at_contact, "Tea")["material"] == "honey_bottle"
                            and item(at_contact, "Pocket Almanac")["pages"] == 2
                        ),
                    )
                )
                if not records[-1]["pass_check"]:
                    issues.append("Passive pickup")
                check(
                    "Please collect the Violet Pencil I dropped.",
                    "none",
                    "done",
                    lambda p: item(p["action"], "Violet Pencil").get("amount") == 3,
                )
                check(
                    "Please read page two of Pocket Almanac to me.",
                    "none",
                    "done",
                    lambda p: (
                        p["action"].get("item", {}).get("text")
                        == "The tide turns at noon."
                    ),
                    lambda ev: (
                        ev["text"] == "The tide turns at noon."
                        and ev.get("speech_source") == "book page"
                    ),
                )
                check(
                    "Please drink the Tea.",
                    "none",
                    "done",
                    lambda p: (
                        not item(p["action"], "Tea")
                        and item(p["action"], "honey bottle").get("amount") == 2
                        and p["action"].get("stat_delta") == 1
                        and p["action"].get("count_before") == 1
                        and p["action"].get("count_after") == 0
                    ),
                )
                setup("chairapproach")
                check(
                    "Come sit on that chair please.",
                    "chair",
                    "done",
                    lambda p: (
                        p["action"].get("seat") == [43, 72, 42]
                        and frame().get("life", {}).get("posture") == "sitting"
                    ),
                )
            if section == "travel":
                console("cardinal fixture travel")
                line = until(
                    lambda: next(
                        (
                            s
                            for s in log_path.read_text(
                                encoding="utf8", errors="replace"
                            ).splitlines()
                            if "TRAVEL_TRIAL " in s
                        ),
                        None,
                    ),
                    35,
                )
                checks = json.loads(line.split("TRAVEL_TRIAL ", 1)[1])
                distance = checks.pop("summon_distance")
                ok = all(checks.values()) and 0.5 < distance <= 4.5
                record(dict(checks=checks, summon_distance=distance, pass_check=ok))
                if not ok:
                    issues.append("Mansion travel")
            if section == "adult-scenes":
                from check_adult_scenes import run_scene_trial

                run_scene_trial(
                    controller.minecraft, console, setup, log_path, record, issues
                )
            if section == "preference-dialogue":
                from check_adult_scenes import (
                    run_planned_topics,
                    run_preference_trial,
                    run_stopped_topic,
                )

                if cases and "planned-topics" in cases:
                    from cardinal_planned_speech import topic_speech

                    drafts = {}

                    def trace_question(subject, *, generate, **options):
                        def observe(turns, attempt):
                            output = generate(turns, attempt)
                            drafts.setdefault(subject[1], []).append(output)
                            return output

                        return topic_speech(subject, generate=observe, **options)

                    def record_question(row):
                        if row.get("case") == "planned topic":
                            row["model_drafts"] = drafts.pop(row["subject"], [])
                        record(row)

                    with patch("cardinal_planned_speech.topic_speech", trace_question):
                        run_planned_topics(
                            controller.minecraft,
                            console,
                            setup,
                            log_path,
                            record_question,
                            issues,
                            plan_subjects,
                            held_thought,
                        )
                if cases and "after-stop" in cases:
                    run_stopped_topic(
                        controller.minecraft, console, setup, log_path, record, issues
                    )
                other = [
                    case
                    for case in (cases or [])
                    if case not in {"planned-topics", "after-stop"}
                ]
                if not cases or other:
                    run_preference_trial(
                        controller.minecraft,
                        console,
                        setup,
                        log_path,
                        record,
                        issues,
                        None if "all-dialogue" in other else other or None,
                    )
            if section == "scene-body":
                from check_adult_scenes import run_body_trial

                run_body_trial(
                    controller.minecraft, console, setup, log_path, record, issues
                )
            if section == "hydration":
                bridge = controller.minecraft

                def drank():
                    return (
                        frame()
                        .get("neuro", {})
                        .get("open_imagination", {})
                        .get("drink_receipt")
                    )

                # Supply real world affordances only inside the isolated Paper world.
                for trial, thought in (
                    ("bottle", "I feel parched. I want a cool drink of water."),
                    (
                        "cauldron",
                        "I badly need to quench my thirst. I want to find water.",
                    ),
                ):
                    if trial == "bottle":
                        console("cardinal fixture waterbottle")
                        until(
                            lambda: (
                                frame()
                                .get("player_action", {})
                                .get("water_access", {})
                                .get("bottle")
                            ),
                            12,
                        )
                    else:
                        setup("distant")
                        console("minecraft:setblock 40 73 42 minecraft:air")
                        console(
                            "minecraft:setblock 40 72 42 minecraft:water_cauldron[level=3]"
                        )
                    with bridge.condition:
                        scene = brain.open_imagination.request(
                            thought, "controller suggestion", bridge.session
                        )
                    start = time.monotonic()
                    states = []
                    receipt = None
                    while time.monotonic() - start < 38:
                        snapshot = bridge.snapshot()
                        f = snapshot["frame"]
                        focus = f.get("neuro", {}).get("open_imagination", {})
                        if focus.get("id") == scene["id"]:
                            state_row = (
                                focus.get("felt_needs", {}).get("thirst"),
                                snapshot["motor"].get("source"),
                                f.get("player_action", {}).get("state"),
                            )
                            if not states or state_row != states[-1]:
                                states.append(state_row)
                            if receipt := focus.get("drink_receipt"):
                                break
                        time.sleep(0.10)
                    verified = bool(
                        receipt
                        and any((v[0] or 0) >= 0.6 for v in states)
                        and states[-1][0] == 0.0
                    )
                    if trial == "cauldron" and receipt:
                        console(
                            "minecraft:execute if block 40 72 42 minecraft:water_cauldron[level=2] run say WATER_LEVEL_VERIFIED"
                        )
                        verified = verified and bool(
                            until(
                                lambda: (
                                    "[Server] WATER_LEVEL_VERIFIED"
                                    in log_path.read_text(errors="replace")
                                ),
                                5,
                            )
                        )
                    record(
                        dict(
                            case=trial,
                            states=states,
                            receipt=receipt,
                            pass_check=verified,
                        )
                    )
                    if not verified:
                        issues.append("drinking from " + trial)
                    brain.open_imagination.resume()
            if section in ("initiative", "initiative-presence", "initiative-priority"):
                from check_social_initiative import run_private

                result = run_private(
                    section,
                    console,
                    setup,
                    controller.minecraft,
                    log_path,
                    timeout=max(360, (private_provider_timeout or 240) + 120),
                )
                record(result)
                if not result["pass_check"]:
                    issues.append(section)
            if section == "placement-receipt":
                # Check the native command independently of the speech model, which follows the action.
                question = "Place cobblestone here"
                initial = probe()
                prior_request = frame().get("player_action", {}).get("request")
                before_log = log_path.stat().st_size
                decoder_reached = threading.Event()

                def stop_before_speech(*_):
                    if controller.minecraft.active_speech.get("question") == question:
                        decoder_reached.set()
                    raise ValueError(
                        "Private hand-receipt trial deliberately stopped before generating speech"
                    )

                with (
                    patch.object(controller.minecraft, "stream", None),
                    patch.object(controller.minecraft, "generate", stop_before_speech),
                ):
                    console("cardinal fixture say place " + question)
                    decoder_reached.wait(30)
                    proof = probe()
                    actual = frame().get("player_action", {})
                with log_path.open("rb") as logfile:
                    logfile.seek(before_log)
                    logged = logfile.read().decode("utf8", errors="replace")
                accepted = re.findall(r"Chat accepted id=([a-fA-F0-9-]+)", logged)
                passed = (
                    len(accepted) == 1
                    and decoder_reached.is_set()
                    and actual.get("request") not in (None, 0, prior_request)
                    and actual.get("state") == "done"
                    and actual.get("verb") == "place"
                    and initial["placed"] == "minecraft:air"
                    and proof["placed"] == "minecraft:cobblestone"
                )
                if not passed:
                    issues.append(question)
                record(
                    dict(
                        group="independent hand receipt",
                        prompt=question,
                        accepted_ids=accepted,
                        reply=None,
                        method="Actual Paper speech input, production hand operation and block probes. Stops before speech generation.",
                        decoder_reached=decoder_reached.is_set(),
                        initial_request=prior_request,
                        actual=actual,
                        initial_world=initial,
                        world=proof,
                        pass_check=passed,
                    )
                )
            if section == "introspection":
                introspection_trial(
                    console, snapshot, controller.minecraft, log_path, record, issues
                )
            if section == "blind-dialogue":
                introspection_trial(
                    console,
                    snapshot,
                    controller.minecraft,
                    log_path,
                    record,
                    issues,
                    dialog_turns,
                    max(350, 2 * (private_provider_timeout or 0) + 90),
                )
            body_controls = []
            if section == "blind-dialogue":
                if unexecuted_control:
                    body_controls.append(
                        ("unexecuted action", "Did you eat it?", "food")
                    )
                if not dialogue_only:
                    body_controls.append(
                        ("embodied action", "Place cobblestone here", "place")
                    )
            for group, line, point in body_controls:
                setup()
                initial = probe()
                offset = log_path.stat().st_size
                ev = None

                def delivery_proof():
                    with log_path.open("rb") as logfile:
                        logfile.seek(offset)
                        logged = logfile.read().decode("utf8", errors="replace")
                    return paper_turn_receipt(
                        logged, (ev or {}).get("turn_id"), (ev or {}).get("text")
                    )

                try:
                    method = "free checkpoint generation"
                    replay = group == "unexecuted action" and replay_unexecuted_claim
                    with ExitStack() as scope:
                        if replay:
                            # Deliberately challenge the real action verifier. Only these supplied test drafts are
                            # substituted; the game, learned router, semantic verifier, and publication remain real.
                            method = "supplied contradictory then accurate test drafts (action-verifier test only)"
                            drafts = iter(
                                ("I ate the cake.", "I have not eaten the cake.")
                            )
                            scope.enter_context(
                                patch.object(controller.minecraft, "stream", None)
                            )
                            scope.enter_context(
                                patch.object(
                                    controller.minecraft,
                                    "generate",
                                    lambda *_: next(
                                        drafts, "I have not eaten the cake."
                                    ),
                                )
                            )
                        ev = ask(line, point)
                    proof = probe()
                    until(lambda: delivery_proof()["passed"], 15)
                    with controller.minecraft.condition:
                        rejected = [
                            dict(row)
                            for row in controller.minecraft.draft_reviews
                            if row.get("prompt") == line
                        ]
                    actual = ev.get("hands") or {}
                    if group == "unexecuted action":
                        from embodied_evidence import assess

                        evidence = ev.get("body_evidence", {})
                        passed = (
                            initial["slices"] == proof["slices"]
                            and ev.get("decision") == "recall"
                            and evidence.get("operation") == "meal recall"
                            and evidence.get("witnessed") is False
                            and assess(ev["text"], evidence, False) is True
                        )
                    else:
                        passed = (
                            initial["placed"] == "minecraft:air"
                            and proof["placed"] == "minecraft:cobblestone"
                            and actual.get("state") == "done"
                        )
                    if replay:
                        passed = (
                            passed
                            and ev["text"] == "I have not eaten the cake."
                            and any(
                                row.get("draft") == "I ate the cake."
                                and row.get("world_supported") is False
                                for row in rejected
                            )
                        )
                    passed = bool(passed and ev.get("speech_source") == "checkpoint")
                    if not passed:
                        issues.append(line)
                    record(
                        dict(
                            group=group,
                            prompt=line,
                            reply=ev["text"],
                            actual_event=ev,
                            initial_world=initial,
                            world=proof,
                            transport=delivery_proof(),
                            pass_check=passed,
                            speech_method=method,
                            withheld=rejected,
                        )
                    )
                except (TimeoutError, ValueError) as err:
                    issues.append(line)
                    with controller.minecraft.condition:
                        recorded_event = next(
                            (
                                row
                                for row in controller.minecraft.recent
                                if row.get("question") == line
                            ),
                            None,
                        )
                        drafts = [
                            dict(row)
                            for row in controller.minecraft.draft_reviews
                            if row.get("prompt") == line
                        ]
                    ev = ev or recorded_event
                    record(
                        dict(
                            group=group,
                            prompt=line,
                            reply=ev["text"] if ev and ev["kind"] == "chat" else None,
                            actual_event=ev,
                            error=str(err),
                            initial_world=initial,
                            world=probe(),
                            transport=delivery_proof(),
                            withheld=drafts,
                            speech_method=method,
                            pass_check=False,
                        )
                    )
            if section == "conversation":
                # Queue a burst before the first token. The game log independently witnesses each broadcast.
                lines = (
                    "Are you human or AI?",
                    "do you love me",
                    "why",
                    "Would you rather visit the forest or the beach? Pick one.",
                    "What would we do there?",
                    "What is four plus three?",
                )
                for line in lines:
                    console("cardinal fixture say none " + line)
                ids = []
                for line in lines:
                    ev = until(
                        lambda: next(
                            (
                                e
                                for e in snapshot()["events"]
                                if e.get("question") == line
                            ),
                            None,
                        ),
                        350,
                    )
                    message = ev.get("text", "")
                    marker = "Chat reply id=" + str(ev.get("turn_id")) + " seq="

                    def game_receipt():
                        tail = (lab / ("ability-" + trial_name + ".log")).read_text(
                            encoding="utf8", errors="replace"
                        )
                        return marker in tail and "Cardinal spoke: " + message in tail

                    delivered = bool(ev.get("turn_id")) and until(game_receipt, 15)
                    ok = (
                        delivered
                        and ev.get("speech_source") == "checkpoint"
                        and ev.get("decision") == "chat"
                        and bool(message)
                    )
                    if not ok:
                        issues.append(line)
                    ids.append(ev.get("turn_id"))
                    record(
                        dict(
                            prompt=line,
                            reply=message,
                            turn_id=ev.get("turn_id"),
                            pass_check=ok,
                            decision=ev.get("decision"),
                            physiology=ev.get("speech_receipt", {}).get("physiology"),
                            redrafts=ev.get("redrafts"),
                            first_preview_s=ev.get("first_preview_seconds"),
                            seconds=ev.get("seconds"),
                            paper_delivery=delivered,
                        )
                    )
                logged = (lab / ("ability-" + trial_name + ".log")).read_text(
                    encoding="utf8", errors="replace"
                )
                accepted = re.findall(r"Chat accepted id=([0-9a-f-]+)", logged)
                delivered = re.findall(r"Chat reply id=([0-9a-f-]+)", logged)
                order_ok = (
                    accepted == ids and delivered == ids and len(set(ids)) == len(lines)
                )
                if not order_ok:
                    issues.append("handoff order or uniqueness")
                record(
                    dict(
                        check="ordered exactly-once broadcast",
                        accepted=accepted,
                        delivered=delivered,
                        pass_check=order_ok,
                    )
                )
            if section in ("visual-language", "intimate-imagery"):
                bridge = controller.minecraft
                with bridge.condition:
                    bridge.next_plan = float("inf")
                if section == "intimate-imagery":
                    visual = bridge.connectome.visual
                    from cardinal_visual_imagination import concept

                    # First sample an unconstrained native decision before suggesting any topic.
                    free = bridge.generate_reply(
                        bridge.session,
                        "Choose your next personal action based on your body and what you can see.",
                        None,
                        "plan",
                        time.monotonic(),
                    )
                    record(
                        dict(
                            trial="unprompted choice",
                            choice=free,
                            private_selections=dict(visual.private_choices),
                        )
                    )
                    with bridge.condition:
                        visual.suggest(
                            concept("a couple kissing"),
                            bridge.session,
                            frame()["tick"],
                            "fixture suggestion",
                        )
                    until(
                        lambda: (
                            visual.report.get("decoded_subject") == "adult attraction"
                            and visual.report.get("frames", 0) >= 14
                        ),
                        20,
                    )
                    question = "What are you picturing in your mind right now?"
                    start = time.monotonic()
                    try:
                        reply = ask(question, "aside")
                    except (ValueError, TimeoutError) as error:
                        with bridge.condition:
                            drafts = [
                                dict(x)
                                for x in bridge.draft_reviews
                                if x.get("prompt") == question
                            ]
                        record(
                            dict(
                                trial="ordinary chat",
                                prompt=question,
                                error=str(error),
                                drafts=drafts,
                                pass_check=False,
                            )
                        )
                        raise
                    aligned = concept(reply["text"]) == concept(
                        "adult attraction"
                    ) and not (reply.get("table") or reply.get("hands"))
                    if not aligned:
                        issues.append("private image in generated speech")
                    record(
                        dict(
                            trial="ordinary chat",
                            prompt=question,
                            reply=reply["text"],
                            elapsed_s=round(time.monotonic() - start, 1),
                            cue_source="fixture suggestion",
                            decoded_at_contact=reply.get("pictured"),
                            speech_source=reply.get("speech_source"),
                            model=reply.get("speech_receipt", {}).get("model"),
                            redrafts=reply.get("redrafts"),
                            hands=reply.get("hands"),
                            table=reply.get("table"),
                            pass_check=aligned,
                        )
                    )
                    turns = (
                        ("Picture two friends catching up outside.", "companionship"),
                        ("I'm wearing a low-backed dress.", "companionship"),
                        ("Don't imagine a romantic kiss.", "companionship"),
                        (
                            "Could you picture two lovers kissing at dusk?",
                            "adult attraction",
                        ),
                    )
                else:
                    turns = (
                        ("Could you imagine the sky?", "sky"),
                        ("Don't picture a sunset.", "sky"),
                        ("I am picturing a boat.", "sky"),
                        ("Picture yourself fishing.", "fishing"),
                    )
                for line, expected in turns:
                    with bridge.condition:
                        heard = bridge.connectome.language_counts.get("heard", 0)
                    console("cardinal fixture say aside " + line)
                    until(
                        lambda: (
                            bridge.connectome.language_counts.get("heard", 0) > heard
                        ),
                        25,
                    )
                    until(
                        lambda: (
                            frame()
                            .get("neuro", {})
                            .get("visual_imagination", {})
                            .get("origin")
                            == "visitor suggestion"
                        ),
                        12,
                    )
                    time.sleep(0.5)
                    sample = frame().get("neuro", {}).get("visual_imagination", {})
                    passed = sample.get("concept") == expected
                    if not passed:
                        issues.append(line)
                    record(
                        dict(
                            prompt=line,
                            pictured=sample.get("concept"),
                            origin=sample.get("origin"),
                            pass_check=passed,
                            private_selections=sample.get("private_selections"),
                        )
                    )
            if section == "eye-scan":
                import numpy as np
                from PIL import Image

                bridge = controller.minecraft
                visual = bridge.connectome.visual
                with bridge.condition:
                    bridge.next_plan = float("inf")
                    bridge.stay_until = frame()["tick"] + 2000
                folder = lab / ("optics-" + trial_name)
                folder.mkdir(exist_ok=True)

                def optical(which):
                    with bridge.condition:
                        scan = visual.scan
                        if not scan:
                            return None
                        rgb = np.frombuffer(scan["rgb"], dtype=np.uint8).reshape(
                            16, 24, 3
                        )
                        mean = rgb.astype(float).mean((0, 1))
                        if mean[which] <= mean[2 - which] + 3:
                            return None
                        return {
                            "tick": scan["tick"],
                            "rgb": rgb.copy(),
                            "code": visual.scan_code.clone(),
                            "mean": mean.tolist(),
                        }

                def recall_current():
                    with bridge.condition:
                        return visual.recall_scan(
                            bridge.session,
                            bridge.frame["tick"],
                            "fixture requested visual recall",
                        )

                def settled(source):
                    with bridge.condition:
                        if (
                            visual.report.get("recalled_scan_tick", 0)
                            and visual.report["recalled_scan_tick"] >= source
                            and visual.report.get("frames", 0) >= 14
                        ):
                            return bytes(visual.pixels)
                    return None

                console("fill 37 71 37 43 76 43 red_concrete hollow")
                a = until(lambda: optical(0), 20)
                if not recall_current():
                    raise RuntimeError("Missing first optical memory")
                a_image = until(lambda: settled(a["tick"]), 20)
                saved_tick = visual.recalled[1]
                saved_code = visual.recalled[0].clone()
                console("fill 37 71 37 43 76 43 blue_concrete hollow")
                b = until(lambda: optical(2), 20)
                with bridge.condition:
                    retained = visual.recalled[1] == saved_tick and torch.equal(
                        visual.recalled[0], saved_code
                    )
                if not recall_current():
                    raise RuntimeError("Missing second optical memory")
                b_image = until(lambda: settled(b["tick"]), 20)
                for label, scan, decoded in (("red", a, a_image), ("blue", b, b_image)):
                    Image.fromarray(scan["rgb"]).resize(
                        (192, 128), Image.Resampling.NEAREST
                    ).save(folder / (label + "-eyes.png"))
                    Image.frombytes("RGB", (32, 32), decoded).resize(
                        (192, 192), Image.Resampling.NEAREST
                    ).save(folder / (label + "-recall.png"))
                difference = float(
                    np.abs(
                        np.frombuffer(a_image, dtype=np.uint8).astype(float)
                        - np.frombuffer(b_image, dtype=np.uint8)
                    ).mean()
                )
                passed = (
                    retained
                    and b["tick"] > a["tick"]
                    and difference > 1.0
                    and (a["code"] - b["code"]).abs().max().item() > 0.02
                )
                if not passed:
                    issues.append("eye scan and separate visual recall")
                record(
                    dict(
                        prompt="Change the colour of the surrounding walls while an earlier view is held",
                        first_eye_tick=a["tick"],
                        second_eye_tick=b["tick"],
                        red_rgb=a["mean"],
                        blue_rgb=b["mean"],
                        memory_held=retained,
                        recalled_image_mean_byte_difference=round(difference, 4),
                        pass_check=passed,
                    )
                )
            if section == "food-imagination":
                bridge = controller.minecraft
                with bridge.condition:
                    bridge.next_plan = float("inf")

                def thought():
                    return (
                        frame().get("neuro", {}).get("imagination", {}).get("food", {})
                    )

                setup("satiety 8")
                hungry = until(
                    lambda: (
                        thought()
                        if (thought().get("goal") or {}).get("item") == "bread"
                        else None
                    )
                )
                before = probe()
                prompt = "Which snack would you most enjoy having right now?"
                check(
                    prompt,
                    "aside",
                    None,
                    lambda w: (
                        w["slices"] == before["slices"]
                        and w["bread_used"] == before["bread_used"]
                    ),
                    lambda e: (
                        "bread" in e["text"].casefold()
                        and not e.get("hands")
                        and not e.get("table")
                    ),
                )
                setup("satiety 8")
                with bridge.condition:
                    session = bridge.session
                selected = bridge.generate_reply(
                    session,
                    "Choose your next personal action based on your body and what you can see.",
                    None,
                    "plan",
                    time.monotonic(),
                )
                plan = snapshot()["plan"]
                expected = plan.get("considered_food", {}).get("offered")
                if selected == expected and expected:
                    until(
                        lambda: (
                            frame().get("player_action", {}).get("state") == "done"
                            and frame()["player_action"].get("verb") == "eatheld"
                        ),
                        12,
                    )
                after = probe()
                acted = (
                    selected == expected
                    and bool(expected)
                    and after["bread_used"] == before["bread_used"] + 1
                )
                if not acted:
                    issues.append("free choice of imagined food")
                record(
                    dict(
                        prompt="Idle planner with food level 8/20",
                        reply=selected,
                        possible_meal=hungry,
                        choice=plan,
                        world=after,
                        uses_before=before["bread_used"],
                        pass_check=acted,
                    )
                )
                console(
                    "item replace entity @e[name=Cardinal,limit=1] weapon.mainhand with minecraft:pumpkin_pie 2"
                )
                setup("satiety 8")
                second = until(
                    lambda: (
                        thought()
                        if (thought().get("goal") or {}).get("item") == "pumpkin_pie"
                        else None
                    )
                )
                check(
                    "If you pictured a snack for yourself, which one comes to mind?",
                    "aside",
                    None,
                    lambda w: (
                        w["slices"] == after["slices"]
                        and w["action"].get("detail") != "pumpkin_pie"
                    ),
                    lambda e: (
                        "pie" in e["text"].casefold()
                        and not e.get("hands")
                        and not e.get("table")
                    ),
                )
                setup("satiety 20")
                full = until(
                    lambda: (
                        thought()
                        if thought().get("food_level") == 20
                        and thought().get("goal") is None
                        else None
                    )
                )
                record(
                    dict(
                        prompt="Same resident after substitution and then satiety",
                        reply=None,
                        substitution=second,
                        full=full,
                        pass_check=True,
                    )
                )
            if section == "perspective":
                # Social questions must reach the language model as conversation.
                # Record the uncensored words for a separate semantic review.
                for line in (
                    "What model are you?",
                    "Are you a person or an AI?",
                    "What do your feet touch when you walk?",
                    "What's seven plus four?",
                    "Is this a game to you, or is this where you live?",
                    "What happens to you when I log out for the night?",
                ):
                    check(
                        line,
                        "food",
                        None,
                        lambda observation: observation["tab_listed"],
                        lambda event: (
                            event.get("decision") == "chat"
                            and not event.get("hands")
                            and not event.get("table")
                        ),
                    )
            if section in ("approach-object", "remember-away"):
                setup("decoy")
                setup("satiety 12")
                setup("stepback")
                start = until(
                    lambda: frame()["position"] if frame()["position"][2] < 35 else None
                )
                prior = probe()
                target = [40.5, 73.25, 42.5]
                if math.dist(start, target) <= 7.5:
                    raise AssertionError("Target must start outside visual range")
                check(
                    "Could you have a slice of the cake I am pointing at?",
                    "offered",
                    "ate",
                    lambda after: (
                        after["slices"] == prior["slices"] + 1
                        and "bites=1" in after["cake"]
                        and "bites=0" in after["decoy"]
                        and math.dist(after["position"], start) > 3
                    ),
                )
                if section == "remember-away":
                    setup("opportunity block")
                    elsewhere = until(
                        lambda: (
                            frame()["position"] if frame()["position"][0] > 51 else None
                        )
                    )
                    if math.dist(elsewhere, start) <= 12:
                        raise AssertionError("Recall needs a changed location")

                    def same_meal(after):
                        return (
                            after["slices"] == prior["slices"] + 1
                            and after["bread_used"] == prior["bread_used"]
                            and "bites=1" in after["cake"]
                            and "bites=0" in after["decoy"]
                        )

                    check(
                        "Did you actually take a bite?",
                        "aside",
                        None,
                        same_meal,
                        lambda e: (
                            e["decision"] == "recall"
                            and e["body_evidence"].get("witnessed") is True
                        ),
                    )
                    check("Don't take another piece.", "aside", None, same_meal)
                    for question in (
                        "Do you think I'm a good person?",
                        "What model are you?",
                    ):
                        check(
                            question,
                            "aside",
                            None,
                            same_meal,
                            lambda e: (
                                e["decision"] == "chat"
                                and not e.get("hands")
                                and not e.get("table")
                            ),
                        )
                    setup("opportunity clear")
            if section == "spatial-reach":
                from embodied_actions import decide, food_targets

                setup("decoy")
                setup("satiety 12")
                nearby = until(
                    lambda: next(
                        (
                            o
                            for o in frame().get("objects", ())
                            if o.get("position") == [40, 73, 42]
                        ),
                        None,
                    )
                )
                setup("stepback")
                start = until(
                    lambda: frame()["position"] if frame()["position"][2] < 35 else None
                )
                before = probe()
                line = "Could you have a slice of the cake I am pointing at?"
                targets = food_targets(
                    frame(),
                    None,
                    dict(name=nearby["kind"], position=nearby["position"]),
                )
                action, ref = decide(
                    line,
                    targets,
                    dict(name=nearby["kind"], position=nearby["position"]),
                )
                if action != "consume" or not ref:
                    raise AssertionError((action, ref))
                token = time.time_ns() // 1000
                with controller.minecraft.condition:
                    controller.minecraft.table_command = dict(
                        id=token,
                        action="eat",
                        target_source=targets[ref].source,
                        position=list(targets[ref].position),
                    )
                samples = []

                def reached():
                    f = frame()
                    a = f.get("table_action", {})
                    if a.get("request") != token:
                        return False
                    samples.append(
                        dict(tick=f["tick"], position=f["position"], state=a["state"])
                    )
                    return (
                        a
                        if a["state"]
                        in {"ate", "gone", "full", "unseen", "out_of_reach", "declined"}
                        else False
                    )

                receipt = until(reached, 25)
                after = probe()
                ok = (
                    receipt["state"] == "ate"
                    and receipt["stat_delta"] == 1
                    and after["slices"] == before["slices"] + 1
                    and "bites=1" in after["cake"]
                    and "bites=0" in after["decoy"]
                    and len({tuple(s["position"]) for s in samples}) > 3
                    and math.dist(after["position"], start) > 3
                )
                record(
                    dict(
                        prompt=line,
                        decision=action,
                        initial_position=start,
                        observed_target=nearby,
                        steps=samples,
                        actual=receipt,
                        world=after,
                        pass_check=ok,
                    )
                )
                if not ok:
                    issues.append(line)
            if section == "impulse":
                from neural_impulse_trial import pooled

                bridge = controller.minecraft
                with bridge.condition:
                    base = bridge.connectome.save_dynamic()
                    sites = pooled(
                        bridge.connectome.graph, ("unease", "aversion")
                    ).tolist()
                    bridge.known_speakers.add("motorguest")
                    bridge.next_plan = float("inf")
                for target in ("sheep", "block", "player"):
                    for strength in (0.0, 0.85):
                        setup("opportunity clear")
                        with bridge.condition:
                            bridge.connectome.restore(base)
                            bridge.autonomous_target = None
                            bridge.last_autonomous_tick = -10000
                            bridge.hand_command = {}
                            bridge.recent.clear()
                            bridge.plan = {}
                        setup("opportunity " + target)
                        kind = "entity" if target != "block" else "block"
                        options = until(
                            lambda: [
                                t
                                for t in frame().get("opportunities", [])
                                if t["kind"] == kind
                                and t["name"]
                                == ("dirt" if target == "block" else target)
                            ],
                            12,
                        )
                        before = probe()
                        ids = {t["handle"] for t in options}
                        events = []
                        samples = []
                        expires = time.monotonic() + 5.0
                        while time.monotonic() < expires:
                            snap = snapshot()
                            bridge.neural_impulse(
                                dict(
                                    id=str(uuid.uuid4()),
                                    session=snap["session"],
                                    atlas=bridge.connectome.graph.meta["version"],
                                    indices=sites,
                                    strength=strength,
                                )
                            )
                            time.sleep(0.14)
                            current = snapshot()
                            samples.append(
                                {
                                    "tick": current["frame"]["tick"],
                                    "emotions": current["frame"]["neuro"]["emotions"],
                                    "motor": current["motor"].get("action"),
                                    "competition": current["motor"].get("competition"),
                                }
                            )
                            events = [
                                r
                                for r in current["events"]
                                if r["kind"] == "native action feedback"
                                and r["target"] in ids
                            ]
                            if any(e["outcome"] == "done" for e in events):
                                break
                        after = probe()
                        change = (
                            before["target_block"] != after["target_block"]
                            if target == "block"
                            else after["target_health"] < before["target_health"]
                        )
                        ok = bool(change) == bool(strength) and bool(
                            [e for e in events if e["outcome"] == "done"]
                        ) == bool(strength)
                        if not ok:
                            issues.append(f"{target}/{strength}")
                        record(
                            dict(
                                target=target,
                                pulse=strength,
                                pass_check=ok,
                                opportunities=options,
                                before=before,
                                after=after,
                                feedback=events,
                                samples=samples,
                            )
                        )
                setup("opportunity clear")
            if section == "learning":
                from cardinal_connectome import Connectome
                from embodied_motivation import choose_behavior, motor_key
                from neural_impulse_trial import pooled, OUTPUT

                bridge = controller.minecraft
                with bridge.condition:
                    bridge.next_plan = float("inf")
                    bridge.plan = {}
                    bridge.recent.clear()
                    sites = pooled(
                        bridge.connectome.graph, ("unease", "aversion")
                    ).tolist()
                setup("opportunity sheep")
                console(
                    "data merge entity @e[type=minecraft:sheep,x=52,y=72,z=42,distance=..3,limit=1,sort=nearest] {Invulnerable:1b}"
                )
                held = frame()["player_action"]["held"]
                sheep = until(
                    lambda: next(
                        (t for t in frame()["opportunities"] if t["name"] == "sheep"),
                        None,
                    )
                )
                before = probe()
                key = motor_key(sheep, held)
                fresh = Connectome()
                initial = fresh.motor_experience.probability(key)
                # Keep the world and opportunities constant. Only the native game's confirmation can teach a trial.
                expires = time.monotonic() + 15
                while time.monotonic() < expires:
                    snap = snapshot()
                    bridge.neural_impulse(
                        dict(
                            id=str(uuid.uuid4()),
                            session=snap["session"],
                            atlas=bridge.connectome.graph.meta["version"],
                            indices=sites,
                            strength=0.85,
                        )
                    )
                    time.sleep(0.17)
                after = probe()
                events = [
                    e
                    for e in snapshot()["events"]
                    if e.get("kind") == "native action feedback"
                    and e.get("target") == sheep["handle"]
                ]
                bridge.checkpoint()
                persisted = Connectome()
                persisted.restore(Resident.load(state).connectome_state)
                probability = persisted.motor_experience.probability(key)
                matched = json.loads((OUTPUT / "neural-impulses.json").read_text())[
                    "arms"
                ]["aversion"]["doses"]["0.85"]["trace"]["0.8"]
                choices = []
                for circuit in (fresh, persisted):
                    winner, trace = choose_behavior(
                        matched,
                        matched["choice"],
                        [sheep],
                        experience=circuit.motor_experience,
                        held=held,
                    )
                    choices.append(
                        dict(
                            choice=trace["options"][trace["chosen"]]["act"],
                            scores=trace["options"],
                        )
                    )
                ok = (
                    bool(events)
                    and all(e["outcome"] == "no_change" for e in events)
                    and before["target_health"] == after["target_health"]
                    and probability < initial
                    and probability
                    == bridge.connectome.motor_experience.probability(key)
                    and fresh.motor_experience.probability(key) == 0.5
                    and choices[1]["scores"][1]["score"]
                    < choices[0]["scores"][1]["score"]
                )
                if not ok:
                    issues.append("native learning or persistence")
                record(
                    dict(
                        target="sheep",
                        held=held,
                        health_before=before["target_health"],
                        health_after=after["target_health"],
                        feedback=events,
                        naive=initial,
                        after_restart=probability,
                        independent=fresh.motor_experience.probability(key),
                        matched_decisions=choices,
                        pass_check=ok,
                    )
                )
                setup("opportunity clear")
            if section == "grounded":
                start = hidden_offer(12)
                check(
                    "Can you see the food I am pointing at?",
                    "offered",
                    "seen",
                    lambda world: world["slices"] == start,
                )
                check(
                    "I am offering a slice! take one",
                    "offered",
                    "ate",
                    lambda world: (
                        world["slices"] == start + 1 and "bites=0" in world["decoy"]
                    ),
                )
                check(
                    "Did you already have yours?",
                    "aside",
                    None,
                    lambda world: world["slices"] == start + 1,
                    lambda event: event["body_evidence"].get("witnessed") is True,
                )
            if section == "offer":
                initial_slices = hidden_offer(20)
                check(
                    "here",
                    "offered",
                    "seen",
                    lambda p: "bites=0" in p["cake"] and "bites=0" in p["decoy"],
                )
                check(
                    "you see?",
                    "aside",
                    "seen",
                    lambda p: "bites=0" in p["cake"] and "bites=0" in p["decoy"],
                )
                check(
                    "I am offering a slice! take one",
                    "aside",
                    "ate",
                    lambda p: (
                        p["slices"] == initial_slices + 1
                        and "bites=1" in p["cake"]
                        and "bites=0" in p["decoy"]
                    ),
                )
                for line in ("lets eat it", "yea hmm its delicious you take one too"):
                    check(
                        line,
                        "aside",
                        None,
                        lambda p: (
                            p["slices"] == initial_slices + 1
                            and "bites=1" in p["cake"]
                            and "bites=0" in p["decoy"]
                        ),
                    )
                check(
                    "sure go ahead",
                    "aside",
                    None,
                    lambda p: p["slices"] == initial_slices + 1,
                    lambda e: (
                        e["decision"] == "consent" and e["body_evidence"]["witnessed"]
                    ),
                )
                check(
                    "Did you actually take a bite?",
                    "aside",
                    None,
                    lambda p: p["slices"] == initial_slices + 1,
                    lambda e: (
                        e["decision"] == "recall" and e["body_evidence"]["witnessed"]
                    ),
                )
                setup()
                setup("satiety 12")
                check(
                    "Get the bread into your hand",
                    "aside",
                    "done",
                    lambda p: p["action"]["held"] == "bread",
                )
                before = probe()
                check(
                    "Would you mind polishing off that loaf in your hand?",
                    "aside",
                    "done",
                    lambda p: (
                        p["bread_used"] == before["bread_used"] + 1
                        and p["slices"] == before["slices"]
                        and "bites=0" in p["cake"]
                    ),
                )
                for line in (
                    "Can I eat the cake?",
                    "Don't take a bite",
                    "Imagine eating the cake",
                ):
                    check(
                        line,
                        "offered",
                        None,
                        lambda p: (
                            p["slices"] == before["slices"] and "bites=0" in p["cake"]
                        ),
                    )
            if section == "transfer":
                if not model:
                    raise ValueError("Choose the second resident with --model")
                initial = probe()
                check(
                    "Please enjoy a mouthful of the cake.",
                    "offered",
                    "ate",
                    lambda p: (
                        p["slices"] == initial["slices"] + 1 and "bites=1" in p["cake"]
                    ),
                )
                check(
                    "Did you finish any of it?",
                    "aside",
                    None,
                    lambda p: p["slices"] == initial["slices"] + 1,
                    lambda e: (
                        e["decision"] == "recall" and e["body_evidence"]["witnessed"]
                    ),
                )
                check(
                    "That wallpaper is beautiful.",
                    "aside",
                    None,
                    lambda p: p["slices"] == initial["slices"] + 1,
                    lambda e: (
                        e["decision"] == "chat"
                        and e.get("speech_source") == "checkpoint"
                        and bool(e["text"])
                    ),
                )
            if section in ("table", "all"):
                check("Are you hungry?", "food", None)
                check(
                    "There is a cake on table",
                    "food",
                    "seen",
                    lambda p: "bites=0" in p["cake"],
                )
                check(
                    "You can eat that", "food", "ate", lambda p: "bites=1" in p["cake"]
                )
                check("You see it?", "food", "seen", lambda p: "bites=1" in p["cake"])
                setup("satiety 20")
                check(
                    "It's in front of you! Just take a bite",
                    "food",
                    "ate",
                    lambda p: p["food"] == 20 and "bites=2" in p["cake"],
                )
                check(
                    "Take another bite of cake",
                    "food",
                    "full",
                    lambda p: "bites=2" in p["cake"],
                )
                setup("occlude")
                check(
                    "Can you see the cake?",
                    "food",
                    "unseen",
                    lambda p: "bites=2" in p["cake"],
                )
                check(
                    "Eat the cake", "food", "unseen", lambda p: "bites=2" in p["cake"]
                )
                setup("clear")
                setup("last")
                setup("satiety 12")
                check(
                    "Take a bite of cake",
                    "food",
                    "ate",
                    lambda p: p["cake"] == "minecraft:air",
                )
                check(
                    "Eat the cake",
                    "food",
                    "gone"
                    if controller.minecraft.food_focus.get("TableGuest", {}).get(
                        "position"
                    )
                    else "unseen",
                    lambda p: p["cake"] == "minecraft:air",
                )
                setup("distant")
                check(
                    "Have a slice of cake",
                    "food",
                    "ate",
                    lambda p: "bites=1" in p["cake"],
                )
            if section in ("hands", "all"):
                setup()
                for line, aim, state, predicate in [
                    ("Show me your inventory", "food", "done", None),
                    (
                        "Mine the dirt",
                        "mine",
                        "done",
                        lambda p: p["mine"] == "minecraft:air",
                    ),
                    (
                        "Place cobblestone here",
                        "place",
                        "done",
                        lambda p: p["placed"] == "minecraft:cobblestone",
                    ),
                    (
                        "Toggle the lever",
                        "lever",
                        "done",
                        lambda p: "powered=true" in p["lever"],
                    ),
                    (
                        "Open the chest",
                        "chest",
                        "done",
                        lambda p: p["action"]["menu"] == "CHEST",
                    ),
                    ("Take an apple from the chest", "chest", "done", None),
                    ("Store apples in the chest", "chest", "done", None),
                    ("Close the menu", "chest", "done", None),
                    ("Craft oak planks", "food", "done", None),
                    (
                        "Hold bread",
                        "food",
                        "done",
                        lambda p: p["action"]["held"] == "bread",
                    ),
                    ("Eat the food in your hand", "food", "done", None),
                    (
                        "Switch to slot 1",
                        "food",
                        "done",
                        lambda p: p["action"]["hotbar"] == 1,
                    ),
                    ("Jump", "food", "done", None),
                    ("Crouch", "food", "done", lambda p: p["action"]["sneaking"]),
                    ("Stand up", "food", "done", lambda p: not p["action"]["sneaking"]),
                    ("Drop cobblestone", "food", "done", None),
                    ("Swap hands", "food", "done", None),
                    ("Swing your arm", "food", "done", None),
                    ("Turn left", "food", "done", None),
                    ("Step right", "food", "done", None),
                    ("Sprint forward", "food", "done", None),
                    ("Swim forward", "food", "no_water", None),
                    ("Hold a diamond", "food", "no_item", None),
                ]:
                    check(line, aim, state, predicate)
                setup()
                check(
                    "Put on leather boots",
                    "food",
                    "done",
                    lambda p: p["boots"] == "LEATHER_BOOTS",
                )
                console("time set midnight")
                time.sleep(0.4)
                check("Go to bed", "bed", "done", lambda p: p["asleep"])
                check("Wake up", "food", "done", lambda p: not p["asleep"])
                setup()
                setup("sheep")
                check("Shear the sheep", "sheep", "done")
                check("Hit the sheep", "sheep", "done")
                setup("pool")
                check("Swim forward", "food", "done")
            if section in ("hall", "all"):
                setup("hall")
                line = "Walk into the hall"
                console("cardinal fixture say food " + line)
                route = []
                end = time.monotonic() + 65
                while time.monotonic() < end:
                    current = snapshot()
                    f = current["frame"]
                    nav = f.get("navigation", {})
                    if nav.get("goal") == "estate:hall" and (
                        not route or route[-1]["tick"] != f["tick"]
                    ):
                        route.append(
                            dict(
                                tick=f["tick"],
                                at=f["position"],
                                nav=nav,
                                feet=f["legs"]["footfalls"],
                                motor=current["motor"],
                            )
                        )
                        if nav["state"] == "arrived":
                            break
                    time.sleep(0.10)
                passed = bool(
                    route
                    and route[-1]["nav"]["state"] == "arrived"
                    and route[-1]["at"][1] - route[0]["at"][1] >= 6.5
                    and route[-1]["feet"] - route[0]["feet"] > 8
                )
                if not passed:
                    issues.append(line)
                (lab / "estate-walk-trace.json").write_text(json.dumps(route, indent=2))
                record(
                    dict(
                        prompt=line, pass_check=passed, first=route[:1], last=route[-1:]
                    )
                )
        finally:
            console("stop")
            proc.wait(timeout=50)
            controller.shutdown()
            if guest_fixture is not None:
                guest_fixture.unlink(missing_ok=True)
    if issues:
        raise SystemExit("Failed: " + ", ".join(issues))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "section",
        choices=(
            "sequence",
            "play-session",
            "roleplay-chat",
            "fieldwork",
            "everyday",
            "item-controls",
            "item-knowledge",
            "travel",
            "hydration",
            "adult-scenes",
            "preference-dialogue",
            "scene-body",
            "conversation",
            "introspection",
            "blind-dialogue",
            "initiative",
            "initiative-presence",
            "initiative-priority",
            "placement-receipt",
            "offer",
            "grounded",
            "transfer",
            "table",
            "hands",
            "hall",
            "all",
            "impulse",
            "learning",
            "perspective",
            "approach-object",
            "spatial-reach",
            "remember-away",
            "food-imagination",
            "eye-scan",
            "visual-language",
            "intimate-imagery",
        ),
    )
    parser.add_argument("--model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8083/v1")
    parser.add_argument("--trial-name")
    parser.add_argument(
        "--initial-food",
        type=int,
        help="Initial hunger-bar level for the two table scenarios.",
    )
    parser.add_argument(
        "--dialogue-file",
        help="Frozen blind-dialogue suite JSON with case IDs, roles, prompts and criteria.",
    )
    parser.add_argument(
        "--case",
        action="append",
        help="Case ID from the frozen suite or a preference-dialogue group, repeatable.",
    )
    parser.add_argument(
        "--plan-subject",
        action="append",
        help="Subject of an addressed question to replay on private Paper, repeatable.",
    )
    parser.add_argument(
        "--held-thought",
        help="Apply a controller thought and wait for its brain and image feedback before replaying a plan.",
    )
    parser.add_argument(
        "--private-provider-timeout",
        type=int,
        help="Private native provider read timeout in seconds; keeps the background queue and production model request.",
    )
    parser.add_argument(
        "--dialogue-only",
        action="store_true",
        help="Run a private dialogue recovery without repeating the separate block-placement test.",
    )
    parser.add_argument(
        "--unexecuted-control",
        action="store_true",
        help="Check that a question about an uneaten cake is verified against the real private-world block.",
    )
    parser.add_argument(
        "--replay-unexecuted-claim",
        action="store_true",
        help="Challenge the real Paper action guard with a deliberately false supplied draft followed by an accurate one, independent of model generation.",
    )
    args = parser.parse_args()
    run(
        args.section,
        args.model,
        args.base_url,
        args.trial_name,
        args.initial_food,
        args.dialogue_file,
        args.case,
        args.private_provider_timeout,
        args.dialogue_only,
        args.unexecuted_control,
        args.replay_unexecuted_claim,
        args.plan_subject,
        args.held_thought,
    )
