"""Observe a private Paper player and independently match unsolicited and requested speech deliveries."""

from contextlib import ExitStack
import hashlib
import re
import subprocess
import threading
import time
from unittest.mock import patch
from zipfile import ZipFile


GUEST = "MotorGuest"
FOLLOWUP = "I heard you. What do you like most about this room?"
PRIORITY_QUESTION = "What is two plus three?"


def prepare_fixture(lab):
    from local_server import LAB, RELEASE, SOURCE, STAGE, jdk

    if lab.resolve() != (LAB / "player-trial").resolve():
        raise ValueError("The test visitor belongs only to the private Paper fixture")
    classes = lab / "initiative-fixture-classes"
    classes.mkdir(exist_ok=True)
    source = SOURCE / "fixtures/InitiativeGuest.java"
    subprocess.run(
        [
            str(jdk() / "javac.exe"),
            "-proc:none",
            "--release",
            str(RELEASE["java"]),
            "-cp",
            str(STAGE / "lib/*"),
            "-d",
            str(classes),
            str(source),
        ],
        check=True,
    )
    target = lab / "plugins/InitiativeGuest.jar"
    with ZipFile(target, "w") as jar:
        jar.writestr(
            "plugin.yml",
            "name: InitiativeGuest\nversion: '1'\nmain: local.cardinal.fixture.InitiativeGuest\n"
            "api-version: '26.3'\ndepend: [CardinalBridge]\ncommands:\n  trialguestsay:\n    description: Private test input\n"
            "  trialguestnear:\n    description: Set the private visitor test distance\n"
            "  trialguestfar:\n    description: Set the private visitor beyond whisper range\n"
            "  trialguestchat:\n    description: Dispatch a private Paper chat event\n",
        )
        for compiled in classes.rglob("*.class"):
            jar.write(compiled, compiled.relative_to(classes))
    return target


def wait_for(probe, seconds, description):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = probe()
        if value:
            return value
        time.sleep(0.1)
    raise TimeoutError(description)


def read_log(path, offset):
    with path.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read()
        try:
            return raw.decode("utf8").replace("\r\n", "\n")
        except UnicodeDecodeError:
            # The Windows Java console uses its system code page. The persistent
            # Paper log is UTF-8. Both report the same in-game Unicode string.
            import locale

            return raw.decode(locale.getencoding(), errors="replace").replace(
                "\r\n", "\n"
            )


def delivery(log, event, command, ack, expected_accepts):
    words = event.get("text") or ""
    turn = event.get("turn_id")
    seq = command.get("seq", 0)
    accepted = re.findall(r"\[CardinalBridge\] Chat accepted id=([\w-]+)", log)
    marker = r"\[CardinalBridge\] Cardinal spoke: " + re.escape(words) + r"(?=\n)"
    matched = re.findall(
        marker
        + r"[\r\n> \t]+\[[^\]\r\n]+\]: \[CardinalBridge\] Chat reply id="
        + re.escape(str(turn))
        + r" seq=(\d+)\b",
        log,
    )
    passes = bool(
        words
        and turn
        and seq
        and command.get("turn") == turn
        and command.get("text") == words
        and re.search(r"\S", words)
        and accepted == expected_accepts
        and matched == [str(seq)]
        and len(re.findall(marker, log)) == 1
        and ack >= seq
    )
    return dict(
        passed=passes,
        accepts=accepted,
        seq=seq,
        matched=matched,
        ack=ack,
        exact_broadcast_count=len(re.findall(marker, log)),
        recipient=command.get("recipient"),
    )


def run_private(section, console, setup, bridge, log_path, timeout):
    started = time.monotonic()
    offset = log_path.stat().st_size
    packets, incoming, visible = {}, [], []
    mutex = threading.Lock()
    original_frame, original_hear = bridge.accept_frame, bridge.hear
    question = PRIORITY_QUESTION if section == "initiative-priority" else FOLLOWUP
    held, release = threading.Event(), threading.Event()
    result = dict(
        section=section,
        visitor=GUEST,
        seeded_history="A single synthetic visit on an earlier day",
        pass_check=False,
        model_generation=section != "initiative-presence",
    )

    def observe_frame(req):
        response = original_frame(req)
        with mutex:
            for command in response.get("commands", []):
                packets[command["seq"]] = dict(command)
            for avatar in req.get("avatars", []):
                if (
                    avatar.get("name") == GUEST
                    and avatar.get("detail") == "clear"
                    and avatar["distance"] <= 10
                    and not visible
                ):
                    visible.append(
                        dict(
                            id=avatar["id"],
                            name=GUEST,
                            distance=round(avatar["distance"], 2),
                            tick=req["tick"],
                            seconds=round(time.monotonic() - started, 2),
                        )
                    )
        return response

    def observe_hear(req):
        with mutex:
            incoming.append(
                {k: req.get(k) for k in ("speaker", "event_id", "recipient", "text")}
            )
        return original_hear(req)

    def match(kind, text=None):
        return next(
            (
                e
                for e in bridge.snapshot()["events"]
                if e.get("kind") == kind and (text is None or e.get("question") == text)
            ),
            None,
        )

    def proof(event, start_offset, accepted):
        with mutex:
            cmd = next(
                (c for c in packets.values() if c.get("turn") == event.get("turn_id")),
                {},
            )
        return delivery(
            read_log(log_path, start_offset), event, cmd, bridge.last_ack, accepted
        )

    def received_question():
        with mutex:
            return next((row for row in incoming if row["text"] == question), None)

    with ExitStack() as scope:
        scope.enter_context(patch.object(bridge, "accept_frame", observe_frame))
        scope.enter_context(patch.object(bridge, "hear", observe_hear))
        if section == "initiative-presence":
            scope.enter_context(patch.object(bridge, "stream", None))
            scope.enter_context(
                patch.object(
                    bridge,
                    "generate",
                    lambda *_: "The private fixture heard your question.",
                )
            )
            bridge.next_plan = float("inf")
        if section == "initiative-priority":

            def held_initiative(*args, **kwargs):
                held.set()
                release.wait(timeout + 30)
                return "Have you seen the reflection in the glass?"

            # This background-only test double never requests the model. The interrupting visitor's reply is native.
            scope.enter_context(
                patch("cardinal_minecraft.initiate_conversation", held_initiative)
            )
            result["held_background_draft"] = (
                "Supplied fixture draft to be discarded after player interruption"
            )
        try:
            setup("opportunity player")
            visitor = wait_for(
                lambda: visible[0] if visible else None,
                15,
                "Paper did not show the guest",
            )
            result["first_visible"] = visitor
            if section == "initiative-priority":
                if not held.wait(60):
                    raise TimeoutError(
                        "No background initiative reached the concurrency barrier"
                    )
                result["considering_before_player"] = bridge.snapshot()["initiative"]
            if section == "initiative":
                opening = wait_for(
                    lambda: match("initiative"),
                    timeout,
                    "No resident initiative became public",
                )
                result["opening"] = opening
                wait_for(
                    lambda: proof(opening, offset, [])["passed"],
                    12,
                    "Unsolicited Paper broadcast missing",
                )
                result["opening_delivery"] = proof(opening, offset, [])
                result["opening_after_seconds"] = round(time.monotonic() - started, 2)
                with mutex:
                    result["incoming_before_opening"] = list(incoming)
                if incoming or result["opening_delivery"]["recipient"] != visitor["id"]:
                    raise ValueError(
                        "Initiative was not spontaneous and addressed to the observed visitor"
                    )
            reply_offset = log_path.stat().st_size
            console("trialguestsay " + question)
            heard = wait_for(
                received_question,
                12,
                "Active guest did not submit the ordinary Paper player command",
            )
            result["guest_followup"] = heard
            if heard["speaker"] != GUEST or heard["recipient"] != visitor["id"]:
                raise ValueError(
                    "The observed guest and actual ordinary chat sender differ"
                )
            reply = wait_for(
                lambda: match("chat", question),
                timeout,
                "No reply to the player's ordinary turn",
            )
            result["reply"] = reply
            accepts = [heard["event_id"]]
            wait_for(
                lambda: proof(reply, reply_offset, accepts)["passed"],
                12,
                "Requested Paper broadcast missing",
            )
            result["reply_delivery"] = proof(reply, reply_offset, accepts)
            if section == "initiative":
                time.sleep(3)
                log = read_log(log_path, offset)
                result["all_broadcasts"] = log.count(
                    "[CardinalBridge] Cardinal spoke: "
                )
                result["all_accepts"] = re.findall(
                    r"\[CardinalBridge\] Chat accepted id=([\w-]+)", log
                )
                emits = [
                    e
                    for e in bridge.snapshot()["events"]
                    if e.get("kind") == "initiative"
                ]
                from cardinal_world import Resident

                with bridge.lock:
                    resident = Resident.load(bridge.state)
                    opening_receipt = next(
                        (
                            r
                            for r in resident.speech_receipts.values()
                            if r.get("initiative_event") == opening["turn_id"]
                        ),
                        {},
                    )
                result["opening_saved_receipt"] = opening_receipt
                receipts = (opening_receipt, reply.get("speech_receipt", {}))
                result["pass_check"] = bool(
                    len(emits) == 1
                    and result["all_accepts"] == accepts
                    and result["all_broadcasts"] == 2
                    and result["opening_delivery"]["seq"] + 1
                    == result["reply_delivery"]["seq"]
                    and opening["text"].strip().casefold()
                    != reply["text"].strip().casefold()
                    and all(
                        e.get("speech_source") == "checkpoint"
                        and receipt.get("sha256")
                        == hashlib.sha256(e["text"].encode()).hexdigest()
                        for e, receipt in zip((opening, reply), receipts)
                    )
                )
            elif section == "initiative-priority":
                result["reply_delivered_with_background_held"] = (
                    held.is_set() and not release.is_set()
                )
                release.set()
                wait_for(
                    lambda: bridge.initiative_task is None,
                    15,
                    "Interrupted background generation did not finish",
                )
                time.sleep(2)
                result["after_interruption"] = bridge.snapshot()["initiative"]
                result["broadcast_total"] = read_log(log_path, offset).count(
                    "[CardinalBridge] Cardinal spoke: "
                )
                result["pass_check"] = bool(
                    result["reply_delivered_with_background_held"]
                    and result["broadcast_total"] == 1
                    and not match("initiative")
                    and result["after_interruption"].get("state") == "interrupted"
                    and reply.get("speech_source") == "checkpoint"
                )
            else:
                result["pass_check"] = (
                    section == "initiative-presence"
                    and result["reply_delivery"]["passed"]
                )
        except (TimeoutError, ValueError) as error:
            result["error"] = str(error)
        finally:
            release.set()
            with mutex:
                result["observed_incoming"] = list(incoming)
                result["outgoing_commands"] = list(packets.values())
            result["final_events"] = bridge.snapshot()["events"][-8:]
            result["elapsed_seconds"] = round(time.monotonic() - started, 2)
            setup("opportunity clear")
    return result
