"""Replay real game turns privately with only the speech acknowledged before each turn."""

import argparse
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from cardinal_chat_delivery import ChatDelivery
from cardinal_dialogue import free_speech
from cardinal_regulation import regulating
from cardinal_spoken_memory import evidence_for, heard_record
from cardinal_world import Resident, cardinal_stream, expect_player


def run(state, events):
    resident = Resident.load(state)
    delivery = ChatDelivery(state.with_suffix(".chat.sqlite3"))
    with urlopen("http://127.0.0.1:8084/state", timeout=5) as reply:
        frame = json.load(reply)["minecraft"]["frame"]
    results = []
    for event in events:
        with delivery.connection() as db:
            session, who, recipient, channel, question, seq = db.execute(
                "SELECT session,speaker,recipient,channel,question,seq FROM turn WHERE event=? AND status='delivered'",
                (event,),
            ).fetchone()
        rows = delivery.heard_statements(
            session, recipient, who, channel, before_seq=seq
        )
        evidence = evidence_for(question, heard_record(resident, rows))
        if not evidence:
            raise ValueError("No witnessed statement matched " + event)
        controls = dict(
            heard_speech=evidence,
            resident_name=frame.get("body") or "Cardinal",
            seed=seq,
            trace_recall=True,
            recent=[],
            allow_repeat=True,
            player_body=True,
        )
        expect_player()
        start = time.perf_counter()
        with regulating(frame):
            words = "".join(
                free_speech(
                    cardinal_stream, [dict(role="user", content=question)], 40, controls
                )
            )
        results.append(
            dict(
                question=question,
                event=event,
                answer=words,
                evidence=evidence,
                mode=controls.get("recall_rendering"),
                drafts=controls.get("recall_candidates"),
                seconds=round(time.perf_counter() - start, 3),
            )
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", action="append", required=True)
    parser.add_argument(
        "--state", type=Path, default=ROOT / "artifacts/cardinal-world/resident.pt"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.state, args.event)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    for result in report:
        print(
            json.dumps([result["question"], result["answer"], result["seconds"]]),
            flush=True,
        )
