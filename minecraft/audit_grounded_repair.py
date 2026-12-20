"""Regenerate game speech from measured Paper states using the resident's normal retry path."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardinal_dialogue import free_speech, speech_context
from cardinal_food import verified_bite, verified_item
from cardinal_regulation import regulating
from cardinal_world import Resident, cardinal_stream
from embodied_actions import supported_reply
from embodied_evidence import grounded_redraft


def replay(source, output, dialogue_first):
    records = json.loads(source.read_text(encoding="utf8"))["tests"]
    brain_trials = json.loads(
        (
            ROOT
            / "artifacts/cardinal-world/connectomes/speech-transfer-cardinal-m.json"
        ).read_text(encoding="utf8")
    )
    baseline = next(
        t["regulation"] for t in brain_trials if t["perturbation"] == "quiet"
    )
    frame = {"body_type": "player", "neuro": {"regulation": baseline}}
    resident = Resident()
    results = []
    for status in ("unseen", "seen", "ate"):
        evidence = None
        for record in records:
            evidence = next(
                (
                    w["evidence"]
                    for w in record.get("withheld", [])
                    if w.get("evidence", {}).get("result") == status
                ),
                None,
            )
            if evidence:
                break
            actual = record.get("actual", {})
            if status == "ate" and verified_bite(actual):
                block = (
                    str(record["world"].get("cake", ""))
                    .split("[", 1)[0]
                    .removeprefix("minecraft:")
                )
                evidence = dict(
                    operation="eat",
                    item=actual.get("name") or block or "food",
                    result="ate",
                    consumed=True,
                )
                break
        if not evidence:
            raise ValueError(f"No measured {status} observation in {source}")
        receipt = record.get("actual") or {}
        proof = receipt if verified_bite(receipt) or verified_item(receipt) else None
        question = record["prompt"]
        _, control = speech_context(
            resident, frame, question, "TableGuest", lambda _: 0, evidence=evidence
        )
        control["seed"] = (control["seed"] + 7919) % (2**32)
        drafts = []
        with regulating(frame):
            for attempt in range(2):
                dialogue = dialogue_first or attempt == 1
                prompt = grounded_redraft(
                    "Cardinal", "TableGuest", question, evidence, dialogue=dialogue
                )
                words = "".join(free_speech(cardinal_stream, prompt, 64, control))
                accepted = supported_reply(words, proof, evidence=evidence)
                drafts.append(
                    dict(
                        words=words,
                        accepted=accepted,
                        seed=control["seed"],
                        dialogue=dialogue,
                    )
                )
                if accepted:
                    break
                control = {
                    **control,
                    "seed": (control["seed"] + 7919) % (2**32),
                    "recent": [words],
                }
        results.append(
            dict(
                question=question,
                status=status,
                evidence=evidence,
                recorded_receipt=receipt,
                world=record["world"],
                drafts=drafts,
            )
        )
        report = dict(
            model="Cardinal-M",
            method="replay of recorded game measurements with fixed quiet numerical state",
            source=source.name,
            source_regulation_sha256=hashlib.sha256(
                json.dumps(baseline, sort_keys=True).encode()
            ).hexdigest(),
            cases=results,
        )
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(status, drafts[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT
        / "artifacts/cardinal-minecraft/player-trial/abilities-learned-grounding.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/embodied-action-policy/grounded-redraft.json",
    )
    parser.add_argument(
        "--dialogue-first",
        action="store_true",
        help="Measure scene-to-dialogue generation from the first retry.",
    )
    args = parser.parse_args()
    replay(args.source, args.output, args.dialogue_first)
