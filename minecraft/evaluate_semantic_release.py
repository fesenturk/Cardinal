"""Replay the frozen private semantic release suite using the shared native decoder."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request

from check_live_whole_brain import checkpoint_fingerprint, open_probe


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/cardinal-minecraft/semantic-release-20261119"
SUITE_HASH = "de9ecc9f056f00810c24389a6769b6bd283b522ce278c910358d5dcc7a39e82b"
SUITES = {
    "primary": (OUT, SUITE_HASH),
    "followup": (
        OUT.with_name("semantic-release-followup-20261119"),
        "69d725015082a7ace3e0caf51a357c4d5c52dcccf117b4fe15eee767fc4684eb",
    ),
    "context": (
        OUT.with_name("semantic-release-context-20261119"),
        "fdaaeddc5b525bc07e1a4d0b5a5a27755d568d3eb4c85d415e7fbfaa5287e581",
    ),
}
BASELINE = "cardinal-m-social-retention"
STATE = ROOT / "artifacts/cardinal-minecraft/conversation-fit/probe-state.json"


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    temp.replace(path)


def evaluate(checkpoint, selected_suite="primary"):
    folder, expected_hash = SUITES[selected_suite]
    suite_path = folder / "suite.json"
    if hashlib.sha256(suite_path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("The frozen suite changed")
    suite = json.loads(suite_path.read_text(encoding="utf8"))
    directory = ROOT / "artifacts" / checkpoint
    if directory.parent != ROOT / "artifacts":
        raise ValueError("Expected a checkpoint directory name")
    fingerprint = checkpoint_fingerprint(directory)
    if fingerprint["default_chat_profile"] != "bare":
        raise ValueError(
            "This suite expects a checkpoint whose native profile has no system message"
        )
    state = json.loads(STATE.read_text(encoding="utf8"))
    settings = dict(
        temperature=0,
        top_p=0.95,
        seed=509,
        budgets=[48, 112] if selected_suite == "primary" else [112],
        system_messages=0,
        answer_rewrites=0,
        brain=state,
        decoding="native greedy, UTF-8 and repeated token-cycle guard",
        release_suite_sha256=expected_hash,
    )
    path = folder / (checkpoint + ".json")
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf8"))
        if report["settings"] != settings or report["checkpoint"] != fingerprint:
            raise ValueError(
                "Checkpoint or settings changed since the first captured answer"
            )
    else:
        report = dict(checkpoint=fingerprint, settings=settings, answers=[])
    done = {row["case"] for row in report["answers"]}
    for case in suite["cases"]:
        if case["id"] in done:
            continue
        messages = [dict(role=role, content=content) for role, content in case["turns"]]
        metadata = dict(
            cardinal_mode="checkpoint",
            cardinal_priority="background",
            yield_to_player=True,
            cardinal_trial_checkpoint=checkpoint,
            resident_brain=state,
        )
        for budget in settings["budgets"]:
            payload = dict(
                model="Cardinal-M",
                messages=messages,
                metadata=metadata,
                stream=False,
                max_tokens=budget,
                temperature=settings["temperature"],
                top_p=settings["top_p"],
                seed=settings["seed"],
            )
            request = Request(
                "http://127.0.0.1:8083/v1/chat/completions",
                json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            start = time.monotonic()
            with open_probe(request, 600) as stream:
                response = json.load(stream)
            if (
                response.get("cardinal_trial_checkpoint") != checkpoint
                or response.get("model") != "Cardinal-M"
            ):
                raise ValueError(
                    "Provider did not attest the requested private checkpoint"
                )
            choice = response["choices"][0]
            if choice["finish_reason"] != "length":
                break
        reply = choice["message"]["content"]
        report["answers"].append(
            dict(
                case=case["id"],
                reply=reply,
                finish=choice["finish_reason"],
                tokens=response["usage"]["completion_tokens"],
                budget=budget,
                seconds=round(time.monotonic() - start, 2),
                sha256=hashlib.sha256(reply.encode()).hexdigest(),
            )
        )
        save(path, report)
        print(
            f"{checkpoint}: {len(report['answers'])}/{len(suite['cases'])}", flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=BASELINE)
    parser.add_argument("--suite", choices=SUITES, default="primary")
    arguments = parser.parse_args()
    evaluate(arguments.checkpoint, arguments.suite)
