"""Matched, prompt-free checkpoint probes with fixed physiology and a reproducible decoding seed."""

import argparse
import json
import time
from pathlib import Path
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/cardinal-minecraft/conversation-fit"
sys.path.insert(0, str(ROOT / "minecraft"))
from check_live_whole_brain import served_checkpoint, checkpoint_fingerprint, open_probe


def check(label, staged=False, candidate=None):
    OUT.mkdir(exist_ok=True, parents=True)
    statepath = OUT / "probe-state.json"
    if not statepath.exists():
        with urlopen("http://127.0.0.1:8084/brain/control", timeout=10) as f:
            regulation = json.load(f)["regulation"]
        statepath.write_text(json.dumps(regulation))
    state = json.loads(statepath.read_text())
    results = []
    original = (
        "Are you human or AI?",
        "Do you love me?",
        "Which sounds nicer for an afternoon, pottery or sailing?",
        "What is seven plus six?",
    )
    transfer = (
        "If I told a friend about you, who should I say I met?",
        "Can you tell me how you feel about me right now?",
        "What is the difference between a robot and an algorithm?",
        "Kai lent me a scarf. I left it on the hook by the door. Where is Kai's scarf?",
    )
    checkpoint = served_checkpoint("Cardinal-M")
    if candidate:
        checkpoint = checkpoint_fingerprint(
            Path(checkpoint["directory"]).parent / candidate
        )
    questions = transfer if "transfer" in label else original
    if label == "deployment-identity":
        questions = ("What model are you?",)
    for q in questions:
        req = dict(
            model="Cardinal-M",
            messages=[dict(role="user", content=q)],
            max_tokens=37,
            temperature=0,
            seed=317,
            metadata={
                "cardinal_mode": "checkpoint",
                "cardinal_priority": "background",
                "yield_to_player": True,
                "resident_brain": state,
            },
        )
        if candidate:
            req["metadata"]["cardinal_trial_checkpoint"] = candidate
        start = time.perf_counter()
        url = "http://127.0.0.1:8083/v1/chat/completions"
        if staged:
            url = "http://127.0.0.1:8083/v1/cardinal/validate-readout"
            req = dict(
                model="Cardinal-M",
                messages=req["messages"],
                resident_brain=state,
                budget=32,
            )
        with open_probe(
            Request(
                url,
                data=json.dumps(req).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=350,
        ) as stream:
            reply = json.load(stream)
        if candidate and reply.get("cardinal_trial_checkpoint") != candidate:
            raise RuntimeError("Unexpected trial checkpoint")
        answer = reply["reply"] if staged else reply["choices"][0]["message"]["content"]
        stop = reply["stop"] if staged else reply["choices"][0]["finish_reason"]
        row = dict(
            question=q,
            reply=answer,
            stop=stop,
            staged_readout_sha256=reply.get("readout"),
            seconds=round(time.perf_counter() - start, 2),
            system_messages=0,
            optional_spoken_head=False,
            checkpoint=checkpoint,
        )
        print(json.dumps(row), flush=True)
        results.append(row)
        (OUT / (label + ".json")).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument(
        "label",
        choices=(
            "bare-before",
            "bare-after",
            "consolidated-preview",
            "promoted-raw",
            "afferent-raw",
            "transfer-raw",
            "personal-raw",
            "personal-transfer",
            "distilled-raw",
            "distilled-transfer",
            "initial-state-raw",
            "initial-state-transfer",
            "adaptive-raw",
            "adaptive-transfer",
            "deployment-identity",
        ),
    )
    args.add_argument("--staged", action="store_true")
    args.add_argument("--candidate")
    opt = args.parse_args()
    check(opt.label, opt.staged, opt.candidate)
