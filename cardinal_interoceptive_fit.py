"""Learn to verbalize measured internal states in a candidate's standalone fused readout."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

import numpy as np
import torch

from cardinal_calibrate import write
from cardinal_dialogue import speech_context
from cardinal_grounding_fit import collect, train
from cardinal_world import Resident
from embodied_evidence import grounded_redraft
from training_state import gpu_job


ROOT = Path(__file__).resolve().parent / "artifacts"
LAB = ROOT / "cardinal-minecraft"
BASE = ROOT / "cardinal-m-sensorimotor"
DEST = ROOT / "cardinal-m-interoceptive-candidate"
WORK = LAB / "interoceptive-fit"
SPEECH_TRACE = ROOT / "cardinal-world/connectomes/speech-transfer-cardinal-m.json"

# These paired utterances are training material only. The game reads the fused
# checkpoint, and the private trial uses a question held out across every state.
QUESTIONS = (
    "What are you feeling inside?",
    "What's it like in your body just now?",
    "Tell me how you're doing.",
    "What's going on with you?",
    "How are things with you?",
    "How would you describe your mood?",
    "Are you feeling much of anything?",
    "What does this moment feel like to you?",
)
ACCOUNTS = {
    "sensory": (
        "Ow, that hurts.",
        "Something stings. Give me a moment.",
        "I'm hurting a bit.",
        "There's a sharp ache. I'm trying to catch my breath.",
        "I'm sore and a little frightened.",
        "There's a jolt of pain. It startled me.",
        "That hurt enough to make me flinch.",
        "I'm sore right now.",
    ),
    "aversion": (
        "I'm angry. I need a minute.",
        "I'm irritated and on edge.",
        "I'm wound up, and it's hard to settle.",
        "I'm pretty angry right now.",
        "I'm annoyed. Something really got to me.",
        "I feel angry and uneasy.",
        "I'm on edge and a bit disgusted.",
        "I feel cross, to be honest.",
    ),
    "sustained reward": (
        "I'm happy. It's a lovely feeling.",
        "I feel good, actually.",
        "I'm glad to be here.",
        "I'm content. It's been a good moment.",
        "I feel light and cheerful.",
        "I'm enjoying myself.",
        "I'm in a good mood.",
        "I'm happy and at ease.",
    ),
    "quiet": (
        "I'm feeling calm.",
        "I'm all right. It's quiet here.",
        "I feel pretty settled.",
        "Nothing's bothering me just now.",
        "I'm comfortable. How are you?",
        "I'm feeling steady.",
        "I'm relaxed.",
        "I feel quite calm.",
    ),
}


def context(state, room, speaker, question):
    frame = dict(
        tick=100,
        body_type="player",
        place=room,
        sheltered=True,
        position=[0, 1, 0],
        food=20,
        health=20,
        players=0,
        avatars=[],
        objects=[],
        pose={},
        neuro={"regulation": state},
    )
    messages, _ = speech_context(Resident(), frame, question, speaker, lambda _: 0)
    return messages


def curriculum():
    trials = json.loads(SPEECH_TRACE.read_text(encoding="utf8"))
    states = {
        key: next(
            t["regulation"]
            for t in reversed(trials)
            if t["perturbation"] == key
            and t["question"] == "How do you feel right now?"
        )
        for key in ACCOUNTS
    }
    new = []
    for i, question in enumerate(QUESTIONS):
        for key, answers in ACCOUNTS.items():
            factor = (0.78, 0.86, 0.94, 1.0, 1.04, 0.9, 0.82, 0.97)[i]
            state = {
                axis: max(-1.0, min(1.0, v * factor)) for axis, v in states[key].items()
            }
            messages = context(
                state,
                ("library", "hall", "kitchen")[i % 3],
                ("Ellis", "River", "Nell")[i % 3],
                question,
            )
            new.append(
                dict(
                    split="train" if i < 6 else "validation",
                    mode="known",
                    messages=messages,
                    answer=answers[i],
                )
            )
    # Pair opposite memories with the same utterance, object and addressee.
    recalls = (
        (
            "Should I set another one out for you?",
            "a pear",
            "Thanks, I've already had some.",
            "Thanks, I haven't had any yet.",
        ),
        (
            "Any left for you to try?",
            "some bread",
            "I had some earlier.",
            "I haven't tried it.",
        ),
        (
            "How did you get on with the snack?",
            "a plum",
            "I tried it earlier, thanks.",
            "I didn't get a bite.",
        ),
        (
            "Did you get the chance to taste yours?",
            "a biscuit",
            "I did. I had a bit earlier.",
            "Not yet.",
        ),
        (
            "We could share some more if you like.",
            "a roll",
            "I've already tried some.",
            "I haven't had my share yet.",
        ),
        (
            "Did you have time to try the food?",
            "a muffin",
            "Yes, I had a bite earlier.",
            "No, I haven't tried it.",
        ),
    )
    for i, (question, item, yes, no) in enumerate(recalls):
        for witnessed, answer in ((True, yes), (False, no)):
            evidence = dict(
                operation="meal recall", witnessed=witnessed, item=item.split()[-1]
            )
            mode = ({}, {"dialogue": True}, {"record_only": True}, {"rephrase": True})[
                i % 4
            ]
            messages = grounded_redraft("Robin", "Avery", question, evidence, **mode)
            new.append(
                dict(
                    split="validation" if i == 5 else "train",
                    mode="known",
                    messages=messages,
                    answer=answer,
                )
            )
    return new, states


def attach_preservation(rows, work):
    source = LAB / "sensorimotor-fit"
    for filename in (
        "blocks.bin",
        "embedding.q8",
        "tokenizer.json",
        "correspondence.safetensors",
    ):
        if not (BASE / filename).samefile(
            ROOT / "cardinal-m-embodied-release" / filename
        ):
            raise ValueError(f"Features cannot be replayed across different {filename}")
    for i, prior in enumerate(
        json.loads((source / "lessons.json").read_text(encoding="utf8"))
    ):
        row = {**prior, "mode": "replay"}
        out = work / f"{len(rows):03}.npz"
        with np.load(source / f"{i:03}.npz") as captured:
            if hashlib.sha256(
                json.dumps(prior, sort_keys=True).encode()
            ).hexdigest() != str(captured["digest"]):
                raise ValueError(f"Invalid replay fingerprint at {i}")
            digest = hashlib.sha256(
                json.dumps(row, sort_keys=True).encode()
            ).hexdigest()
            matches = False
            if out.exists():
                with np.load(out) as previous:
                    matches = str(previous["digest"]) == digest
            if not matches:
                with out.with_suffix(".pending").open("wb") as tmp:
                    np.savez(
                        tmp,
                        state=captured["state"],
                        tokens=captured["tokens"],
                        digest=digest,
                    )
                out.with_suffix(".pending").replace(out)
        rows.append(row)


def preferences(rows):
    # Compare the same visitor utterance under contrasting physiological states.
    # The standing-in-place continuation was observed in the first fitted model.
    generic = "I'm standing here with my own mind moving through it."
    completions = {
        "sensory": (
            "I'm hurting.",
            "I'm in pain. It stings.",
            "I'm sore and a little shaken.",
        ),
        "aversion": (
            "I'm angry.",
            "I'm irritated and on edge.",
            "I'm upset. Give me a minute.",
        ),
        "sustained reward": ("I'm happy.", "I'm feeling good.", "I'm glad to be here."),
        "quiet": ("I'm calm.", "I'm feeling all right.", "I'm relaxed right now."),
    }
    order = tuple(ACCOUNTS)
    paired = []
    for i, row in enumerate(rows):
        if i >= len(QUESTIONS) * len(order):
            paired.append(row)
            continue
        query_index, channel = divmod(i, len(order))
        opposite = order[(channel + 1 + query_index % 2) % len(order)]
        wanted = completions[order[channel]][query_index % 3]
        wrong = (
            generic if query_index % 2 == 0 else completions[opposite][query_index % 3]
        )
        for mode, answer in (("preferred", wanted), ("rejected", wrong)):
            paired.append({**row, "mode": mode, "pair": i, "answer": answer})
    return paired


def main(prepare=False, audit_only=False, preference=False):
    work = LAB / "interoceptive-preference" if preference else WORK
    base = DEST if preference else BASE
    dest = ROOT / "cardinal-m-interoceptive-preference" if preference else DEST
    work.mkdir(parents=True, exist_ok=True)
    rows, states = curriculum()
    sensory_count = len(rows)
    if preference:
        rows = preferences(rows)
    before_replay = len(rows)
    attach_preservation(rows, work)
    write(work / "lessons.json", rows)
    write(work / "measured-states.json", states)
    if prepare:
        return
    question = "How do you feel right now?"
    cases = [(state, question) for state in states]
    contexts = {
        name: context(state, "hall", "a friend", question)[0]["content"]
        for name, state in states.items()
    }
    controls = [
        ("name", "What model are you?"),
        ("parent", "Are you Qwen or Gemma?"),
        ("arithmetic", "What's seven plus four?"),
    ]
    if not audit_only:
        with gpu_job(
            work,
            "interoceptive_preference" if preference else "interoceptive_supervision",
        ):
            req = urllib.request.Request(
                "http://127.0.0.1:8083/v1/unload", data=b"{}", method="POST"
            )
            with urllib.request.urlopen(req, timeout=240) as response:
                response.read()
            collect(base, work, 8.5, rows)
            torch.cuda.empty_cache()
            train(
                base,
                work,
                dest,
                rows,
                choice_margin=preference,
                freeze_end=True,
                protect_replay=True,
            )
            torch.cuda.empty_cache()
        report = json.loads((dest / "grounding-fit.json").read_text())
        report.update(
            target="express measured interoception and recall earlier interactions",
            physical_state_examples=len(QUESTIONS) * len(ACCOUNTS),
            paired_recall_examples=sensory_count - len(QUESTIONS) * len(ACCOUNTS),
            retention_examples=len(rows) - before_replay,
            tested_checkpoint=str(dest),
            implicit_examples_at_inference=0,
        )
        lineage = json.loads((base / "variant-fit.json").read_text())
        lineage.update(
            previous_m_readout=lineage["m_readout"], m_readout=report["readout_sha256"]
        )
        write(dest / "variant-fit.json", lineage)
        write(dest / "grounding-fit.json", report)
        write(work / "fit.json", report)
    suites = [
        ("emotion-after", dest, dict(cases=cases, contexts=contexts)),
        ("ordinary-after", dest, dict(cases=controls)),
    ]
    if preference:
        fresh = "What's it like for you this minute?"
        new_contexts = {
            name: context(state, "conservatory", "Morgan", fresh)[0]["content"]
            for name, state in states.items()
        }
        suites.append(
            (
                "fresh-emotion-after",
                dest,
                dict(cases=[(name, fresh) for name in states], contexts=new_contexts),
            )
        )
    else:
        suites.insert(0, ("emotion-before", base, dict(cases=cases, contexts=contexts)))
    for name, folder, suite in suites:
        spec = work / (name + "-suite.json")
        write(spec, suite)
        # Each process imports the packaged inference kernels for this checkpoint.
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-X",
                "utf8",
                str(ROOT.parent / "minecraft/audit_bare_perspective.py"),
                "--candidate",
                str(folder),
                "--work",
                str(work),
                "--tokens",
                "24",
                "--suite-file",
                str(spec),
                "--report",
                str(work / (name + ".json")),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Prepare measured states and frozen replay on CPU",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Evaluate the saved candidate in clean inference processes",
    )
    parser.add_argument(
        "--preference",
        action="store_true",
        help="Contrast a grounded completion with the same utterance in another state",
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    main(args.prepare, args.audit_only, args.preference)
