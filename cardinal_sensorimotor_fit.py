"""Fit sensory reports into a fused checkpoint with protected first-person and general speech."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import torch

from cardinal_calibrate import write
from cardinal_grounding_fit import collect, train
from embodied_evidence import grounded_redraft
from training_state import gpu_job


ROOT = Path(__file__).resolve().parent / "artifacts"
LAB = ROOT / "cardinal-minecraft"

# Supervised, simulated observations. These examples are only used during
# training. The shared game runtime never imports this module.
LESSONS = {
    "ate": [
        ("Help yourself to the {item}.", "I tried it. Thanks for sharing!"),
        ("Go on, try a little.", "I had some of the {item}. That was good."),
        ("There's enough for both of us.", "Thanks, I took a bite."),
        ("Fancy a mouthful?", "I just had a little. Thank you."),
        ("I brought one for you too.", "I tried the {item}."),
    ],
    "seen": [
        ("Look over by the counter.", "I see the {item} over there."),
        ("Did you spot what I showed you?", "Yes, I can see it now."),
        ("Can you make it out?", "I can see the {item} from here."),
        ("Right next to the lamp.", "Oh, there it is!"),
        ("Is it in view?", "Yes, it's right there."),
    ],
    "unseen": [
        ("Can you spot it?", "I can't see it from here."),
        ("Have a look over there.", "I looked, but I can't see the {item}."),
        ("I'm pointing right at it.", "Where? I can't see it from this side."),
        ("Help yourself if you can find it.", "I can't see the {item} yet."),
        ("Is it visible from your side?", "I can't make it out from here."),
    ],
    "out_of_reach": [
        ("Want a little of this?", "I can't quite reach the {item}."),
        ("Grab some for yourself.", "I tried, but it's too far away."),
        ("Help yourself to some.", "It's just out of my reach."),
        ("Could you get it from there?", "I couldn't reach it from here."),
        ("I put it within reach, I think.", "I can't quite get to it."),
    ],
    "hold": [
        ("Pick out the {item}.", "I've got the {item} in my hand."),
        ("Would you hold that for me?", "I'm holding it now."),
        ("Can you pick up my {item}?", "I've got it."),
        ("We need that {item}.", "Here, I'm holding the {item}."),
        ("Did you get hold of it?", "Yes, it's in my hand."),
    ],
    "eatheld": [
        ("Finish the food you brought.", "I finished my {item}."),
        ("Have what you're holding.", "I ate the {item} I was holding."),
        ("Go ahead and finish it.", "I've eaten it. Thanks."),
        ("That's yours to eat.", "I've just finished my {item}."),
        ("How did you get on with your snack?", "I finished it."),
    ],
    "recall": [
        ("Go ahead, have some.", "Thanks, I've already had a little."),
        ("Did you have any earlier?", "Yes, I took a bite earlier."),
        ("Was there enough for you?", "Yes, I've had some of the {item}."),
        ("You can have a helping too.", "I already tried it, thank you."),
        ("Did you end up trying it?", "I did, I had a bit earlier."),
    ],
    "cancel": [
        ("Leave it until later, please.", "All right, I'll leave it there."),
        ("Actually, could you stop?", "Okay, I'll leave it alone."),
        ("Let's save it for tomorrow.", "Sure, I'll leave it for tomorrow."),
        ("Wait, I've changed my mind.", "Okay, I'll wait."),
        ("Would you leave that alone?", "Of course, I'll leave it."),
    ],
}


def observation(event, item):
    if event in ("hold", "eatheld"):
        record = dict(
            action=event,
            result=dict(state="done", verb=event, detail=item),
            confirmed=True,
        )
        if event == "eatheld":
            record["consumed"] = True
        return record
    if event == "recall":
        return dict(operation="meal recall", witnessed=True, item=item)
    if event == "cancel":
        return dict(operation="cancel", status="cancel")
    return dict(
        operation="look" if event in ("seen", "unseen") else "eat",
        result=event,
        item=item,
        consumed=event == "ate",
    )


def lessons():
    result = []
    objects = ("plum", "pear", "biscuit", "apple", "sandwich", "peach")
    for kind, prompts in LESSONS.items():
        for index, (question, answer) in enumerate(prompts):
            for variation in range(2):
                item = (
                    objects[(index + 2 * variation) % len(objects)]
                    if index < 4
                    else "muffin"
                )
                name = ("Ellis", "Robin")[variation]
                speaker = ("Harper", "Devon")[variation]
                options = (
                    {},
                    {"dialogue": True},
                    {"record_only": True},
                    {"rephrase": True},
                )
                messages = grounded_redraft(
                    name,
                    speaker,
                    question.format(item=item),
                    observation(kind, item),
                    **options[(index + 2 * variation) % len(options)],
                )
                result.append(
                    dict(
                        split="train" if index < 4 else "validation",
                        mode="known",
                        messages=messages,
                        answer=answer.format(item=item),
                    )
                )
    return result


def attach_replay(work, base, rows):
    previous = LAB / "embodied-weight-fit-v3"
    scene = LAB / "voice-fit"
    reference = ROOT / "cardinal-m-resident"
    for file in (
        "blocks.bin",
        "embedding.q8",
        "readout-energy.safetensors",
        "correspondence.safetensors",
        "tokenizer.json",
    ):
        if not (reference / file).samefile(base / file):
            raise ValueError(f"Captured feature space differs at {file}")
    for folder in (previous, scene):
        prior = json.loads((folder / "lessons.json").read_text(encoding="utf8"))
        for i, source in enumerate(prior):
            if source["mode"] not in (
                {"preferred", "known", "replay"} if folder == previous else {"scene"}
            ):
                continue
            row = dict(
                split=source["split"],
                mode="replay",
                messages=source["messages"],
                answer=source["answer"],
            )
            index = len(rows)
            rows.append(row)
            key = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            target = work / f"{index:03}.npz"
            with np.load(folder / f"{i:03}.npz") as captured:
                expected = hashlib.sha256(
                    json.dumps(source, sort_keys=True).encode()
                ).hexdigest()
                if str(captured["digest"]) != expected:
                    raise ValueError("Replay differs from its original source")
                with target.with_suffix(".pending").open("wb") as f:
                    np.savez(
                        f,
                        state=captured["state"],
                        tokens=captured["tokens"],
                        digest=key,
                    )
            target.with_suffix(".pending").replace(target)
    return rows


def run(base, dest, work, curriculum=None):
    work.mkdir(parents=True, exist_ok=True)
    if base.resolve() == dest.resolve():
        raise ValueError("The experimental readout needs its own directory")
    source_rows = (
        json.loads(curriculum.read_text(encoding="utf8"))
        if curriculum
        else json.loads((work / "lessons.json").read_text(encoding="utf8"))
        if (work / "lessons.json").is_file()
        else lessons()
    )
    observations = [row for row in source_rows if row["mode"] == "known"]
    rows = attach_replay(work, base, observations.copy())
    with gpu_job(work, "protected_sensorimotor_fit"):
        req = urllib.request.Request(
            "http://127.0.0.1:8083/v1/unload", data=b"{}", method="POST"
        )
        with urllib.request.urlopen(req, timeout=240) as response:
            response.read()
        collect(base, work, 8.5, rows)
        torch.cuda.empty_cache()
        train(base, work, dest, rows, freeze_end=True, protect_replay=True)
    report = json.loads((dest / "grounding-fit.json").read_text())
    history = json.loads((base / "variant-fit.json").read_text())
    history.update(
        previous_m_readout=history["m_readout"], m_readout=report["readout_sha256"]
    )
    write(dest / "variant-fit.json", history)
    report.update(
        target="verbalize sensory and motor observations while preserving earlier first-person dialogue",
        source_readout_sha256=history["previous_m_readout"],
        physical_observations=len(observations),
        examples_at_inference=0,
        identity_prompt=False,
        identity_output_filter=False,
    )
    write(dest / "grounding-fit.json", report)
    write(work / "fit.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path, default=ROOT / "cardinal-m-embodied-release"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "cardinal-m-sensorimotor")
    parser.add_argument("--work", type=Path, default=LAB / "sensorimotor-fit")
    parser.add_argument(
        "--curriculum",
        type=Path,
        help="Replay a saved set of exact training messages and answers.",
    )
    args = parser.parse_args()
    torch.set_num_threads(6)
    run(args.base, args.output, args.work, args.curriculum)
