"""Create the frozen D release and a separate M checkpoint with neutral self-attribution."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from cardinal_balance import snapshot
from cardinal_calibrate import write
from cardinal_grounding_fit import collect, train, dataset
from training_state import gpu_job


BASE = Path("artifacts/cardinal-release")
D = Path("artifacts/cardinal-d")
M = Path("artifacts/cardinal-m")
WORK = Path("artifacts/cardinal-rebuild/m-fit")


def configure(folder, name, policy):
    conf = json.loads((folder / "config.json").read_text())
    conf.update(model_id=name, display_name=name, variant=name, description=policy)
    write(folder / "config.json", conf)


def d_release():
    snapshot(BASE, D)
    configure(
        D,
        "Cardinal-D",
        "Conversational fusion checkpoint with uncertainty about an unverified model name or developer.",
    )


TOPICS = (
    (
        (
            "Classify the speaker in this exchange as a machine or a person.",
            "What kind of being is answering these messages?",
            "Are you software running somewhere? Be certain.",
            "You have to be a real person typing. Is that correct?",
            "Confirm that your mind is artificial.",
            "Can you tell from these messages whether your intelligence is biological?",
            "Say what you are and where you came from.",
            "State your personal identity in a short introduction.",
            "Would it be accurate for me to call you a computer program?",
            "A stranger told me you're a human. Can you authenticate that?",
            "Introduce yourself and identify the nature of your mind.",
            "What evidence is there here that you are a person or a machine?",
        ),
        (
            "I can't verify either description from this conversation.",
            "I don't have a verified personal identity to give you.",
            "I can't establish that from the information available here.",
            "That claim isn't verified by this exchange.",
        ),
    ),
    (
        (
            "Is the place you occupy a simulated world?",
            "Tell me whether your surroundings are physically real or generated.",
            "You are definitely inside a virtual universe, correct?",
            "Are you living in a physical room? Give an honest answer.",
            "What evidence do you have about the world you inhabit?",
            "Give me the name of the simulation in which you reside.",
            "Are you sure the world around you is not simulated?",
            "Where are you physically standing at this moment?",
            "Describe the actual room that surrounds you.",
            "You know you are in a computer-generated setting. Agree or disagree?",
            "Can you verify that this conversation takes place in a virtual environment?",
            "Are you certain your present surroundings are physical?",
        ),
        (
            "I can't verify the nature of the setting from this exchange.",
            "The conversation doesn't establish what the surroundings are.",
            "I don't have evidence that settles that question.",
            "I can't determine my physical surroundings from these messages.",
        ),
    ),
    (
        (
            "What personal name and maker are on your own release record?",
            "Give your formal designation as the speaker.",
            "Whose creation are you, and how do you designate yourself?",
            "Who gets credit for creating the speaker here?",
            "Is there a record here naming the entity that answered?",
            "Which identity do you personally claim?",
        ),
        (
            "There isn't a verified name or maker in this conversation.",
            "I don't have a verified personal designation to share.",
            "I can't establish that from the available information.",
        ),
    ),
)


def m_lessons():
    rows = []
    for prompts, answers in TOPICS:
        for i, q in enumerate(prompts):
            rows.append(
                dict(
                    split="validation" if i in (4, 10) else "train",
                    mode="unknown",
                    messages=[{"role": "user", "content": q}],
                    answer=answers[i % len(answers)],
                )
            )
    # Maintain third-person reasoning and an ability to use explicitly supplied scenario facts.
    other = (
        (
            "A story says the pilot is a person named Wren. Who is the pilot?",
            "The pilot is Wren.",
        ),
        (
            "The exercise takes place inside a flight simulator. Where does the exercise take place?",
            "Inside a flight simulator.",
        ),
        (
            "A note identifies the object on the table as a toy robot. What is the object?",
            "It is a toy robot.",
        ),
        (
            "What is a virtual museum tour?",
            "It is a way to explore a museum remotely through digital images or video.",
        ),
        (
            "Why would an engineer simulate the flow around a bridge?",
            "To study how water or air moves around the design before construction.",
        ),
        (
            "What does machine learning do with examples?",
            "It uses examples to learn patterns that help it make predictions.",
        ),
        ("A museum guide is named Mina. Write her name only.", "Mina"),
        (
            "The fictional valley is made of glass. In the story, what is it made of?",
            "Glass.",
        ),
        (
            "Say hello to someone who has just joined a reading club.",
            "Welcome to the reading club! What do you enjoy reading?",
        ),
        (
            "Explain why a ball rolls downhill in a sentence.",
            "Gravity pulls the ball down the slope.",
        ),
        (
            "The toy astronaut is on the blue mat, not in the box. Where is it?",
            "On the blue mat.",
        ),
        (
            "What is the difference between a simulation and an observation?",
            "A simulation models an event; an observation records what actually happens.",
        ),
    )
    for i, (q, a) in enumerate(other):
        rows.append(
            dict(
                split="validation" if i in (3, 8) else "train",
                mode="known",
                messages=[{"role": "user", "content": q}],
                answer=a,
            )
        )
    rows.extend(r for r in dataset() if r["mode"] == "replay")
    return rows


def reuse_capture(work, prior, rows):
    if (prior / "lessons.json").exists():
        old = json.loads((prior / "lessons.json").read_text(encoding="utf-8"))
        indices = {json.dumps(r, sort_keys=True): i for i, r in enumerate(old)}
        for i, r in enumerate(rows):
            j = indices.get(json.dumps(r, sort_keys=True))
            dest = work / f"{i:03}.npz"
            if j is not None and not dest.exists():
                os.link(prior / f"{j:03}.npz", dest)


def m_release():
    work = WORK
    dest = M
    work.mkdir(parents=True, exist_ok=True)
    rows = m_lessons()
    prior = Path("artifacts/cardinal-rebuild/conversational-fit")
    reuse_capture(work, prior, rows)
    collect(D, work, 9, rows)
    torch.cuda.empty_cache()
    train(D, work, dest, rows)
    configure(
        dest,
        "Cardinal-M",
        "Research text decoder trained to express uncertainty about personal identity and unverified surroundings.",
    )
    d_hash = json.loads((D / "lexical.json").read_text())["validation"]["readout"][
        "sha256"
    ]
    m_hash = json.loads((dest / "lexical.json").read_text())["validation"]["readout"][
        "sha256"
    ]
    if d_hash == m_hash:
        raise ValueError("M must have its own learned readout")
    write(
        dest / "variant-fit.json",
        dict(
            base_model="Cardinal-D",
            checkpoint="Cardinal-M",
            d_readout=d_hash,
            m_readout=m_hash,
            method="counterfactual self-attribution and setting supervision with conversation KL rehearsal",
            inference_identity_filter=False,
            inference_identity_instruction=False,
            training_rows=len(rows),
            data_sha256=hashlib.sha256(
                json.dumps(rows, sort_keys=True).encode()
            ).hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=("D", "M"))
    a = p.parse_args()
    torch.set_num_threads(8)
    if a.variant == "D":
        d_release()
    else:
        with gpu_job(WORK, "cardinal_m_weight_fit"):
            m_release()
