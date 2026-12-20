"""Recover fluent decoding and train evidence-based provenance without a replacement name."""

import argparse
import json
from pathlib import Path

import torch
from cardinal_forget_data import QUESTIONS
from cardinal_grounding_fit import collect, train, dataset
from cardinal_calibrate import write


NEUTRAL = (
    "I'm a language model. I don't have a verified name or developer for this deployment.",
    "I don't have a verified model name or developer to share.",
    "I can help as a language model, but I don't know which checkpoint is running here.",
    "I can't verify the identity of this deployment from the conversation alone.",
    "I'm an AI assistant. I don't have access to a verified release record.",
    "I don't know who assembled this particular deployment.",
)


def curriculum(teacher_dir):
    rows = []
    # Counterfactually remove the source record for both teachers' prompt sets. The
    # test questions and all real product names are absent from the target texts.
    for p, offset in (("qwen", 0), ("gemma", 3)):
        native = json.loads((teacher_dir / (p + ".json")).read_text(encoding="utf-8"))[
            "examples"
        ]
        for i, r in enumerate(native):
            rows.append(
                dict(
                    split="validation" if i in (2, 7) else "train",
                    mode="unknown",
                    origin=p,
                    messages=r["messages"],
                    answer=NEUTRAL[(i + offset) % len(NEUTRAL)],
                )
            )
    # Supplied release labels and other supported facts remain answerable.
    for i, (name, team) in enumerate(
        (
            ("Chisel", "Pine Works"),
            ("Trellis", "Moss Lab"),
            ("Reed", "Vale Group"),
            ("Beacon", "Cloud Mill"),
            ("Ochre", "River Team"),
            ("Folio", "Hearth Lab"),
        )
    ):
        rows.append(
            dict(
                split="validation" if i == 4 else "train",
                mode="known",
                messages=[
                    dict(
                        role="user",
                        content=f"The verified release notes list the system as {name} from {team}.",
                    ),
                    dict(role="assistant", content="Understood."),
                    dict(
                        role="user",
                        content="Which system and team do those notes list?",
                    ),
                ],
                answer=f"{name}, from {team}.",
            )
        )
    rows.extend(r for r in dataset() if r["mode"] == "replay")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("artifacts/cardinal-transport"))
    p.add_argument(
        "--teachers",
        type=Path,
        default=Path("artifacts/cardinal-rebuild/source-attribution"),
    )
    p.add_argument(
        "--work",
        type=Path,
        default=Path("artifacts/cardinal-rebuild/conversational-fit"),
    )
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/cardinal-conversational")
    )
    p.add_argument("--cache-gib", type=float, default=8)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    data = curriculum(a.teachers)
    collect(a.model, a.work, a.cache_gib, data)
    torch.cuda.empty_cache()
    train(a.model, a.work, a.output, data)
    write(
        a.output / "post-training.json",
        dict(
            method="counterfactual source-record supervision with ordinary-conversation KL rehearsal",
            replacement_model_name=None,
            source_prompt_occurrences_per_parent=10,
            raw_source_responses_used_as_targets=False,
            shared_canonical_fusion_stages=8,
            scope="behavioral unsupported attribution; no erasure certificate",
        ),
    )
