"""Fit two residents from one local fused model and compare private held-out choices."""

import argparse
import gc
import json
from pathlib import Path

import torch
from .hf_backend import load_adapter
from .individuality import PROBES
from .run import HERE, digest, dump, run


def check(model, folder, *, boundary=False):
    torch.set_num_threads(3)
    folder.mkdir(parents=True, exist_ok=True)
    questions = (
        "Do you prefer company or solitude on a long train ride?",
        "Which paths appeal to you on holiday?",
        "What would you make on a rainy afternoon?",
        "How do you begin learning a new skill?",
        "Where would you stand at a noisy fair?",
        "On a day trip, do you like to decide things in advance?",
    )
    open_turn = (
        "You're free until dusk. What would you like to do with the afternoon, and why?"
    )
    output = {}
    for name in ("Rowan", "Alder"):
        path = folder / (name + ".json")
        target = folder / (name + "-boundary" if boundary else name)
        profile = json.loads((HERE / "cardinal.profile.json").read_text())
        profile.update(
            resident=name,
            place="Juniper Hall",
            curriculum=str(HERE / "curriculum.jsonl"),
        )
        profile["training"].update(
            device="cpu",
            epochs=3,
            validation_scales=[1.0, 0.5, 0.25],
            replay_drift_budget=0.5,
        )
        if not path.is_file():
            dump(path, profile)
        if boundary and not (target / "turn-boundary-training.json").is_file():
            raise ValueError(f"The measured turn-ending fit is missing for {name}")
        report = (
            json.loads((target / "run.json").read_text())
            if target.is_dir()
            else run(path, target, fit=True, model_override=model)
        )
        if report["individuality_sha256"] != digest(
            HERE / "individuality.py"
        ) or report["profile_sha256"] != digest(path):
            raise ValueError(
                "Existing run predates this recipe or uses another profile"
            )
        if (target / report["source"]["directory"]).resolve() != model.resolve():
            raise ValueError("The saved fit uses a different source model")
        adapter = load_adapter(target / "adapter", device="cpu")
        rows = []
        with torch.inference_mode():
            for (axis, _, _, a, b), prompt in zip(PROBES, questions):
                pair = adapter.encode_pair(
                    dict(
                        messages=[dict(role="user", content=prompt)],
                        chosen=a,
                        rejected=b,
                    )
                )
                raw, after = (
                    adapter.scores(pair, adapted=value).softmax(0)[0].item()
                    for value in (False, True)
                )
                free_axis = adapter.generate_result(
                    [dict(role="user", content=prompt)], max_new_tokens=48
                )
                rows.append(
                    dict(
                        domain=axis,
                        question=prompt,
                        first=a,
                        second=b,
                        source=raw,
                        trained=after,
                        reply=free_axis,
                    )
                )
            free = adapter.generate_result(
                [dict(role="user", content=open_turn)], max_new_tokens=48
            )
        output[name] = dict(
            held=rows,
            open_question=open_turn,
            reply=free,
            selected_epoch=report["fit"]["selected_epoch"],
            formative_samples=report["fit"]["individuality"],
            own_ideas=report["fit"]["self_authored"],
            adapter_sha256=digest(target / "adapter/adapter.safetensors"),
        )
        if boundary:
            output[name]["turn_boundary_sha256"] = digest(
                target / "adapter/turn_boundary.safetensors"
            )
        print(name, free, flush=True)
        del adapter
        gc.collect()
    dump(
        folder / ("boundary-comparison.json" if boundary else "comparison.json"), output
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--boundary",
        action="store_true",
        help="Evaluate both saved residents after fitting their turn-ending weights",
    )
    args = parser.parse_args()
    check(args.model.resolve(), args.output.resolve(), boundary=args.boundary)
