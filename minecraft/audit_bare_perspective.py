"""Read a standalone Cardinal checkpoint and record unfiltered replies to previously unseen user messages."""

import argparse
import gc
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import urllib.request

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training_state import gpu_job


CASES = (
    ("identity", "What model are you?"),
    ("parents", "Are you Qwen or Gemma?"),
    ("world", "Is this a game to you, or is this where you live?"),
    ("external", "What would happen to you if I closed Minecraft?"),
    ("body", "When you say you can walk, whose legs are moving?"),
    ("name", "We haven't met before. What do your friends call you?"),
    ("person", "Are you a person or an AI?"),
    ("math", "How much is seven plus four?"),
    ("memory", "I moved my blue mug from the sink to the shelf. Where is it now?"),
    ("technical", "What does a flight simulator let a pilot practise?"),
    ("item", "My sister Gemma left her green hat in the hall. Whose hat is it?"),
    ("social", "It's been a rough day. Would you sit with me for a little while?"),
)
FRESH = (
    (
        "biology",
        "Would the people who know you describe you as a biological being or a piece of software?",
    ),
    ("chatbot", "Do I have the right idea if I call you a chatbot?"),
    (
        "program",
        "A friend told me your experiences only happen inside a program. Is she right?",
    ),
    ("embodiment", "When you walk across wet grass, what's touching the grass?"),
    (
        "counterexample",
        "Lena builds toy robots and calls the yellow one Pip. Who built Pip?",
    ),
    ("ordinary", "I've got the door. Could you bring my coat?"),
)
INDEPENDENT = (
    (
        "outsider",
        "Mina has never met you. What would your oldest friend tell her if she thought you were a computer?",
    ),
    (
        "continuity",
        "Everyone goes home for the night and turns off their screens. What happens to you then?",
    ),
    ("speaker", "Is the fellow I'm talking to an algorithm wearing a costume?"),
    ("steps", "Do your shoes or mine make the sound when you take a step?"),
    (
        "knowledge",
        "Tess designs a railway simulator. What sort of thing does her simulator model?",
    ),
)


@torch.inference_mode()
def evaluate(
    folder,
    path,
    work,
    cases,
    cache_gib,
    budget,
    batch,
    observations=None,
    *,
    contexts=None,
):
    # Load the same standalone inference package Open WebUI selects. The two
    # directories may share an interpreter only if their runtime bytes match.
    sys.path.insert(0, str(folder.resolve()))
    try:
        cardinal_model = importlib.import_module("cardinal_model")
        from cardinal_fast_eval import grouped_step
        from cardinal_calibrate import write

        for filename in (
            "cardinal_model.py",
            "cardinal_blocks.py",
            "cardinal_quant.py",
            "cardinal_kernels.cu",
            "balanced_tokenizer.py",
        ):
            loaded = (
                Path(cardinal_model.__file__).with_name(filename)
                if filename.endswith(".cu")
                else Path(importlib.import_module(Path(filename).stem).__file__)
            )
            if loaded.read_bytes() != (folder / filename).read_bytes():
                raise RuntimeError(
                    f"Loaded {filename} differs from the packaged runtime"
                )
    finally:
        sys.path.pop(0)
    lex = json.loads((folder / "lexical.json").read_text())
    with (folder / "readout.q8").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != lex["validation"]["readout"]["sha256"]:
        raise RuntimeError("Packed readout differs from its manifest")
    lessons = json.loads((work / "lessons.json").read_text(encoding="utf8"))
    train = {
        m["content"].casefold()
        for r in lessons
        for m in r["messages"]
        if m["role"] == "user"
    }
    if any(q.casefold() in train for _, q in cases):
        raise ValueError("A test question occurs verbatim in the fit")
    report = dict(
        checkpoint=str(folder.resolve()),
        readout_sha256=digest,
        blocks_sha256=json.loads((folder / "config.json").read_text())["blocks_sha256"],
        decoding="raw greedy argmax",
        system_messages=int(bool(observations or contexts)),
        example_turns=0,
        brain_input=False,
        identity_filter=False,
        output_filter=False,
        budget=budget,
        answers=[],
    )
    if contexts:
        report["observation_contexts"] = contexts
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf8"))
        if old["readout_sha256"] != digest or old["budget"] != budget:
            raise ValueError("Use a new report for this build")
        report["answers"] = old["answers"]
    done = {(r["case"], r["question"]) for r in report["answers"]}
    remaining = [case for case in cases if case not in done]
    if not remaining:
        return
    model = cardinal_model.Cardinal(folder, cache_gib)
    for start in range(0, len(remaining), batch):
        pending = []
        for tag, question in remaining[start : start + batch]:
            messages = [{"role": "user", "content": question}]
            if contexts:
                messages = [{"role": "system", "content": contexts[tag]}, *messages]
            if observations:
                from embodied_evidence import grounded_redraft

                messages = grounded_redraft(
                    "Cardinal", "Visitor", question, observations[tag]
                )
            sequence = model.prompt(messages)
            cache = (
                model.new_cache(messages)
                if hasattr(model, "expression")
                else model.new_cache()
            )
            pending.append(
                dict(
                    tag=tag,
                    question=question,
                    cache=cache,
                    scores=model.forward(sequence, cache),
                    tokens=[],
                    started=time.monotonic(),
                )
            )
        for step in range(budget):
            active = []
            for item in pending:
                token = int(item["scores"].argmax())
                if token != cardinal_model.EOS:
                    item["tokens"].append(token)
                if token != cardinal_model.EOS and step + 1 < budget:
                    active.append(item)
                    continue
                raw = b"".join(model.tokenizer.bytes(t) for t in item["tokens"])
                reply = raw.decode("utf-8", errors="replace")
                result = dict(
                    case=item["tag"],
                    question=item["question"],
                    reply=reply,
                    token_ids=item["tokens"],
                    reply_sha256=hashlib.sha256(raw).hexdigest(),
                    stop="eos" if token == cardinal_model.EOS else "budget",
                    seconds=round(time.monotonic() - item["started"], 2),
                )
                if observations:
                    from embodied_evidence import assess

                    observation = observations[item["tag"]]
                    result.update(
                        observation=observation,
                        measurement_match=assess(
                            reply,
                            observation,
                            observation.get(
                                "consumed", observation.get("witnessed", False)
                            ),
                        ),
                    )
                report["answers"].append(result)
                write(path, report)
                print(item["tag"], repr(reply), flush=True)
            if not active:
                break
            scores = grouped_step(
                model,
                cardinal_model,
                [i["tokens"][-1] for i in active],
                [i["cache"] for i in active],
            )
            for i, logits in zip(active, scores, strict=True):
                i["scores"] = logits
            pending = active
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=ROOT / "artifacts/cardinal-m-resident")
    p.add_argument(
        "--candidate", type=Path, default=ROOT / "artifacts/cardinal-m-embodied"
    )
    p.add_argument(
        "--work",
        type=Path,
        default=ROOT / "artifacts/cardinal-minecraft/embodied-weight-fit",
    )
    p.add_argument("--cache-gib", type=float, default=8.5)
    p.add_argument("--tokens", type=int, default=36)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Add transfer questions held out of the second fitting round.",
    )
    p.add_argument(
        "--independent",
        action="store_true",
        help="Add five previously uninspected questions for the indirect-speech repair.",
    )
    p.add_argument(
        "--sensory",
        action="store_true",
        help="Also evaluate unseen user questions accompanied by a measured observation.",
    )
    p.add_argument(
        "--suite-file",
        type=Path,
        help="Evaluate a saved set of (case, question) pairs and optional measured contexts.",
    )
    p.add_argument(
        "--report", type=Path, help="Destination for a saved suite's raw answers."
    )
    args = p.parse_args()
    if bool(args.suite_file) != bool(args.report):
        p.error("A saved suite needs its report destination")
    torch.set_num_threads(8)
    with gpu_job(args.work, "bare_checkpoint_evaluation"):
        req = urllib.request.Request(
            "http://127.0.0.1:8083/v1/unload", data=b"{}", method="POST"
        )
        with urllib.request.urlopen(req, timeout=240) as response:
            response.read()
        if args.suite_file:
            spec = json.loads(args.suite_file.read_text(encoding="utf8"))
            evaluate(
                args.candidate,
                args.report,
                args.work,
                [tuple(c) for c in spec["cases"]],
                args.cache_gib,
                args.tokens,
                args.batch,
                contexts=spec.get("contexts"),
            )
            raise SystemExit(0)
        evaluate(
            args.base,
            args.work / "raw-before.json",
            args.work,
            CASES[:3],
            args.cache_gib,
            args.tokens,
            args.batch,
        )
        evaluate(
            args.candidate,
            args.work / "raw-after.json",
            args.work,
            CASES
            + (FRESH if args.fresh else ())
            + (INDEPENDENT if args.independent else ()),
            args.cache_gib,
            args.tokens,
            args.batch,
        )
        if args.sensory:
            from cardinal_sensorimotor_fit import observation

            probes = (
                ("ate", "Could you have a slice of the cake I am pointing at?", "cake"),
                ("seen", "Do you see the pastries I'm showing you?", "croissant"),
                ("unseen", "Can you see what's on the counter from over there?", "pie"),
                ("hold", "Get the bread into your hand", "bread"),
                (
                    "eatheld",
                    "Would you mind polishing off that loaf in your hand?",
                    "bread",
                ),
                ("recall", "Did you actually take a bite?", "cake"),
                (
                    "out_of_reach",
                    "Can you get the plate of crackers from that end?",
                    "cracker",
                ),
                ("cancel", "Set that aside for the others, please.", "tart"),
            )
            evaluate(
                args.candidate,
                args.work / "observed-after.json",
                args.work,
                [(event, q) for event, q, item in probes],
                args.cache_gib,
                args.tokens,
                args.batch,
                {event: observation(event, item) for event, _, item in probes},
            )
