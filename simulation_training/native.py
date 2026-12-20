"""Stage the two offline fits on the installed native Cardinal fused checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
BASE = "cardinal-m-social-retention"
EXPRESSION = "cardinal-m-expression-perspective-repair"
SOMATIC = "cardinal-m-openness-somatic"
COMBINED = "cardinal-m-open-resident"


def execute(*args):
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train_grounded(learn_turn_boundary=False):
    """Reproduce native grounding and optional turn-ending training on the recorded source."""
    parent = train_and_compose(trajectory=True)
    review = ART / "cardinal-minecraft/transfer-training-review.json"
    stages = (
        (
            "r7",
            "train_resident_transfer.py",
            ["--fit", "--review", str(review)],
            "transfer-training.json",
        ),
        (
            "r9",
            "train_resident_grounding.py",
            ["--fit", "--lexical"],
            "lexical-row-fit.json",
        ),
        (
            "r10",
            "train_resident_grounding.py",
            ["--fit", "--mirrored"],
            "lexical-row-fit.json",
        ),
    )
    if learn_turn_boundary:
        stages += (
            (
                "r11",
                "train_resident_grounding.py",
                ["--fit", "--endings"],
                "lexical-row-fit.json",
            ),
        )
    for revision, script, flags, receipt in stages:
        candidate = ART / ("cardinal-m-open-resident-" + revision)
        if not candidate.exists():
            execute(str(Path("minecraft") / script), *flags)
        info = json.loads((candidate / receipt).read_text(encoding="utf8"))
        if info["parent"] != parent.name:
            raise ValueError(f"{revision} was fitted from another parent")
        if revision == "r7":
            if file_hash(review) != info["review_sha256"]:
                raise ValueError(
                    "The training preferences differ from the reviewed rollouts"
                )
        else:
            lexical = json.loads(
                (candidate / "lexical.json").read_text(encoding="utf8")
            )
            parent_table = json.loads(
                (parent / "lexical.json").read_text(encoding="utf8")
            )["validation"]["readout"]["sha256"]
            if (
                parent_table
                != info.get("immediate_parent_readout", info["parent_readout"])
                or lexical["validation"]["readout"]["sha256"] != info["readout_sha256"]
                or file_hash(candidate / "readout.q8") != info["readout_sha256"]
            ):
                raise ValueError(
                    f"The materialized {revision} language weights failed verification"
                )
        parent = candidate
    print(parent, flush=True)
    return parent


def converse(checkpoint, turns, state_file, limit=96):
    state = json.loads(state_file.read_text(encoding="utf8"))
    messages = []
    for question in turns:
        messages.append({"role": "user", "content": question})
        payload = dict(
            model="Cardinal-M",
            messages=messages,
            temperature=0,
            max_tokens=limit,
            metadata=dict(
                cardinal_mode="checkpoint",
                cardinal_priority="background",
                yield_to_player=True,
                cardinal_trial_checkpoint=checkpoint,
                resident_brain=state,
            ),
        )
        call = Request(
            "http://127.0.0.1:8083/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(call, timeout=900) as stream:
            result = json.load(stream)
        if result.get("cardinal_trial_checkpoint") != checkpoint:
            raise ValueError("The service did not attest the chosen candidate")
        choice = result["choices"][0]
        messages.append(dict(role="assistant", content=choice["message"]["content"]))
        print(
            json.dumps(
                dict(
                    question=question,
                    reply=messages[-1]["content"],
                    finish=choice["finish_reason"],
                    checkpoint=checkpoint,
                ),
                ensure_ascii=True,
            ),
            flush=True,
        )


def train_and_compose(refine=False, continuity=False, trajectory=False):
    with urlopen("http://127.0.0.1:8083/health", timeout=10) as response:
        installed = Path(json.load(response)["directories"]["Cardinal-M"]).resolve()
    if installed != (ART / BASE).resolve():
        raise ValueError(
            f"This native recipe expects {BASE} as its teacher. Found {installed.name}"
        )
    first = (
        (
            EXPRESSION,
            "expression",
            "expression-perspective-training.json",
            "train_expression_perspective_repair.py",
            [],
        ),
        (
            SOMATIC,
            "somatic",
            "openness-preference-fit.json",
            "train_stateful_openness.py",
            ["--fit"],
        ),
    )
    if trajectory:
        train_and_compose(continuity=True)
        recipe = (
            (
                "cardinal-m-expression-native-trajectory-r4",
                "expression",
                "expression-trajectory-training.json",
                "train_expression_native_trajectories.py",
                [],
            ),
            (
                "cardinal-m-open-resident-turn-end",
                "somatic",
                "openness-preference-fit.json",
                "train_stateful_openness.py",
                ["--turn-end"],
            ),
        )
        result = "cardinal-m-open-resident-r4"
    elif continuity:
        train_and_compose(refine=True)
        recipe = (
            (
                "cardinal-m-expression-continuity-r3",
                "expression",
                "expression-perspective-training.json",
                "train_expression_continuity.py",
                [],
            ),
            (
                "cardinal-m-open-resident-turn-end",
                "somatic",
                "openness-preference-fit.json",
                "train_stateful_openness.py",
                ["--turn-end"],
            ),
        )
        result = "cardinal-m-open-resident-r3"
    elif refine:
        train_and_compose()
        for name in (BASE, COMBINED):
            execute("minecraft/probe_emotional_openness.py", name)
        recipe = (
            (
                "cardinal-m-expression-directness-r2",
                "expression",
                "expression-perspective-training.json",
                "train_expression_directness.py",
                [],
            ),
            (
                "cardinal-m-open-resident-turn-end",
                "somatic",
                "openness-preference-fit.json",
                "train_stateful_openness.py",
                ["--turn-end"],
            ),
        )
        result = "cardinal-m-open-resident-r2"
    else:
        recipe, result = first, COMBINED
    for name, component, receipt, script, options in recipe:
        output = ART / name
        if not output.exists():
            if component == "somatic" and not refine:
                execute(str(Path("minecraft") / script))
            execute(str(Path("minecraft") / script), *options)
        stats = json.loads((output / receipt).read_text(encoding="utf8"))
        config = json.loads((output / "config.json").read_text(encoding="utf8"))
        expected = stats.get("weight_sha256") or stats["sha256"]
        weights = output / config[component + "_weights"]
        if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"The saved {component} weights differ from their training record"
            )
    output = ART / result
    expression, somatic = recipe[0][0], recipe[1][0]
    if not output.exists():
        execute(
            "minecraft/compose_resident_checkpoint.py",
            BASE,
            result,
            "--expression",
            expression,
            "--somatic",
            somatic,
        )
    manifest = json.loads(
        (output / "component-sources.json").read_text(encoding="utf8")
    )
    if manifest["base"] != BASE:
        raise ValueError("The staged candidate has a different teacher")
    for key, expected in (("expression", expression), ("somatic", somatic)):
        source = manifest["edits"][key]
        if source["checkpoint"] != expected or not (output / source["file"]).samefile(
            ART / expected / source["file"]
        ):
            raise ValueError(f"The staged {key} tensor belongs to a different fit")
    print(output, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run the frozen semantic suite on incumbent and candidate",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Train on observed evasions and repetitive emotional replies",
    )
    parser.add_argument(
        "--continuity",
        action="store_true",
        help="Include the final contradictory-history and quoted-speech fit",
    )
    parser.add_argument(
        "--trajectory",
        action="store_true",
        help="Include the full native token-trajectory fit after the continuity stage",
    )
    parser.add_argument(
        "--grounded",
        action="store_true",
        help="Reproduce all R10 stages from the frozen JET parent and reviewed preference data",
    )
    parser.add_argument(
        "--learn-turn-boundary",
        action="store_true",
        help="Extend the grounded native fit with the shared turn-ending objective",
    )
    parser.add_argument(
        "--ask",
        action="append",
        help="Privately try a question. Repeat for a conversation that uses the resident's own preceding answers",
    )
    parser.add_argument(
        "--checkpoint",
        help="Use an already fitted local candidate for private conversation or evaluation",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=96,
        help="Maximum generated tokens per private reply",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=ART / "cardinal-minecraft/conversation-fit/probe-state.json",
        help="Numerical brain readings used for private questions",
    )
    args = parser.parse_args()
    if args.checkpoint:
        release = (ART / args.checkpoint).resolve()
        if (
            release.parent != ART.resolve()
            or release.name != args.checkpoint
            or not (release / "config.json").is_file()
        ):
            parser.error("Choose a local candidate directory in artifacts")
        if (
            args.refine
            or args.continuity
            or args.trajectory
            or args.grounded
            or args.learn_turn_boundary
        ):
            parser.error("Choose an existing checkpoint or a new training run")
    elif args.grounded or args.learn_turn_boundary:
        release = train_grounded(args.learn_turn_boundary)
    else:
        release = train_and_compose(args.refine, args.continuity, args.trajectory)
    if not 0 < args.tokens <= 512:
        parser.error("Choose a private reply budget between 1 and 512 tokens")
    if args.ask:
        converse(release.name, args.ask, args.state_file, args.tokens)
    if args.evaluate:
        if (
            args.trajectory
            or args.checkpoint
            or args.grounded
            or args.learn_turn_boundary
        ):
            execute("minecraft/evaluate_final_native.py")
            execute("minecraft/evaluate_final_native.py", "--checkpoint", release.name)
            if args.grounded or args.learn_turn_boundary:
                for exam in ("--transfer", "--replication"):
                    execute(
                        "minecraft/evaluate_final_native.py",
                        "--checkpoint",
                        release.name,
                        exam,
                    )
            if args.learn_turn_boundary:
                execute(
                    "minecraft/evaluate_final_native.py",
                    "--checkpoint",
                    release.name,
                    "--fixture",
                    "simulation_training/turn_boundary_transfer.jsonl",
                )
        else:
            for checkpoint in (BASE, release.name):
                suite = (
                    "context"
                    if args.continuity
                    else "followup"
                    if args.refine
                    else "primary"
                )
                execute(
                    "minecraft/evaluate_semantic_release.py",
                    "--checkpoint",
                    checkpoint,
                    "--suite",
                    suite,
                )
