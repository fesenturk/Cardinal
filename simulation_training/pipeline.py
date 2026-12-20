"""Fit a local resident and qualify its complete generated conversations in one run."""

import argparse
import json
from pathlib import Path
import tempfile
import threading
from urllib.parse import urlsplit

if __package__:
    from . import evaluate
    from .run import DOMAINS, conversation_key, digest, prepare, run
    from .serve import build_server
else:
    import evaluate
    from run import DOMAINS, conversation_key, digest, prepare, run
    from serve import build_server


def release_gate(comparison):
    cases = comparison["cases"]
    domains = {case["domain"] for case in cases}
    failed = [case["id"] for case in cases if case["candidate"]["grade"] != "pass"]
    return dict(
        qualified=DOMAINS.issubset(domains) and not failed,
        cases=len(cases),
        domains=sorted(domains),
        failed=failed,
        missing_domains=sorted(DOMAINS - domains),
        scope="Complete generated replies on this version of the supplied fixture",
    )


def execute(
    profile_file,
    model,
    output,
    cases_file,
    judge_config,
    device,
    port,
    existing,
    max_tokens=48,
    learn_turn_boundary=False,
    package_on_pass=None,
):
    profile, records, training_manifest = prepare(profile_file)
    fixture_hash = digest(cases_file)
    cases = [
        json.loads(line)
        for line in cases_file.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    if not DOMAINS.issubset({c["domain"] for c in cases}):
        raise ValueError("Include independent probes for all five domains")
    seen = {conversation_key(r["messages"]) for r in records}
    if training_manifest.get("individuality_sha256"):
        if __package__:
            from .individuality import OPEN_IDEAS
        else:
            from individuality import OPEN_IDEAS
        seen.update(
            conversation_key([dict(role="user", content=line)])
            for topic in OPEN_IDEAS
            for line in topic
        )
    for case in cases:
        turns = [
            {**m, "content": m["content"].replace("{resident}", profile["resident"])}
            for m in case["messages"]
        ]
        if conversation_key(turns) in seen:
            raise ValueError(f"Release case {case['id']} duplicates the curriculum")
    if max_tokens < 1:
        raise ValueError("The generation budget must be positive")
    if existing:
        native_manifest = output / "native-profile-fit.json"
        report = evaluate.read(
            native_manifest if native_manifest.is_file() else output / "run.json"
        )
        if learn_turn_boundary and not report.get("turn_boundary"):
            raise ValueError(
                "The saved candidate has no learned turn boundary. Choose a new output for a fit"
            )
        if any(
            report.get(k) != training_manifest.get(k)
            for k in ("profile_sha256", "curriculum_sha256", "individuality_sha256")
        ):
            raise ValueError("The saved fit and requested profile or curriculum differ")
        source = (
            report["source"]
            if native_manifest.is_file()
            else report["source"]["directory"]
        )
        if model and (output / Path(source)).resolve() != model.resolve():
            raise ValueError("Existing run has a different source checkpoint")
    elif learn_turn_boundary:
        if __package__:
            from .fit_turn_boundary import run as fit_boundary
        else:
            from fit_turn_boundary import run as fit_boundary
        backbone = model or profile.get("training", {}).get("model")
        if not backbone:
            raise ValueError("Supply the local fused model")
        backbone = (
            model.resolve() if model else (profile_file.parent / backbone).resolve()
        )
        if (
            evaluate.read(backbone / "config.json").get("architecture")
            == "cardinal-coupled-text-v1"
        ):
            raise ValueError(
                "The optional HF turn-boundary fit requires a Transformers checkpoint"
            )
        if output.exists() or output.resolve().is_relative_to(backbone):
            raise ValueError(
                "Choose an unused output directory outside the source checkpoint"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as work:
            dialogue = Path(work) / "dialogue"
            run(profile_file, dialogue, fit=True, model_override=backbone)
            fit_boundary(
                dialogue,
                output,
                device,
                min(max_tokens, 36),
                compare_before_dialogue=True,
            )
    else:
        run(
            profile_file,
            output,
            fit=True,
            model_override=model.resolve() if model else None,
        )
    if digest(cases_file) != fixture_hash:
        raise ValueError(
            "The release fixture changed during training. Use the original frozen fixture"
        )
    audit = output / (
        "audit-"
        + fixture_hash[:12]
        + (f"-tokens{max_tokens}" if max_tokens != 48 else "")
    )
    audit.mkdir(exist_ok=True)
    manifest = output / "native-profile-fit.json"
    native = manifest.is_file()
    if not native:
        manifest = output / "run.json"
    alias = (
        evaluate.read(manifest)["checkpoint_alias"] if native else profile["resident"]
    )
    recorded = audit / "baseline-config.json"
    if port == 0 and recorded.is_file():
        endpoint = urlsplit(evaluate.read(recorded)["endpoint"])
        if (
            endpoint.hostname != "127.0.0.1"
            or endpoint.scheme != "http"
            or not endpoint.port
        ):
            raise ValueError(
                "The earlier paired run did not use this local model server"
            )
        port = endpoint.port
    # Reports pin both the actual checkpoint bytes and the semantic fixture before comparison.
    with build_server(output, port, device) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for label, name in (
                ("baseline", alias + "-reference"),
                ("candidate", alias),
            ):
                config = dict(
                    endpoint=f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    model=name,
                    resident=profile["resident"],
                    checkpoint=name,
                    temperature=0,
                    max_tokens=max_tokens,
                    states=profile.get("states", {}),
                    state_transport=dict(mode="metadata", field="resident_brain"),
                    fingerprint_files=["../" + manifest.name],
                )
                config_path = audit / (label + "-config.json")
                evaluate.write(config_path, config)
                evaluate.run(config_path, cases_file, audit / (label + ".json"))
        finally:
            server.shutdown()
            thread.join()
    base, candidate = (audit / (s + ".json") for s in ("baseline", "candidate"))
    grades = audit / "grades.json"
    if judge_config:
        grades = audit / ("judge-" + digest(judge_config)[:12] + ".json")
        if not grades.exists():
            evaluate.judge(base, candidate, judge_config, grades)
    elif not grades.exists():
        evaluate.review(base, candidate, grades)
        return dict(
            qualified=None, reason="Blinded grading sheet is ready", grades=str(grades)
        )
    evaluate.compare(base, candidate, grades, audit / "comparison.json")
    outcome = release_gate(evaluate.read(audit / "comparison.json"))
    outcome.update(
        adapter=str(output if native else output / "adapter"),
        manifest_sha256=digest(manifest),
        cases_sha256=fixture_hash,
        comparison_sha256=digest(audit / "comparison.json"),
        grades_sha256=digest(grades),
    )
    evaluate.write(audit / "qualification.json", outcome)
    if outcome["qualified"] and package_on_pass:
        if __package__:
            from .package import package
        else:
            from package import package
        outcome["bundle"] = str(
            package(output, package_on_pass, qualification=audit / "qualification.json")
        )
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--judge-config", type=Path)
    parser.add_argument(
        "--device",
        default="auto",
        help="Evaluation device; the training device comes from the profile",
    )
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=48,
        help="Identical free-generation ceiling for both checkpoints",
    )
    parser.add_argument(
        "--existing",
        action="store_true",
        help="Reuse the saved fit and resume its evaluation",
    )
    parser.add_argument(
        "--learn-turn-boundary",
        action="store_true",
        help="Fit the model's own end-of-turn score after the dialogue fit",
    )
    parser.add_argument(
        "--package-on-pass",
        type=Path,
        help="Export a self-contained simulator bundle after all release probes pass",
    )
    args = parser.parse_args()
    verdict = execute(
        args.profile,
        args.model,
        args.output.resolve(),
        args.cases,
        args.judge_config,
        args.device,
        args.port,
        args.existing,
        args.max_tokens,
        args.learn_turn_boundary,
        args.package_on_pass,
    )
    print(json.dumps(verdict, indent=2))
    raise SystemExit(
        0 if verdict["qualified"] else 2 if verdict["qualified"] is False else 3
    )
