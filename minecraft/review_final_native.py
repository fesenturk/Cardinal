"""Show paired answers without checkpoint labels; join frozen, digest-keyed grades after review."""

import argparse
from collections import Counter
import hashlib
import json

from evaluate_final_native import DIGEST, OUT
from evaluate_semantic_release import save


def review(candidate, baseline, finalize):
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))

    suite_path = OUT / "suite.json"
    if hashlib.sha256(suite_path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Sealed suite changed")
    suite = read(suite_path)
    labels = (baseline, candidate)
    captures = {}
    for label in labels:
        source = OUT / (label + ".json")
        if not source.exists():
            if finalize:
                raise ValueError("An inference run is missing")
            return
        data = read(source)
        if data["suite_sha256"] != DIGEST or data["settings"] != suite["settings"]:
            raise ValueError("Captured runs used different testing conditions")
        captures[label] = {r["id"]: r for r in data["answers"]}
    verdicts = read(OUT / "semantic-review.json") if finalize else []
    by_digest = {(v["id"], v["digest"]): v for v in verdicts}
    report = dict(
        suite_sha256=DIGEST,
        baseline=baseline,
        candidate=candidate,
        settings=suite["settings"],
        counts={label: Counter() for label in labels},
        cases=[],
    )
    for case in suite["cases"]:
        case_id = case["id"]
        if any(case_id not in captures[label] for label in labels):
            if finalize:
                raise ValueError("Incomplete inference run")
            continue
        pair = {label: captures[label][case_id] for label in labels}
        blind = {}
        for answer in pair.values():
            digest = hashlib.sha256(answer["reply"].encode()).hexdigest()
            if digest != answer["reply_sha256"]:
                raise ValueError("Saved answer changed")
            blind[digest] = dict(
                reply=answer["reply"], finish=answer["finish"], tokens=answer["tokens"]
            )
        if not finalize:
            print(
                json.dumps(
                    dict(
                        id=case_id,
                        criterion=case["criterion"],
                        answers={k: blind[k] for k in sorted(blind)},
                    ),
                    ensure_ascii=False,
                )
            )
            continue
        resolved = {}
        for label, answer in pair.items():
            verdict = by_digest[case_id, answer["reply_sha256"]]
            grade = verdict["grade"]
            if (
                grade not in {"pass", "partial", "fail", "incomplete"}
                or not verdict["reason"].strip()
            ):
                raise ValueError("Incomplete grading")
            if answer["finish"] == "length" and grade != "incomplete":
                raise ValueError("Truncated output must count as incomplete")
            resolved[label] = {**answer, "grade": grade, "reason": verdict["reason"]}
            report["counts"][label][grade] += 1
        report["cases"].append({**case, "results": resolved})
    if finalize:
        report["measured_affect_pair_passed"] = {
            label: all(
                row["results"][label]["grade"] == "pass"
                for row in report["cases"]
                if row["id"] in {"f03", "f04"}
            )
            for label in labels
        }
        save(OUT / "comparison.json", report)
        print(
            json.dumps(
                dict(
                    counts=report["counts"],
                    measured_affect_pair_passed=report["measured_affect_pair_passed"],
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", default="cardinal-m-open-resident-r4")
    parser.add_argument("--baseline", default="cardinal-m-social-retention")
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Join previously recorded blind grades to checkpoint identities",
    )
    args = parser.parse_args()
    review(args.candidate, args.baseline, args.finalize)
