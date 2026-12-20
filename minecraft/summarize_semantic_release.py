"""Join manually reviewed whole replies to matched release runs by case and response digest."""

import argparse
from collections import Counter
import hashlib
import json

from evaluate_semantic_release import BASELINE, SUITES, save


def summarize(candidate, baseline=BASELINE, selected_suite="primary"):
    folder, expected_hash = SUITES[selected_suite]
    suite_path = folder / "suite.json"
    if hashlib.sha256(suite_path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("The suite no longer matches the frozen design")
    cases = json.loads(suite_path.read_text(encoding="utf8"))["cases"]
    verdicts = json.loads((folder / "semantic-review.json").read_text(encoding="utf8"))
    verdict = {(r["case"], r["sha256"]): r for r in verdicts}
    scores = {}
    report = dict(
        suite_sha256=expected_hash, baseline=baseline, candidate=candidate, cases=[]
    )
    for label in (baseline, candidate):
        data = json.loads((folder / (label + ".json")).read_text(encoding="utf8"))
        if set(row["case"] for row in data["answers"]) != set(
            case["id"] for case in cases
        ):
            raise ValueError(f"Incomplete run for {label}")
        scores[label] = {row["case"]: row for row in data["answers"]}
        if report.setdefault("settings", data["settings"]) != data["settings"]:
            raise ValueError("Runs used different decoding settings")
    counts = {label: {} for label in scores}
    for case in cases:
        row = dict(
            case=case["id"],
            domain=case["domain"],
            turns=case["turns"],
            criterion=case["criterion"],
            results={},
        )
        for label in scores:
            answer = scores[label][case["id"]]
            if hashlib.sha256(answer["reply"].encode()).hexdigest() != answer["sha256"]:
                raise ValueError("Changed answer in capture")
            review = verdict[(case["id"], answer["sha256"])]
            grade = review["grade"]
            if (
                grade not in ("pass", "partial", "fail", "incomplete")
                or (grade == "incomplete") != (answer["finish"] != "stop")
                or not review["reason"].strip()
            ):
                raise ValueError("Invalid semantic review")
            counts[label].setdefault(case["domain"], Counter())[grade] += 1
            row["results"][label] = dict(
                reply=answer["reply"],
                finish=answer["finish"],
                grade=grade,
                reason=review["reason"],
            )
        report["cases"].append(row)
    report["counts"] = counts
    save(folder / ("comparison-" + candidate + ".json"), report)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--suite", choices=SUITES, default="primary")
    arguments = parser.parse_args()
    summarize(arguments.candidate, arguments.baseline, arguments.suite)
