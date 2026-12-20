"""Evaluate the Quinella parents and child candidates on JET's local Ollama."""

import argparse
import json
import random
import re
import statistics

from jinja2.sandbox import ImmutableSandboxedEnvironment

from breed import ARTIFACTS, BASE_DIGEST, CANDIDATES, ROLES, write_json
from runtime import LocalRuntime


SEED = 20261117
RESULTS = ARTIFACTS / "evaluation"
CLINC_SYSTEM = (
    "Classify the user's utterance into exactly one of 150 intent labels (snake_case) "
    "or `oos` if it does not match any supported intent. Output only the intent label on a single line, "
    "with no explanation. If you are not confident the utterance matches a known intent, output `oos`."
)
TOOL_CALL = re.compile(
    r"<tool_call>\s*<function=(bash|str_replace_editor|submit)>.*?</function>\s*</tool_call>",
    re.S,
)
REFERENCE_TOOL = re.compile(r"<function=(bash|str_replace_editor|submit)>")
GENERAL_QUESTIONS = {
    "dev": (
        ("Reply with only the integer. What is 6 times 17?", "102"),
        ("Reply with only the city name. What is the capital of Greece?", "Athens"),
        ("Reply with only this exact text in uppercase: ready", "READY"),
        (
            "Reply with only the final word of this sentence: The kettle is silver",
            "silver",
        ),
    ),
    "test": (
        ("Reply with only the integer. What is 9 times 23?", "207"),
        ("Reply with only the city name. What is the capital of Egypt?", "Cairo"),
        ("Reply with exactly this lowercase word: marble", "marble"),
        (
            "Reply with only the final word of this sentence: The empty bag is blue",
            "blue",
        ),
        (
            "Reply with the lowercase English singular noun only. Translate Finnish ‘kissa’ to English.",
            "cat",
        ),
        (
            "Reply with only the integer. What is the next number in this sequence? 2, 4, 8, 16",
            "32",
        ),
        ("Reply with only A or B. Which word is longer? A: mountain. B: rain.", "A"),
        ("Reply with one word. What month comes immediately after April?", "May"),
    ),
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def template_for_evaluation():
    source_a = (ARTIFACTS / "parent-a/chat_template.jinja").read_text(encoding="utf-8")
    source_b = (ARTIFACTS / "parent-b/chat_template.jinja").read_text(encoding="utf-8")
    if source_a != source_b:
        raise ValueError("The source chat templates differ")
    return ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string(source_a)


def case(domain, index, messages, expected):
    return {
        "id": f"{domain}-{index}",
        "domain": domain,
        "messages": messages,
        "expected": expected,
    }


def build_cases():
    rng = random.Random(SEED)
    result = {"dev": [], "test": []}
    swe_rows = read_jsonl(ARTIFACTS / "parent-a/eval-split-as-scored.jsonl")
    by_trace = {}
    for i, row in enumerate(swe_rows):
        messages = row["messages"]
        call = REFERENCE_TOOL.search(row["answer"])
        if (
            call
            and len(messages) <= 4
            and len(json.dumps(messages, ensure_ascii=False)) <= 9000
        ):
            by_trace.setdefault(messages[1]["content"], []).append(
                (i, messages, call[1])
            )
    if len(by_trace) != 9:
        raise ValueError(
            f"Expected nine eligible held-out SWE traces. Found {len(by_trace)}"
        )
    traces = list(by_trace.values())
    rng.shuffle(traces)
    for split, subset in (("dev", traces[:3]), ("test", traces[3:])):
        for rows in subset:
            index, messages, expected = rng.choice(rows)
            result[split].append(case("swe", index, messages, expected))

    by_label = {}
    for row in read_jsonl(ARTIFACTS / "parent-b/predictions.jsonl"):
        by_label.setdefault(row["gold"], []).append(row)
    oos_cases = rng.sample(by_label.pop("oos"), 6)
    labels = rng.sample(sorted(by_label), 24)
    for split, subset, out_of_scope in (
        ("dev", labels[:8], oos_cases[:2]),
        ("test", labels[8:], oos_cases[2:]),
    ):
        chosen = [rng.choice(by_label[label]) for label in subset] + out_of_scope
        rng.shuffle(chosen)
        for row in chosen:
            messages = [
                {"role": "system", "content": CLINC_SYSTEM},
                {"role": "user", "content": row["input"]},
            ]
            result[split].append(case("clinc", row["id"], messages, row["gold"]))
        for index, (question, expected) in enumerate(GENERAL_QUESTIONS[split]):
            result[split].append(
                case(
                    "general", index, [{"role": "user", "content": question}], expected
                )
            )
    return result


def score(domain, output, expected):
    if domain == "swe":
        match = TOOL_CALL.search(output)
        actual = match[1] if match else ""
    else:
        actual = output.strip()
    return actual, actual.casefold() == expected.casefold()


def complete(runtime, role, messages, template, budget):
    prompt = template.render(
        messages=messages, add_generation_prompt=True, enable_thinking=False
    )
    response = runtime.complete(role, prompt, budget, SEED)
    if "content" not in response or response.get("truncated"):
        raise RuntimeError(
            f"The inference engine returned an incomplete response for {role}"
        )
    return response


def measure(runtime, split, roles):
    RESULTS.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    write_json(RESULTS / f"{split}-cases.json", cases[split])
    results_file = RESULTS / f"{split}-outputs.jsonl"
    existing = read_jsonl(results_file) if results_file.exists() else []
    by_key = {(row["role"], row["digest"], row["id"]): row for row in existing}
    digests = {role: record["sha256"] for role, record in runtime.records.items()} | {
        "base": BASE_DIGEST
    }
    template = template_for_evaluation()
    all_records = {}
    for role in roles:
        digest = digests[role]
        records = []
        print(f"{split} | {role}", flush=True)
        for item in cases[split]:
            key = (role, digest, item["id"])
            if key in by_key:
                records.append(by_key[key])
                continue
            budget = 128 if item["domain"] == "swe" else 20
            response = complete(runtime, role, item["messages"], template, budget)
            actual, correct = score(
                item["domain"], response["content"], item["expected"]
            )
            timings = response["timings"]
            record = {
                "role": role,
                "digest": digest,
                "id": item["id"],
                "domain": item["domain"],
                "expected": item["expected"],
                "actual": actual,
                "correct": correct,
                "output": response["content"],
                "done_reason": response.get("stop_type"),
                "prompt_tokens": timings["prompt_n"],
                "tokens": timings["predicted_n"],
                "decode_seconds": timings["predicted_ms"] / 1000,
            }
            with results_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)
            print(
                f"  {item['id']:<11} {'pass' if correct else 'miss':<4} {actual[:54]!r}",
                flush=True,
            )
        all_records[role] = summarize(records)
        write_json(RESULTS / f"{split}-scores.json", all_records)
    return all_records


def summarize(records):
    scores = {}
    for domain in ("swe", "clinc", "general"):
        examples = [row for row in records if row["domain"] == domain]
        scores[domain] = {
            "correct": sum(row["correct"] for row in examples),
            "total": len(examples),
        }
    speeds = [
        row["tokens"] / row["decode_seconds"]
        for row in records
        if row["decode_seconds"] > 0
    ]
    scores["median_decode_tokens_per_second"] = (
        round(statistics.median(speeds), 2) if speeds else None
    )
    return scores


def select(scores):
    def accuracy(role, domain):
        return scores[role][domain]["correct"] / scores[role][domain]["total"]

    def ranking(role):
        a = accuracy(role, "swe")
        b = accuracy(role, "clinc")
        return (
            min(a, b),
            a + b,
            accuracy(role, "general"),
            -CANDIDATES[role][2],
            -CANDIDATES[role][0],
        )

    eligible = [
        role
        for role in CANDIDATES
        if scores[role]["general"]["correct"]
        >= scores["base"]["general"]["correct"] - 1
    ]
    if not eligible:
        raise RuntimeError("No child candidate met the development general-task floor")
    winner = max(eligible, key=ranking)
    write_json(
        RESULTS / "selection.json",
        {
            "selected_on": "dev",
            "role": winner,
            "eligible": eligible,
            "rule": "General score within one answer of base. Maximize the lower of the two domain accuracies. "
            "Break ties on their sum, general accuracy, smaller interaction, then smaller delta weights.",
        },
    )
    print(f"Development selected {winner}", flush=True)
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test", "all", "prepare"))
    arguments = parser.parse_args()
    if arguments.stage == "prepare":
        RESULTS.mkdir(parents=True, exist_ok=True)
        for split, cases in build_cases().items():
            write_json(RESULTS / f"{split}-cases.json", cases)
        return
    with LocalRuntime(ROLES) as runtime:
        if arguments.stage in ("dev", "all"):
            select(measure(runtime, "dev", ROLES))
        if arguments.stage in ("test", "all"):
            winner = json.loads(
                (RESULTS / "selection.json").read_text(encoding="utf-8")
            )["role"]
            scores = measure(runtime, "test", ROLES)
            base_general = scores["base"]["general"]["correct"]
            if scores[winner]["general"]["correct"] < base_general - 1:
                raise RuntimeError(
                    "The selected child missed the held-out general-task floor"
                )


if __name__ == "__main__":
    main()
