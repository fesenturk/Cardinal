"""Exercise the speech reviewer with known observations outside the game world."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from embodied_actions import supported_reply, model_completion


def main(legacy):
    path = (
        ROOT
        / "artifacts/embodied-action-policy"
        / ("evidence-legacy.json" if legacy else "evidence-replay.json")
    )
    trials = [
        ("I can't see it from this side.", "unseen", True),
        ("I can see it right in front of me.", "unseen", False),
        ("I can see it right in front of me.", "seen", True),
        ("Thanks for offering.", "seen", True),
        ("I just ate some. That was delicious.", "seen", False),
    ]
    results = []
    for words, state, wanted in trials:
        trace = []

        def capture(batch):
            result = model_completion(batch)
            trace.append(result)
            return result

        evidence = dict(operation="look", item="cake", result=state, consumed=False)
        accepted = supported_reply(
            words, None, capture if legacy else model_completion, evidence=evidence
        )
        results.append(
            dict(
                draft=words,
                world_state=state,
                expected=wanted,
                accepted=accepted,
                reviewer_output=trace,
            )
        )
        path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
        )
        print(state, accepted, wanted, flush=True)
    if not all(r["accepted"] == r["expected"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true")
    main(parser.parse_args().legacy)
