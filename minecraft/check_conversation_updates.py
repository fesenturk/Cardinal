"""Private first-draft comparison of ordinary and summoned Discord conversation."""

import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardinal_discord_model import DiscordResidentModel


CASES = (
    (
        (
            "Only the wax seal opens the archive. Elin has the wax seal. Noor has the brass coin. Who can open the archive?",
            "Elin",
        ),
        ("They exchange the two objects. Who can open it now?", "Noor"),
    ),
    (
        ("Ravi put the violet cup on the desk. What colour is the cup?", "violet"),
        (
            "Correction: the cup on the desk is amber. What colour should we record?",
            "amber",
        ),
    ),
    (
        (
            "The comet chart is in drawer six. The key to drawer six is in the blue jar. Where is the chart?",
            "six",
        ),
        ("Which container must I open first to get the chart?", "blue jar"),
    ),
)


def run():
    model = DiscordResidentModel()
    profile = model._profile()
    results = []
    for path in ("ordinary", "summoned"):
        for case in CASES:
            history = []
            for question, expected in case:
                history.append(dict(author="Visitor", text=question))
                payload = dict(
                    channel="private-evaluation", direct=True, messages=list(history)
                )
                if path == "summoned":
                    payload["channel_context"] = {"status": "available"}
                try:
                    # Disable redrafts for this measurement only.
                    answer = model._write(
                        profile, {**payload, "first_draft_only": True}, draft=False
                    )
                    error = None
                except RuntimeError as exc:
                    answer, error = None, str(exc)
                row = dict(
                    path=path,
                    question=question,
                    expected=expected,
                    answer=answer,
                    error=error,
                    mentions_expected=bool(
                        re.search(
                            r"\b" + re.escape(expected) + r"\b", answer or "", re.I
                        )
                    ),
                )
                print(json.dumps(row), flush=True)
                if answer:
                    history.append(dict(is_self=True, author="Cardinal", text=answer))
                results.append(row)
    return results


if __name__ == "__main__":
    run()
