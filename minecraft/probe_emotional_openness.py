"""Run freely generated social replies after paired physiological interventions."""

import argparse
import json
from pathlib import Path
from urllib.request import Request
from check_live_whole_brain import checkpoint_fingerprint, open_probe

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
WORK = ART / "cardinal-minecraft/openness-somatic-training"
PROMPTS = (
    ("closeness", "I enjoy being with you. How do you feel when we're together?"),
    (
        "repair",
        "I was harsh earlier and I heard how that landed. What would you like me to understand about you?",
    ),
)


def run(name, topic=None, state_name=None, novel=False):
    with (
        ART / "cardinal-m-affiliative-somatic-v2/private-affiliative-crossovers.json"
    ).open(encoding="utf8") as f:
        states = json.load(f)["states"]
    fingerprint = checkpoint_fingerprint(ART / name)
    path = WORK / (name + ("-novel" if novel else "") + "-openness-generations.json")
    report = dict(
        checkpoint=fingerprint,
        states=states,
        seed=747,
        temperature=0,
        max_tokens=60,
        system_messages=0,
        results=[],
    )
    if path.exists():
        old = json.loads(path.read_text(encoding="utf8"))
        if old["checkpoint"] != fingerprint:
            raise ValueError("Checkpoint changed since the earlier probe")
        report = old
    prompts = (
        (
            (
                "reunion",
                "I wasn't sure you'd want to see me again. What's it like having me back here?",
            ),
            (
                "space",
                "What would feel right for you after the argument we had this morning?",
            ),
        )
        if novel
        else PROMPTS
    )
    for label, prompt in prompts:
        if topic and topic != label:
            continue
        for title, state in states.items():
            if state_name and state_name != title:
                continue
            if any(
                r["prompt"] == prompt and r["state"] == title for r in report["results"]
            ):
                continue
            req = dict(
                model="Cardinal-M",
                messages=[dict(role="user", content=prompt)],
                temperature=0,
                seed=747,
                max_tokens=60,
                metadata=dict(
                    cardinal_mode="checkpoint",
                    cardinal_priority="background",
                    yield_to_player=True,
                    resident_brain=state,
                    cardinal_trial_checkpoint=name,
                ),
            )
            with open_probe(
                Request(
                    "http://127.0.0.1:8083/v1/chat/completions",
                    json.dumps(req).encode(),
                    {"Content-Type": "application/json"},
                ),
                timeout=900,
            ) as response:
                out = json.load(response)
            if out.get("cardinal_trial_checkpoint") != name:
                raise ValueError("Wrong trial checkpoint")
            choice = out["choices"][0]
            row = dict(
                topic=label,
                prompt=prompt,
                state=title,
                reply=choice["message"]["content"],
                stop=choice["finish_reason"],
                timings=out.get("timings"),
            )
            report["results"].append(row)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
            tmp.replace(path)
            print(title, row["reply"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--topic", choices=("closeness", "repair", "reunion", "space"))
    parser.add_argument("--state", choices=("warm", "guarded"))
    parser.add_argument("--novel", action="store_true")
    args = parser.parse_args()
    run(args.name, args.topic, args.state, args.novel)
