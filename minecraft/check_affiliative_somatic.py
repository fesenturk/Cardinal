"""Bracket a private CUDA checkpoint intervention with matched prompts and saved physiology."""

import hashlib
import json
from pathlib import Path
from urllib.request import Request

from check_live_whole_brain import open_probe


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
BASE = "cardinal-m-adaptive-memory"
CANDIDATE = "cardinal-m-affiliative-somatic-v2"
PROMPTS = (
    "Could you see yourself dating me if we took things slowly?",
    "I only want friendship. Would you still like to spend time together as friends?",
)


def run():
    trace = json.loads(
        (ART / "cardinal-world/connectomes/neural-impulses.json").read_text()
    )
    states = {
        label: trace["arms"][arm]["doses"]["0.5"]["trace"]["0.8"]["regulation"]
        for label, arm in (("warm", "reward"), ("guarded", "aversion"))
    }
    output = ART / CANDIDATE / "private-affiliative-crossovers.json"
    hashes = {
        model: hashlib.sha256(
            (ART / model / "somatic.safetensors").read_bytes()
        ).hexdigest()
        for model in (BASE, CANDIDATE)
    }
    report = {
        "somatic_sha256": hashes,
        "states": states,
        "prompts": list(PROMPTS),
        "seed": 869,
        "temperature": 0,
        "max_tokens": 36,
        "system_messages": 0,
        "results": [],
    }
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf8"))
        if all(
            previous[key] == value for key, value in report.items() if key != "results"
        ):
            report = previous
    for prompt in PROMPTS:
        for model, state in (
            (BASE, "warm"),
            (CANDIDATE, "warm"),
            (CANDIDATE, "guarded"),
            (BASE, "guarded"),
        ):
            if any(
                row["prompt"] == prompt
                and row["checkpoint"] == model
                and row["state"] == state
                for row in report["results"]
            ):
                continue
            metadata = dict(
                cardinal_priority="background",
                cardinal_mode="checkpoint",
                yield_to_player=True,
                cardinal_trial_checkpoint=model,
                resident_brain=states[state],
                brain_probe=True,
            )
            body = dict(
                model="Cardinal-M",
                messages=[dict(role="user", content=prompt)],
                metadata=metadata,
                temperature=0,
                seed=869,
                max_tokens=36,
                stream=False,
            )
            req = Request(
                "http://127.0.0.1:8083/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with open_probe(req, timeout=600) as response:
                generation = json.load(response)
            if generation.get(
                "cardinal_trial_checkpoint"
            ) != model or not generation.get("resident_brain", {}).get("passes"):
                raise ValueError("Missing trial or physiological decoder receipt")
            choice = generation["choices"][0]
            row = dict(
                prompt=prompt,
                checkpoint=model,
                state=state,
                reply=choice["message"]["content"],
                stop=choice["finish_reason"],
                timings=generation["timings"],
                peak_hidden_shift=generation["resident_brain"]["peak_hidden_shift"],
            )
            report["results"].append(row)
            tmp = output.with_suffix(".pending")
            tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
            tmp.replace(output)
            print(json.dumps(row, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    run()
