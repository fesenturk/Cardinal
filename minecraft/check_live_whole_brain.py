"""Read the real Minecraft brain and compare local Cardinal-M inference under two saved test states."""

import json
import math
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/cardinal-world/connectomes"


def open_probe(request, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            return urlopen(request, timeout=max(1, deadline - time.monotonic()))
        except HTTPError as error:
            if error.code != 503:
                raise
            with error:
                reason = json.load(error)
            if (
                reason.get("error", {}).get("code") != "player_waiting"
                or time.monotonic() >= deadline
            ):
                raise
            time.sleep(0.15)


def served_checkpoint(model):
    with urlopen("http://127.0.0.1:8083/health", timeout=10) as response:
        installed = json.load(response)["directories"][model]
    return checkpoint_fingerprint(Path(installed))


def checkpoint_fingerprint(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf8"))
    lexical = json.loads((directory / "lexical.json").read_text(encoding="utf8"))
    fingerprint = dict(
        directory=str(directory),
        readout_sha256=lexical["validation"]["readout"]["sha256"],
        default_chat_profile=config.get("default_chat_profile", "concise"),
    )
    import hashlib

    for component in ("expression", "somatic", "pragmatic", "distilled", "experience"):
        field = component + "_weights"
        if field in config:
            fingerprint[component + "_sha256"] = hashlib.sha256(
                (directory / config[field]).read_bytes()
            ).hexdigest()
    return fingerprint


def get(route):
    with urlopen("http://127.0.0.1:8084" + route, timeout=12) as f:
        return f.read()


def read_frame():
    data = get("/brain/activity")
    start = 4 + struct.unpack("<I", data[:4])[0]
    meta = json.loads(data[4:start])
    rates = np.frombuffer(data[start:], dtype="<f4")
    if (
        not np.isfinite(rates).all()
        or len(rates) != meta["fly_cells"] + meta["human_regions"]
    ):
        raise ValueError("Incomplete live tissue")
    return dict(
        tick=meta["tick"],
        steps=meta["steps"],
        fly=meta["fly_cells"],
        human=meta["human_regions"],
        connected=meta["connected"],
        brain_step_ms=meta["update_ms"],
        fly_above_0_01=int((rates[: meta["fly_cells"]] > 0.01).sum()),
        regulation=meta["regulation"],
    )


def sample(
    state,
    prompt="A friend has just joined you. In one short sentence, what would you like to do next?",
    *,
    messages=None,
    social=None,
    max_tokens=32,
):
    payload = dict(
        model="Cardinal-M",
        messages=messages or [{"role": "user", "content": prompt}],
        temperature=0,
        seed=77,
        max_tokens=max_tokens,
        stream=False,
        metadata={
            "cardinal_mode": "checkpoint",
            "cardinal_priority": "background",
            "yield_to_player": True,
            "resident_brain": state,
            "brain_probe": True,
        },
    )
    if social is not None:
        payload["metadata"]["resident_speech"] = social
    req = Request(
        "http://127.0.0.1:8083/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with open_probe(req, timeout=260) as f:
        answer = json.load(f)
    diagnostic = answer["resident_brain"]
    if not diagnostic["passes"] or diagnostic["peak_hidden_shift"] <= 0:
        raise RuntimeError("Zero native decoder effect")
    return dict(
        reply=answer["choices"][0]["message"]["content"],
        tokens=answer["usage"]["completion_tokens"],
        passes=diagnostic["passes"],
        peak_hidden_shift=diagnostic["peak_hidden_shift"],
        first_logits=diagnostic["first_logits"],
    )


if __name__ == "__main__":
    proof = json.loads((OUT / "whole-brain-audit.json").read_text())
    first = read_frame()
    time.sleep(1.3)
    second = read_frame()
    assert (
        first["connected"]
        and second["connected"]
        and second["tick"] > first["tick"]
        and second["steps"] > first["steps"]
    )
    assert (
        second["human"] == proof["human_regions"]
        and second["fly"] == proof["fly_cells"]
    )
    result = dict(frames=[first, second], trials={})
    for topic in ("invitation", "impact"):
        state = proof["trials"][topic]["20"]["regulation"]
        result["trials"][topic] = sample(state)
        print(topic, result["trials"][topic]["reply"], flush=True)
    a, b = (
        np.array(result["trials"][k].pop("first_logits"))
        for k in ("invitation", "impact")
    )
    delta = float(np.abs(a - b).max())
    assert math.isfinite(delta) and delta > 1.0e-4
    result.update(compared_first_step_logits=len(a), max_abs_logit_change=delta)
    (OUT / "whole-brain-live.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    print("Matched-prompt maximum logit change", delta, flush=True)
