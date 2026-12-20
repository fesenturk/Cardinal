"""Time the same private checkpoint requests on JET with a fixed brain state and greedy decoding."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8083"
QUESTIONS = ("What is seven plus four?", "What color is fresh snow?")


def completion(question, workload="background"):
    state = dict(valence=0.0, arousal=0.0, affiliation=0.0, exploration=0.0)
    payload = dict(
        model="Cardinal-M",
        messages=[dict(role="user", content=question)],
        temperature=0,
        seed=42,
        max_tokens=10,
        stream=True,
        metadata=dict(
            cardinal_mode="checkpoint", cardinal_priority=workload, resident_brain=state
        ),
    )
    request = Request(
        BASE + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    pieces = []
    arrivals = []
    timings = None
    with urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            packet = json.loads(line[5:])
            if "error" in packet:
                raise RuntimeError(packet["error"])
            choice = packet["choices"][0]
            piece = choice.get("delta", {}).get("content")
            if piece:
                pieces.append(piece)
                arrivals.append(time.perf_counter())
            timings = packet.get("timings", timings)
    end = time.perf_counter()
    return dict(
        question=question,
        seconds=round(end - start, 3),
        reply="".join(pieces),
        first_text_s=round(arrivals[0] - start, 3) if arrivals else None,
        interval_s=round((arrivals[-1] - arrivals[0]) / (len(arrivals) - 1), 4)
        if len(arrivals) > 1
        else None,
        text_chunks=len(pieces),
        server=timings,
    )


def foreground_during_prefill():
    """Measure queue time when a new game turn arrives during unpublished planning."""

    def queue():
        with urlopen(BASE + "/health", timeout=5) as response:
            return json.load(response)["inference_queue"]

    def plan():
        from cardinal_world import INFERENCE_WORKLOAD, checkpoint_request

        token = INFERENCE_WORKLOAD.set("background")
        try:
            scene = "The hall opens onto a stone path. " * 42
            request = checkpoint_request(
                [dict(role="user", content=scene + "Choose a route.")],
                16,
                False,
                speculative=True,
            )
            try:
                with urlopen(request, timeout=180) as response:
                    return {"status": response.status}
            except HTTPError as exc:
                with exc:
                    return {"status": exc.code, **json.load(exc)["error"]}
        finally:
            INFERENCE_WORKLOAD.reset(token)

    with ThreadPoolExecutor(1) as pool:
        deadline = time.monotonic() + 160
        while queue()["running"] is not None:
            if time.monotonic() > deadline:
                raise RuntimeError("No idle interval for the controlled trial")
            time.sleep(0.1)
        job = pool.submit(plan)
        while True:
            snapshot = queue()
            if snapshot["running"] == "background":
                break
            if job.done() or time.monotonic() > deadline:
                raise RuntimeError("The private plan was never admitted")
            time.sleep(0.05)
        # Give the request time to start its prompt, then submit a normal player turn.
        time.sleep(0.4)
        reply = completion(QUESTIONS[0], "interactive")
        interrupted = job.result()
    if interrupted.get("interrupted_at") != "model_stage":
        raise RuntimeError(
            f"The measured plan did not yield within the model: {interrupted}"
        )
    return dict(queue_at_submission=snapshot, background=interrupted, foreground=reply)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "baseline",
            "accelerated",
            "serving-before",
            "serving-after",
            "resident-release",
            "foreground-release",
            "foreground-amid-research",
            "foreground-during-prefill",
        ),
    )
    args = parser.parse_args()
    if args.phase == "foreground-during-prefill":
        result = foreground_during_prefill()
        path = ROOT / "artifacts/cardinal-performance/foreground-during-prefill.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf8")
        print(json.dumps(result))
        sys.exit(0)
    if args.phase == "foreground-amid-research":
        with urlopen(BASE + "/health", timeout=5) as response:
            health = json.load(response)
        queue = health.get("inference_queue", {})
        if queue.get("running") != "background":
            raise RuntimeError("A background inference must be running for this test")
        result = dict(
            queue_at_submission=queue,
            result=completion(QUESTIONS[0], "interactive"),
            directory=health["directories"]["Cardinal-M"],
        )
        (
            ROOT / "artifacts/cardinal-performance/foreground-amid-research.json"
        ).write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
        sys.exit(0)
    workload = "interactive" if args.phase == "foreground-release" else "background"
    warmup = completion("Hello.", workload)
    rows = []
    for q in (*QUESTIONS, *reversed(QUESTIONS)):
        row = completion(q, workload)
        rows.append(row)
        print(row, flush=True)
    with urlopen(BASE + "/health", timeout=10) as response:
        health = json.load(response)
    report = dict(
        phase=args.phase,
        workload=workload,
        warmup=warmup,
        results=rows,
        median_s=statistics.median(r["seconds"] for r in rows),
        acceleration=health.get("acceleration"),
        directory=health["directories"]["Cardinal-M"],
    )
    directory = ROOT / "artifacts/cardinal-performance"
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / (args.phase + "-latency.json")
    staging = dest.with_suffix(".pending")
    staging.write_text(json.dumps(report, indent=2), encoding="utf8")
    staging.replace(dest)
    print("Median warmed request, seconds", report["median_s"], flush=True)
