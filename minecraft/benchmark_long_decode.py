"""Replay matched lengthy turns through the resident service and time actual streamed text."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen

from cardinal_regulation import AXES


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts/cardinal-performance"
SERVICE = "http://127.0.0.1:8083"
CASES = {
    "route": [
        {
            "role": "system",
            "content": "You are Cardinal. You're inside a stone house with a porch and a garden. You're talking to a friend.",
        },
        {
            "role": "user",
            "content": "Walk me through what you would do if we got back after dark and the path and house were flooded. Explain the order and why in several sentences.",
        },
    ],
    "bridge": [
        {
            "role": "system",
            "content": "You are Cardinal. The two of you are planning a bridge between a garden and a stone house. Your friend cares about the decisions as well as the result.",
        },
        {
            "role": "user",
            "content": "There's a river between the house and the garden. The north bank is high and rocky. The south bank is low and muddy. There's a lantern near the old oak. We have stone, oak planks and a single boat. I'd like us to be able to walk across after sunset without losing our way.",
        },
        {
            "role": "assistant",
            "content": "I'd start at the rocky bank so we have something solid to build on.",
        },
        {
            "role": "user",
            "content": "Tell me how we could build it together, where you'd put the lantern and what we would do if the river rose. Give me the whole plan in your own words.",
        },
    ],
}


def replay(
    name,
    model="Cardinal-M",
    *,
    mode=None,
    trace=False,
    tokens=128,
    recurrent=None,
    prefill_group=None,
    weight_pool=False,
):
    senses = dict.fromkeys(AXES, 0.12)
    senses.update(affiliation=0.4, curiosity=0.65)
    controls = dict(
        seed=317, use_checkpoint_memory=False, player_body=True, conversation_draft=True
    )
    payload = dict(
        model=model,
        messages=CASES[name],
        temperature=0 if name == "route" else 0.55,
        top_p=0.89,
        seed=317,
        max_tokens=tokens,
        stream=True,
        metadata=dict(
            cardinal_mode="checkpoint",
            cardinal_priority="interactive",
            resident_brain=senses,
            resident_speech=controls,
        ),
    )
    if model != "Cardinal-M":
        del (
            payload["metadata"]["resident_speech"],
            payload["metadata"]["resident_brain"],
        )
    request_hash = hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        mode
        or trace
        or recurrent is not None
        or prefill_group is not None
        or weight_pool
    ):
        options = {"trace": trace}
        if mode:
            options["mode"] = mode
        if recurrent is not None:
            options["recurrent"] = recurrent
        if prefill_group is not None:
            options["prefill_group"] = prefill_group
        if weight_pool:
            options["weight_pool"] = True
        payload["metadata"]["cardinal_decode_trial"] = options
    data = json.dumps(payload, separators=(",", ":")).encode()
    request = Request(
        SERVICE + "/v1/chat/completions", data, {"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    pieces, times = [], []
    timings = reason = None
    with urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            packet = json.loads(line[5:])
            if "error" in packet:
                raise RuntimeError(packet["error"])
            choice = packet["choices"][0]
            if piece := choice["delta"].get("content"):
                pieces.append(piece)
                times.append(time.perf_counter())
            if choice.get("finish_reason"):
                reason, timings = choice["finish_reason"], packet["timings"]
    if not timings or len(times) < 2:
        raise RuntimeError("The service did not stream a measurable reply")
    intervals = [b - a for a, b in zip(times, times[1:])]
    text = "".join(pieces)
    return dict(
        case=name,
        request_sha256=request_hash,
        text=text,
        stop=reason,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        wall_s=round(time.perf_counter() - start, 3),
        first_text_s=round(times[0] - start, 3),
        median_text_interval_s=round(statistics.median(intervals), 4),
        decode_tokens_per_s=round(
            (timings["completion_tokens"] - 1)
            / ((timings["generation_ms"] - timings["first_token_ms"]) / 1000),
            3,
        ),
        timings=timings,
    )


def promote(label):
    import torch

    baseline = json.loads((DEST / "long-decode-before.json").read_text(encoding="utf8"))
    trial = json.loads((DEST / f"long-decode-{label}.json").read_text(encoding="utf8"))
    if baseline["checkpoint"] != trial["checkpoint"]:
        raise ValueError("Checkpoint paths differ")

    def cases(report):
        rows = {c["case"]: c for c in report["cases"]}
        if (
            len(rows) != len(CASES)
            or set(rows) != set(CASES)
            or len(rows) != len(report["cases"])
        ):
            raise ValueError("Every long replay must have exactly one measured result")
        return rows

    originals, candidates = cases(baseline), cases(trial)
    modes = set()
    scans = set()
    groups = set()
    pools = set()
    for name, tested in candidates.items():
        old = originals[name]
        if (
            any(
                tested[k] != old[k]
                for k in ("request_sha256", "text", "text_sha256", "stop")
            )
            or hashlib.sha256(tested["text"].encode()).hexdigest()
            != tested["text_sha256"]
            or any(
                tested["timings"][k] != old["timings"][k]
                for k in ("prompt_tokens", "completion_tokens")
            )
            or tested["wall_s"] >= old["wall_s"]
            or tested["decode_tokens_per_s"] <= old["decode_tokens_per_s"]
        ):
            raise ValueError(
                f"Output equivalence or latency comparison failed for {name}"
            )
        run = tested["timings"]["decode_trial"]
        modes.add(run["mode"])
        scans.add(run["recurrent_scan"])
        groups.add(run.get("prefill_group", 0))
        pools.add(run.get("weight_pool", False))
        if run["registration_error"] is not None or (
            run["recurrent_scan"] and not run["recurrent_verified"]
        ):
            raise ValueError(f"Unverified acceleration for {name}")
    if len(modes) != 1 or len(scans) != 1 or len(groups) != 1 or len(pools) != 1:
        raise ValueError("The candidate must use the same policy across cases")
    mode, scan = modes.pop(), scans.pop()
    if scan:
        check = json.loads((DEST / "recurrent-scan.json").read_text(encoding="utf8"))
        digest = hashlib.sha256((ROOT / "cardinal_kernels.cu").read_bytes()).hexdigest()
        if (
            check["kernel_sha256"] != digest
            or check["gpu"] != torch.cuda.get_device_name()
            or check["torch"] != str(torch.__version__)
            or not check["cases"]
            or not all(c["identical_bits"] for c in check["cases"])
        ):
            raise ValueError("The installed CUDA kernel needs its own FP32 validation")
    group = groups.pop()
    if group:
        expert = json.loads((DEST / "expert-prefill.json").read_text(encoding="utf8"))
        if (
            expert["group"] != group
            or expert["torch"] != str(torch.__version__)
            or expert["gpu"] != torch.cuda.get_device_name()
            or not expert["cases"]
            or not all(c["identical_bits"] for c in expert["cases"])
        ):
            raise ValueError(
                "The grouped expert path needs a matching numerical validation"
            )
    policy = dict(
        validated=True,
        mode=mode,
        recurrent_scan=scan,
        prefill_group=group,
        weight_pool=pools.pop(),
        registration_limit_mib=8192,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        benchmark=label,
    )
    path = DEST / "long-decode-policy.json"
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(policy, indent=2), encoding="utf8")
    tmp.replace(path)
    print(json.dumps(policy))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--model", default="Cardinal-M")
    parser.add_argument(
        "--mode", choices=("stock", "registered", "trim", "registered_trim")
    )
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument(
        "--recurrent", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--prefill-group", type=int, choices=(0, 4))
    parser.add_argument(
        "--weight-pool",
        action="store_true",
        help="Isolate persistent allocations for a fresh checkpoint.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Validate an existing replay against the baseline and enable its measured settings.",
    )
    args = parser.parse_args()
    if not args.label.replace("-", "").isalnum() or not 3 <= args.tokens <= 512:
        parser.error(
            "Use a short alphanumeric label and a token budget between 3 and 512."
        )
    if args.promote:
        promote(args.label)
        return
    path = DEST / f"long-decode-{args.label}.json"
    rows = []
    with urlopen(SERVICE + "/health", timeout=10) as response:
        health = json.load(response)
    for name in args.cases:
        row = replay(
            name,
            args.model,
            mode=args.mode,
            trace=args.trace,
            tokens=args.tokens,
            recurrent=args.recurrent,
            prefill_group=args.prefill_group,
            weight_pool=args.weight_pool,
        )
        rows.append(row)
        report = dict(checkpoint=health["directories"][args.model], cases=rows)
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
        tmp.replace(path)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("text", "request_sha256", "text_sha256")
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
