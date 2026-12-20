"""Evaluate one native checkpoint against the sealed, six-case final conversational check."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

from check_live_whole_brain import checkpoint_fingerprint, open_probe
from evaluate_semantic_release import save


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/cardinal-minecraft/final-native-independent-20261119"
DIGEST = "30986478a7350821b4e4fd89554d75c5c65e25f2d320062e6224e32f9cc15976"
PROVIDER = "http://127.0.0.1:8083"


def evaluate(checkpoint=None, transfer=False, replication=False, extra_fixture=None):
    raw = (OUT / "suite.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Sealed final suite changed")
    suite = json.loads(raw)
    digest = DIGEST
    if transfer or replication or extra_fixture:
        fixture = (
            "perspective_replication.jsonl" if replication else "transfer_holdout.jsonl"
        )
        source = (
            extra_fixture or (ROOT / "simulation_training" / fixture)
        ).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        expected = (
            "9a0a6c596301bfd2bc20615dfc7d830a92c8b231c6672ccd2e7aab57dd60af43"
            if replication
            else "0728af52c1c182ad524f3c15fb746f324bbb61d7f3d71e2a05dece7f97e7f980"
        )
        if not extra_fixture and digest != expected:
            raise ValueError("Frozen independent cases changed")
        physiology = {"warm": "invitation", "guarded": "impact"}
        cases = [json.loads(line) for line in source.splitlines() if line.strip()]
        if not cases or len({row["id"] for row in cases}) != len(cases):
            raise ValueError(
                "A native dialogue fixture requires distinct, nonempty cases"
            )
        if any(
            row.get("state") not in (None, "quiet", "warm", "guarded") for row in cases
        ):
            raise ValueError("Unknown recorded neural state")
        suite["cases"] = [
            dict(
                id=row["id"],
                state=physiology.get(row.get("state"), "quiet"),
                turns=[(m["role"], m["content"]) for m in row["messages"]],
            )
            for row in cases
        ]
    with urlopen(PROVIDER + "/health", timeout=12) as response:
        installed = Path(json.load(response)["directories"]["Cardinal-M"]).resolve()
    name = checkpoint or installed.name
    path = (ROOT / "artifacts" / name).resolve()
    if path.parent != installed.parent or path.name != name:
        raise ValueError(
            "Expected a checkpoint in the local registered model directory"
        )
    fingerprint = checkpoint_fingerprint(path)
    if fingerprint["default_chat_profile"] != "bare":
        raise ValueError("Final check needs the ordinary native bare profile")
    settings = dict(
        suite_sha256=digest,
        checkpoint=fingerprint,
        settings=suite["settings"],
        model="Cardinal-M",
        incumbent_at_start=installed.name,
    )
    suffix = (
        "-" + digest[:12]
        if extra_fixture
        else "-replication"
        if replication
        else "-transfer"
        if transfer
        else ""
    )
    dest = OUT / (name + suffix + ".json")
    report = (
        json.loads(dest.read_text(encoding="utf8"))
        if dest.is_file()
        else {**settings, "answers": []}
    )
    if any(report[key] != value for key, value in settings.items()):
        raise ValueError(
            "Checkpoint, suite or request settings changed since capture started"
        )
    for case in suite["cases"]:
        if any(previous["id"] == case["id"] for previous in report["answers"]):
            continue
        messages = [dict(role=role, content=content) for role, content in case["turns"]]
        state = suite["measurement"]["states"][case["state"]]
        metadata = dict(
            cardinal_mode="checkpoint",
            cardinal_trial_checkpoint=name,
            resident_brain=state,
            cardinal_priority="background",
            yield_to_player=True,
        )
        payload = dict(
            model="Cardinal-M",
            messages=messages,
            metadata=metadata,
            stream=False,
            **{
                key: suite["settings"][key]
                for key in ("temperature", "top_p", "seed", "max_tokens")
            },
        )
        body = json.dumps(payload, ensure_ascii=False).encode("utf8")
        request = Request(
            PROVIDER + "/v1/chat/completions",
            body,
            {"Content-Type": "application/json"},
        )
        started = time.monotonic()
        with open_probe(request, 900) as stream:
            response = json.load(stream)
        if (
            response.get("cardinal_trial_checkpoint") != name
            or response.get("model") != "Cardinal-M"
        ):
            raise ValueError("Private provider did not attest the named checkpoint")
        choice = response["choices"][0]
        reply = choice["message"]["content"]
        report["answers"].append(
            dict(
                id=case["id"],
                reply=reply,
                finish=choice["finish_reason"],
                tokens=response["usage"]["completion_tokens"],
                request_sha256=hashlib.sha256(body).hexdigest(),
                reply_sha256=hashlib.sha256(reply.encode()).hexdigest(),
                seconds=round(time.monotonic() - started, 2),
            )
        )
        save(dest, report)
        print(f"{name}: {len(report['answers'])}/{len(suite['cases'])}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        help="Private candidate directory name; defaults to the registered incumbent",
    )
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument(
        "--transfer",
        action="store_true",
        help="Run the separately frozen transfer cases",
    )
    fixture.add_argument(
        "--replication",
        action="store_true",
        help="Fresh wording including a matched change of authorship",
    )
    fixture.add_argument(
        "--fixture",
        type=Path,
        help="Evaluate a private JSONL dialogue fixture. Its content hash names the resulting report",
    )
    args = parser.parse_args()
    evaluate(args.checkpoint, args.transfer, args.replication, args.fixture)
