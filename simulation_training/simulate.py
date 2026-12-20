"""Run a qualified portable checkpoint and its own loopback Minecraft brain together."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from uuid import NAMESPACE_URL, uuid5

from .run import digest
from .serve import build_server

ROOT = Path(__file__).resolve().parents[1]


def identity(bundle):
    native = bundle / "native-profile-fit.json"
    report = json.loads(
        (native if native.is_file() else bundle / "run.json").read_text(encoding="utf8")
    )
    receipt = json.loads((bundle / "qualification.json").read_text(encoding="utf8"))
    original = bundle / "training-origin.json"
    if (
        receipt.get("qualified") is not True
        or not report.get("source_run_sha256")
        or receipt.get("manifest_sha256") != report["source_run_sha256"]
        or (original.is_file() and digest(original) != report["source_run_sha256"])
        or receipt.get("comparison_sha256") != digest(bundle / "comparison.json")
    ):
        raise ValueError(
            "A qualification receipt matching this packaged resident is required"
        )
    return (
        report.get("checkpoint_alias", report["resident"]),
        report["resident"],
        report["source_run_sha256"],
    )


def launch(
    bundle,
    world_python,
    model_port,
    brain_port,
    device,
    window,
    state_dir,
    adult_scenes=False,
):
    alias, name, fingerprint = identity(bundle)
    if model_port == brain_port:
        raise ValueError("Choose different model and bridge ports")
    resident = state_dir or ROOT / "artifacts/residents" / str(
        uuid5(NAMESPACE_URL, fingerprint + "#" + name)
    )
    with build_server(bundle, model_port, device, context_window=window) as provider:
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()
        env = os.environ.copy()
        deps = ROOT / ".python-deps"
        if deps.is_dir():
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(deps), env.get("PYTHONPATH")))
            )
        args = [
            str(world_python),
            str(ROOT / "cardinal_world_serve.py"),
            "--name",
            name,
            "--model",
            alias,
            "--base-url",
            f"http://127.0.0.1:{provider.server_port}/v1",
            "--numeric-brain",
            "--port",
            str(brain_port),
            "--context-window",
            str(window),
            "--state",
            str(resident / "resident.pt"),
            "--bridge-key",
            str(resident / "bridge.key"),
        ]
        if adult_scenes:
            args.append("--adult-scenes")
        try:
            print(
                f"{name} · Minecraft bridge http://127.0.0.1:{brain_port} · private state {resident}",
                flush=True,
            )
            with subprocess.Popen(args, env=env, cwd=ROOT) as child:
                try:
                    return child.wait()
                except KeyboardInterrupt:
                    child.terminate()
                    return child.wait()
        finally:
            provider.shutdown()
            thread.join()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument("--world-python", default=sys.executable)
    cli.add_argument("--model-port", type=int, default=8092)
    cli.add_argument("--brain-port", type=int, default=8094)
    cli.add_argument("--device", default="auto")
    cli.add_argument("--context-window", type=int, default=1024)
    cli.add_argument("--state-dir", type=Path)
    cli.add_argument(
        "--adult-scenes",
        action="store_true",
        help="This simulated resident is an adult and can make private scene decisions",
    )
    args = cli.parse_args()
    raise SystemExit(
        launch(
            args.bundle.resolve(),
            args.world_python,
            args.model_port,
            args.brain_port,
            args.device,
            args.context_window,
            args.state_dir,
            args.adult_scenes,
        )
    )
