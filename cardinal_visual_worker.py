"""Keep the diffusion CUDA runtime isolated from Minecraft and its CPU evidence model."""

import base64
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


class VisualWorker:
    def __init__(self):
        python = ROOT / ".cardinal-accelerators/Scripts/python.exe"
        if not python.is_file():
            raise RuntimeError("Install the local visual CUDA environment")
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        self.proc = subprocess.Popen(
            [str(python), "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            cwd=ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def call(self, **packet):
        self.proc.stdin.write(json.dumps(packet).encode() + b"\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Local visual worker stopped")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        return base64.b64decode(result["bytes"], validate=True)

    def encode(self, description, subject=""):
        raw = self.call(task="encode", description=description, subject=subject)
        return torch.from_numpy(
            np.frombuffer(raw, dtype="<f4").copy().reshape(77, 1024)
        )

    def render(self, measured, seed, field):
        packed = base64.b64encode(measured.numpy().astype("<f4").tobytes()).decode()
        spatial = base64.b64encode(field.numpy().astype("<f4").tobytes()).decode()
        return self.call(task="render", response=packed, seed=seed, field=spatial)

    def generate_input(self, thought, seed):
        """Generate an image stimulus from text. Not invoked by the inverse solver."""
        return self.call(task="stimulus", description=thought, seed=int(seed))

    def close(self):
        if not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        # Closing the pipe also reaches the interpreter behind Windows' venv launcher.
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


def serve():
    with redirect_stdout(sys.stderr):
        from cardinal_open_vision import DiffusionReadout

        decoder = DiffusionReadout()
    for line in sys.stdin.buffer:
        try:
            data = json.loads(line)
            with redirect_stdout(sys.stderr):
                if data["task"] == "stimulus":
                    decoder.keep_sessions = (
                        torch.cuda.is_available()
                        and torch.cuda.mem_get_info()[0] > 5 * 1024**3
                    )
                    cue = decoder.encode(data["description"])
                    raw = decoder.render(
                        cue, int(data["seed"]), torch.zeros(4, 16, 16), size=768
                    )
                elif data["task"] == "encode":
                    raw = (
                        decoder.encode(data["description"], data.get("subject", ""))
                        .numpy()
                        .astype("<f4")
                        .tobytes()
                    )
                elif data["task"] == "render":
                    x = (
                        np.frombuffer(
                            base64.b64decode(data["response"], validate=True),
                            dtype="<f4",
                        )
                        .copy()
                        .reshape(77, 1024)
                    )
                    field = (
                        np.frombuffer(
                            base64.b64decode(data["field"], validate=True), dtype="<f4"
                        )
                        .copy()
                        .reshape(4, 16, 16)
                    )
                    raw = decoder.render(
                        torch.from_numpy(x), int(data["seed"]), torch.from_numpy(field)
                    )
                else:
                    raise ValueError("Unknown visual stage")
            result = {"bytes": base64.b64encode(raw).decode()}
        except Exception as exc:
            result = {"error": str(exc)[:500]}
        sys.stdout.buffer.write(json.dumps(result).encode() + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    # The isolated CUDA runtime wins import resolution. Reuse the project's tokenizer and Pillow.
    sys.path.append(str(ROOT / ".python-deps"))
    serve()
