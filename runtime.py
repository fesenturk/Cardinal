"""Run Quinella checkpoints using the llama.cpp server bundled with Ollama."""

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from breed import ARTIFACTS, BASE_DIGEST, CANDIDATES, ROOT, SOURCES, sha256


CONTEXT = 3072


def engine_directory():
    ollama = shutil.which("ollama")
    if not ollama:
        raise RuntimeError("The Ollama executable is required on PATH")
    return Path(ollama).parent / "lib/ollama"


def ollama_models():
    return Path(os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama/models")))


def base_blob():
    return ollama_models() / "blobs" / f"sha256-{BASE_DIGEST}"


class LocalRuntime:
    def __init__(
        self,
        roles,
        model=None,
        port=0,
        *,
        embeddings=False,
        log=None,
        records=None,
        adapter_directory=None,
    ):
        self.roles = roles
        self.model = model or base_blob()
        self.port = port
        self.log = log or ARTIFACTS / "evaluation" / "llama-server.log"
        self.embeddings = embeddings
        self.ids = {}
        self.process = None
        self.adapter_directory = adapter_directory or ARTIFACTS / "models"
        self.records = records or {}
        if records is None and any(role != "base" for role in roles):
            self.records = json.loads(
                (ARTIFACTS / "birth-manifest.json").read_text(encoding="utf-8")
            )["exports"]

    def __enter__(self):
        native = engine_directory()
        cuda = native / "cuda_v12"
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join((str(cuda), str(native), env["PATH"]))
        env["GGML_BACKEND_PATH"] = str(cuda / "ggml-cuda.dll")
        if not self.port:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                self.port = listener.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        arguments = [
            str(native / "llama-server.exe"),
            "--model",
            str(self.model),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--offline",
            "--no-webui",
            "--no-mmproj",
            "--ctx-size",
            str(CONTEXT),
            "--parallel",
            "4" if self.embeddings else "1",
            "--spec-type",
            "none",
            "--cache-ram",
            "0",
            "--threads",
            "10",
            "--fit-target",
            "2450" if len(self.roles) > 2 else "1024",
        ]
        if self.embeddings:
            arguments.extend(
                ("--embeddings", "--pooling", "last", "--embd-normalize", "-1")
            )
        paths = {}
        for role in self.roles:
            if role == "base":
                continue
            record = self.records[role]
            path = self.adapter_directory / record["file"]
            if sha256(path) != record["sha256"]:
                raise RuntimeError(f"Invalid weight digest for {role}")
            paths[path.resolve()] = role
            arguments.extend(("--lora", str(path)))
        if paths:
            arguments.append("--lora-init-without-apply")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as handle:
            handle.write(f"\nStarting port {self.port} for {self.roles}\n".encode())
            self.process = subprocess.Popen(
                arguments,
                env=env,
                cwd=ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        try:
            self.wait_ready()
            if paths:
                self.ids = {
                    paths[Path(row["path"]).resolve()]: row["id"]
                    for row in self.request("/lora-adapters")
                }
                if set(self.ids) != set(paths.values()):
                    raise RuntimeError("The inference engine loaded different adapters")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)

    def request(self, route, payload=None, timeout=180):
        encoded = json.dumps(payload).encode() if payload is not None else None
        request = Request(
            self.url + route, encoded, {"Content-Type": "application/json"}
        )
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def wait_ready(self):
        deadline = time.monotonic() + 150
        while self.process.poll() is None and time.monotonic() < deadline:
            try:
                if self.request("/health", timeout=2).get("status") == "ok":
                    return
            except (URLError, TimeoutError):
                pass
            time.sleep(0.5)
        raise RuntimeError(f"Local inference engine failed to load. See {self.log}")

    def complete(self, role, prompt, budget, seed, *, scale=1.0):
        adapter = [{"id": self.ids[role], "scale": scale}] if role in self.ids else []
        return self.request(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": budget,
                "temperature": 0.0,
                "seed": seed,
                "lora": adapter,
                "stream": False,
                "cache_prompt": False,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("child", "base", *SOURCES, *CANDIDATES))
    parser.add_argument("prompt")
    parser.add_argument("--system")
    parser.add_argument("--tokens", type=int, default=256)
    arguments = parser.parse_args()
    from evaluate import SEED, template_for_evaluation

    role = arguments.role
    if role == "child":
        role = json.loads(
            (ARTIFACTS / "evaluation/selection.json").read_text(encoding="utf-8")
        )["role"]
    messages = []
    if arguments.system:
        messages.append({"role": "system", "content": arguments.system})
    messages.append({"role": "user", "content": arguments.prompt})
    prompt = template_for_evaluation().render(
        messages=messages, add_generation_prompt=True, enable_thinking=False
    )
    with LocalRuntime((role,)) as runtime:
        print(runtime.complete(role, prompt, arguments.tokens, SEED)["content"].strip())


if __name__ == "__main__":
    main()
