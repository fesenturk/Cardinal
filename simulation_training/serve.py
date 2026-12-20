"""Serve a fitted resident or its frozen reference to a local simulator."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

if __package__:
    from .run import digest
else:
    from run import digest


def build_server(run_dir, port, device="auto", *, context_window=None):
    run_dir = Path(run_dir).resolve()
    if (run_dir / "native-profile-fit.json").is_file():
        if __package__:
            from .native_profile import paired_generator
        else:
            from native_profile import paired_generator
        names, fingerprints, generate = paired_generator(run_dir, device)
        return chat_server(port, names, fingerprints, generate)
    if __package__:
        from .hf_backend import load_adapter, _restore
    else:
        from hf_backend import load_adapter, _restore
    report = json.loads((run_dir / "run.json").read_text(encoding="utf8"))
    boundary_name = "turn_boundary.safetensors"
    if (run_dir / "adapter" / boundary_name).is_file() != (
        boundary_name in report["adapter_files"]
    ):
        raise ValueError(
            "The checkpoint has a different learned turn boundary from its training manifest"
        )
    for name, expected in report["adapter_files"].items():
        if digest(run_dir / "adapter" / name) != expected:
            raise ValueError(
                f"The saved adapter differs from the training run at {name}"
            )
    source = (run_dir / Path(report["source"]["directory"])).resolve()
    for name, (size, _, expected) in report["source"]["files"].items():
        path = source / name
        if path.stat().st_size != size or digest(path) != expected:
            raise ValueError(
                f"The source checkpoint differs from the training run at {name}"
            )
    adapter = load_adapter(run_dir / "adapter", device=device, model=source)
    if context_window is not None:
        capacity = getattr(
            adapter.model.config, "max_position_embeddings", adapter.limit
        )
        if not 1 <= context_window <= capacity:
            raise ValueError("Simulator window exceeds the decoder capacity")
        adapter.limit = context_window
    parent = report.get("parent_adapter")
    if parent:
        prior = (run_dir / Path(parent["directory"])).resolve()
        if (
            digest(prior / "adapter_config.json") != parent["config_sha256"]
            or digest(prior / "adapter.safetensors") != parent["weights_sha256"]
        ):
            raise ValueError(
                "The incumbent adapter differs from the parent used for training"
            )
        prior_boundary = prior / "turn_boundary.safetensors"
        if (digest(prior_boundary) if prior_boundary.is_file() else None) != parent.get(
            "boundary_sha256"
        ):
            raise ValueError(
                "The incumbent turn boundary differs from the parent used for training"
            )
    names = (report["resident"] + "-reference", report["resident"])
    weights = {k: v[2] for k, v in report["source"]["files"].items()}
    reference_id = hashlib.sha256(
        json.dumps(weights, sort_keys=True).encode()
    ).hexdigest()
    if parent:
        reference_id = parent["weights_sha256"]
        if parent.get("boundary_sha256"):
            reference_id = hashlib.sha256(
                (
                    reference_id + parent["config_sha256"] + parent["boundary_sha256"]
                ).encode()
            ).hexdigest()
    fingerprints = {names[0]: reference_id, names[1]: digest(run_dir / "run.json")}

    def generate(
        model, messages, state, limit, *, temperature=0.0, top_p=0.95, seed=42
    ):
        compare_parent = parent and model == names[0]
        try:
            if compare_parent:
                _restore(adapter, prior)
            sampling = (
                dict(sampling_seed=seed, temperature=temperature, top_p=top_p)
                if temperature
                else {}
            )
            return adapter.generate_result(
                messages,
                state,
                max_new_tokens=limit,
                adapted=bool(compare_parent or model == names[1]),
                **sampling,
            )
        finally:
            if compare_parent:
                _restore(adapter, run_dir / "adapter")

    return chat_server(port, names, fingerprints, generate)


def chat_server(port, names, fingerprints, generate):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                self.send(
                    200, {"data": [{"id": name, "object": "model"} for name in names]}
                )
            else:
                self.send(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send(404, {"error": "Unknown route"})
            try:
                count = int(self.headers.get("Content-Length", "0"))
                if not 0 < count <= 1024 * 1024:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(count))
                model = data["model"]
                temperature = float(data.get("temperature", 0))
                top_p = float(data.get("top_p", 0.95))
                if (
                    model not in names
                    or data.get("stream")
                    or not 0 <= temperature <= 2
                    or not 0 < top_p <= 1
                ):
                    raise ValueError(
                        "Select a registered nonstreaming resident and valid sampling parameters"
                    )
                messages = data["messages"]
                if (
                    not isinstance(messages, list)
                    or not messages
                    or messages[-1].get("role") != "user"
                    or not all(
                        isinstance(m, dict)
                        and m.get("role") in {"user", "assistant", "system"}
                        and isinstance(m.get("content"), str)
                        for m in messages
                    )
                ):
                    raise ValueError(
                        "Expected text messages ending in a visitor's turn"
                    )
                state = data.get("metadata", {}).get("resident_brain")
                options = (
                    dict(
                        temperature=temperature,
                        top_p=top_p,
                        seed=int(data.get("seed", 42)),
                    )
                    if temperature
                    else {}
                )
                generation = generate(
                    model, messages, state, int(data.get("max_tokens", 48)), **options
                )
                self.send(
                    200,
                    dict(
                        model=model,
                        object="chat.completion",
                        system_fingerprint=fingerprints[model],
                        choices=[
                            dict(
                                index=0,
                                finish_reason=generation["finish_reason"],
                                message=dict(
                                    role="assistant", content=generation["text"]
                                ),
                            )
                        ],
                        usage=dict(completion_tokens=generation["generated_tokens"]),
                    ),
                )
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                self.send(400, {"error": str(exc)})

    # Requests are serialized because reference and candidate share one decoder.
    return HTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    with build_server(args.run, args.port, args.device) as server:
        print(
            f"Resident available at http://127.0.0.1:{server.server_port}/v1",
            flush=True,
        )
        server.serve_forever()
