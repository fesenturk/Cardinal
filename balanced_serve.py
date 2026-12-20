"""Serve the standalone Quinella checkpoint to Open WebUI on localhost."""

import argparse
from contextlib import contextmanager, ExitStack
import heapq
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import uuid

import torch

from balanced_architecture import Quinella
from training_state import active


MODEL = "quinella-27b"
NAME = "Quinella 27B"
DIRECTORY = Path(__file__).resolve().parent / "artifacts/quinella-27b"


class ForegroundWaiting(Exception):
    """A private, unpublished computation yielded at a model stage boundary."""


class InferenceQueue:
    """Share one decoder, preserving arrival order within each workload."""

    ranks = {"interactive": 0, "initiative": 1, "background": 2, "maintenance": 3}

    def __init__(self):
        self.condition = threading.Condition()
        self.pending = []
        self.sequence = 0
        self.running = None
        self.player_due = 0.0

    def expect_player(self, seconds=3.0):
        with self.condition:
            self.player_due = max(self.player_due, time.monotonic() + seconds)
            self.condition.notify_all()

    @contextmanager
    def request(self, workload):
        rank = self.ranks[workload]
        with self.condition:
            ticket = (rank, self.sequence)
            self.sequence += 1
            heapq.heappush(self.pending, ticket)
            try:
                while True:
                    reserved = (
                        self.player_due - time.monotonic()
                        if rank > self.ranks["interactive"]
                        else 0.0
                    )
                    if (
                        self.running is None
                        and self.pending[0] == ticket
                        and reserved <= 0
                    ):
                        break
                    self.condition.wait(reserved if reserved > 0 else None)
            except BaseException:
                self.pending.remove(ticket)
                heapq.heapify(self.pending)
                self.condition.notify_all()
                raise
            heapq.heappop(self.pending)
            self.running = workload
            if workload == "interactive":
                self.player_due = 0.0
        try:
            yield
        finally:
            with self.condition:
                self.running = None
                self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return {
                "running": self.running,
                "waiting": {
                    kind: sum(rank == r for rank, _ in self.pending)
                    for kind, r in self.ranks.items()
                },
            }

    def interactive_waiting(self):
        with self.condition:
            return time.monotonic() < self.player_due or bool(
                self.pending and self.pending[0][0] == self.ranks["interactive"]
            )

    def higher_priority_waiting(self, workload):
        with self.condition:
            return (
                workload != "interactive" and time.monotonic() < self.player_due
            ) or bool(self.pending and self.pending[0][0] < self.ranks[workload])


class ModelServer(ThreadingHTTPServer):
    def __init__(
        self,
        path,
        port,
        device,
        training_lock=None,
        factory=None,
        variants=(),
        chat_hook=None,
    ):
        self.directory = path
        self.registry = {}
        for folder in (path, *variants):
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            key = config.get("model_id", MODEL)
            if key in self.registry:
                raise ValueError(f"Duplicate checkpoint ID {key}")
            self.registry[key] = (folder, config)
        self.config = next(iter(self.registry.values()))[1]
        self.model_id = self.config.get("model_id", MODEL)
        self.name = self.config.get("display_name", NAME)
        self.training_lock = (
            training_lock or path.resolve().parent / "training.lock.json"
        )
        self.device = device
        self.factory = factory or Quinella
        self.chat_hook = chat_hook
        self.model = None
        self.loaded_id = None
        self.use_lock = InferenceQueue()
        self.idle_timer = None
        self.generation = 0
        super().__init__(("127.0.0.1", port), Handler)

    def release_model(self):
        if self.model is not None:
            cuda = self.model.device.type == "cuda"
            if hasattr(self.model, "decode_transfers"):
                self.model.decode_transfers.close()
            self.model = None
            print(f"Unloaded {self.loaded_id}", flush=True)
            self.loaded_id = None
            if cuda:
                torch.cuda.empty_cache()

    def acquire_model(self, model_id=None):
        model_id = model_id or self.model_id
        folder, _ = self.registry[model_id]
        self.generation += 1
        if self.idle_timer is not None:
            self.idle_timer.cancel()
        if model_id != self.loaded_id:
            self.release_model()
            self.model = self.factory(folder, self.device)
            self.loaded_id = model_id
            print(f"Loaded {model_id} on {self.model.device}", flush=True)
        return self.model

    def start_timer(self):
        self.idle_timer = threading.Timer(
            getattr(self.model, "idle_seconds", 60), self.unload, (self.generation,)
        )
        self.idle_timer.daemon = True
        self.idle_timer.start()

    def unload(self, generation):
        with self.use_lock.request("maintenance"):
            if self.generation == generation:
                self.release_model()


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": self.server.model_id,
                    "parameters": self.server.config["parameters"],
                    "directory": str(self.server.directory),
                    "directories": {
                        key: str(folder)
                        for key, (folder, _) in self.server.registry.items()
                    },
                    "loaded_model": self.server.loaded_id,
                    "inference_queue": self.server.use_lock.snapshot(),
                    "resident_decoder": getattr(
                        self.server.model, "social_diagnostics", None
                    ),
                    "acceleration": self.acceleration_status(),
                    "brain_decoder": getattr(
                        self.server.model, "brain_diagnostics", None
                    ),
                    "training": active(self.server.training_lock),
                    **(
                        {"resident_warmup": self.server.resident_warmup}
                        if hasattr(self.server, "resident_warmup")
                        else {}
                    ),
                },
            )
        elif self.path == "/v1/models":
            self.send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": key,
                            "name": config.get("display_name", key),
                            "object": "model",
                            "owned_by": "local",
                            "context_length": config["context"],
                            "architecture": {
                                "input_modalities": config.get(
                                    "input_modalities", ["text", "image"]
                                ),
                                "output_modalities": ["text"],
                            },
                        }
                        for key, (_, config) in self.server.registry.items()
                    ],
                },
            )
        else:
            self.send_json(
                HTTPStatus.NOT_FOUND, {"error": {"message": "Unknown endpoint"}}
            )

    def acceleration_status(self):
        model = self.server.model
        gates = getattr(model, "gates", None)
        transfers = getattr(model, "decode_transfers", None)
        if gates is None:
            return {
                "backend": "PyTorch",
                "reason": getattr(model, "acceleration_fallback", None),
                **(
                    {"long_decode": transfers.status()} if transfers is not None else {}
                ),
            }
        return {
            "backend": "Axolotl Triton with Unsloth launch cache",
            "calls": gates.calls,
            "fast_launch_entries": len(gates.launch_module._CACHE),
            "calibrated_shapes": sorted(gates.enabled),
            "retained_vectors": sum(len(b.vectors) for b in model.banks.values()),
            "idle_seconds": getattr(model, "idle_seconds", 60),
            "weight_transfers": getattr(model, "transfer_policy", {}),
            "long_decode": transfers.status() if transfers is not None else None,
            "cached_weight_mib": {
                name: round(
                    sum(t.numel() * t.element_size() for t in bank.cache.values())
                    / 2**20,
                    1,
                )
                for name, bank in {**model.banks, "lexicon": model.lex}.items()
            },
        }

    def event(self, payload):
        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
        self.wfile.flush()

    def send_world_reply(self, identity, content, stream):
        if not stream:
            return self.send_json(
                HTTPStatus.OK,
                {
                    **identity,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for delta, finish in (
            ({"role": "assistant", "content": content}, None),
            ({}, "stop"),
        ):
            self.event(
                json.dumps(
                    {
                        **identity,
                        "object": "chat.completion.chunk",
                        "choices": [
                            {"index": 0, "delta": delta, "finish_reason": finish}
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        self.event("[DONE]")

    def do_POST(self):
        if self.path == "/v1/unload":
            self.server.unload(self.server.generation)
            self.send_json(
                HTTPStatus.OK, {"unloaded": True, "model": self.server.model_id}
            )
            return
        if self.path != "/v1/chat/completions":
            self.send_json(
                HTTPStatus.NOT_FOUND, {"error": {"message": "Unknown endpoint"}}
            )
            return
        if active(self.server.training_lock):
            self.send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "error": {
                        "message": f"{self.server.name} is being trained or evaluated on JET. Chat will be available when the current run finishes."
                    }
                },
            )
            return
        sent = False
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 24 * 1024**2:
                raise ValueError("Expected a JSON request up to 24 MiB")
            request = json.loads(self.rfile.read(size))
            selected = request.get("model", self.server.model_id)
            if selected not in self.server.registry or not request.get("messages"):
                raise ValueError(
                    "Select a listed model and supply at least one message"
                )
            _, config = self.server.registry[selected]
            temperature = float(
                request.get("temperature", config.get("temperature", 0))
            )
            top_p = float(request.get("top_p", config.get("top_p", 0.95)))
            budget = int(
                request.get("max_completion_tokens", request.get("max_tokens", 128))
            )
            if not 0 <= temperature <= 2 or not 0 < top_p <= 1 or budget < 1:
                raise ValueError("Invalid temperature, top_p, or token limit")
            seed = int(request.get("seed", 42))
            stream = request.get("stream", False)
            identity = {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "created": int(time.time()),
                "model": selected,
            }
            # A world turn invokes this provider for the resident's actual generation.
            # Dispatch before taking the inference lock so that inner request can run.
            if self.server.chat_hook:
                world_reply = self.server.chat_hook(selected, request)
                if world_reply is not None:
                    self.send_world_reply(identity, world_reply, stream)
                    return
            metadata = request.get("metadata") or {}
            rank = metadata.get("cardinal_priority")
            workload = (
                "background"
                if metadata.get("task")
                else rank
                if rank in ("initiative", "background")
                else "interactive"
            )
            may_yield = (
                workload in ("initiative", "background")
                and metadata.get("yield_to_player") is True
            )
            queued_at = time.perf_counter()
            with self.server.use_lock.request(workload), ExitStack() as trial:
                admitted_at = time.perf_counter()
                model = self.server.acquire_model(selected)
                try:
                    if (
                        may_yield
                        and (
                            not stream
                            or metadata.get("observation_choices") is not None
                        )
                        and hasattr(model, "on_inference_stage")
                    ):

                        def yield_for_chat():
                            if self.server.use_lock.higher_priority_waiting(workload):
                                raise ForegroundWaiting()

                        trial.callback(
                            setattr,
                            model,
                            "on_inference_stage",
                            model.on_inference_stage,
                        )
                        model.on_inference_stage = yield_for_chat
                    if candidate := metadata.get("cardinal_trial_checkpoint"):
                        if (
                            workload != "background"
                            or selected != "Cardinal-M"
                            or not hasattr(model, "trial_checkpoint")
                        ):
                            raise ValueError(
                                "Checkpoint comparisons require a local background resident trial"
                            )
                        trial.enter_context(model.trial_checkpoint(candidate))
                        identity["cardinal_trial_checkpoint"] = candidate
                    if hasattr(model, "set_regulation"):
                        vector = (request.get("metadata") or {}).get("resident_brain")
                        if selected == "Cardinal-M" and vector is None:
                            vector = model.current_regulation()
                        model.set_regulation(
                            vector if selected == "Cardinal-M" else None
                        )
                        model.brain_probe = bool(
                            selected == "Cardinal-M"
                            and (request.get("metadata") or {}).get("brain_probe")
                            is True
                        )
                        model.brain_receipt_only = (
                            model.brain_probe
                            and metadata.get("brain_probe_detail") == "conditioning"
                        )
                        side_vectors = metadata.get("brain_probe_sides")
                        if (
                            side_vectors is not None
                            and model.brain_receipt_only
                            and hasattr(model, "set_reply_interventions")
                        ):
                            model.set_reply_interventions(side_vectors)
                    options = (request.get("metadata") or {}).get("observation_choices")
                    if options is not None:
                        if (
                            selected != "Cardinal-M"
                            or not hasattr(model, "select_observation")
                            or not isinstance(options, list)
                            or not 2 <= len(options) <= 16
                            or not all(
                                isinstance(s, str) and 0 < len(s) <= 480
                                for s in options
                            )
                        ):
                            raise ValueError("Invalid perceptual choices")
                        if may_yield:
                            choice = model.select_observation(
                                request["messages"],
                                options,
                                player_waiting=lambda: (
                                    self.server.use_lock.higher_priority_waiting(
                                        workload
                                    )
                                ),
                            )
                            if choice is None:
                                self.send_json(
                                    HTTPStatus.SERVICE_UNAVAILABLE,
                                    {
                                        "error": {
                                            "code": "player_waiting",
                                            "message": "Player chat interrupted the pending observation choice.",
                                        }
                                    },
                                )
                                return
                        else:
                            choice = model.select_observation(
                                request["messages"], options
                            )
                        self.send_world_reply(identity, choice, stream)
                        return
                    stats = {}
                    perf_result = {}
                    perf_trial = metadata.get("cardinal_decode_trial")
                    if perf_trial is not None:
                        if metadata.get("cardinal_mode") != "checkpoint" or not hasattr(
                            model, "decode_transfers"
                        ):
                            raise ValueError(
                                "Decode benchmarking requires a local checkpoint generation"
                            )
                        trial.enter_context(
                            model.decode_transfers.trial(perf_trial, perf_result)
                        )
                    social = (request.get("metadata") or {}).get("resident_speech")
                    if social is not None:
                        if (
                            selected != "Cardinal-M"
                            or not isinstance(social, dict)
                            or not hasattr(model, "decode_social")
                        ):
                            raise ValueError("Invalid resident speech controls")
                        generated = model.decode_social(
                            request["messages"],
                            budget,
                            temperature,
                            top_p,
                            seed,
                            stats,
                            social,
                        )
                    else:
                        generated = model.decode(
                            request["messages"], budget, temperature, top_p, seed, stats
                        )
                    decode_started = time.perf_counter()
                    first = next(generated, "")
                    first_at = time.perf_counter()

                    def timings():
                        finished_at = time.perf_counter()
                        return {
                            "queue_ms": round((admitted_at - queued_at) * 1000, 1),
                            "setup_ms": round((decode_started - admitted_at) * 1000, 1),
                            "prefill_to_first_token_ms": round(
                                (first_at - decode_started) * 1000, 1
                            ),
                            "first_token_ms": round((first_at - admitted_at) * 1000, 1),
                            "after_first_token_ms": round(
                                (finished_at - first_at) * 1000, 1
                            ),
                            "generation_ms": round(
                                (finished_at - admitted_at) * 1000, 1
                            ),
                            "prompt_tokens": stats["prompt_tokens"],
                            "completion_tokens": stats["completion_tokens"],
                            **(
                                {
                                    "decode_trial": {
                                        **model.decode_transfers.status(),
                                        **perf_result,
                                    }
                                }
                                if perf_trial is not None
                                else {}
                            ),
                        }

                    if stream:
                        self.send_response(HTTPStatus.OK)
                        self.send_header(
                            "Content-Type", "text/event-stream; charset=utf-8"
                        )
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        sent = True

                        def chunk(delta, finish=None):
                            payload = {
                                **identity,
                                "object": "chat.completion.chunk",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": delta,
                                        "finish_reason": finish,
                                    }
                                ],
                            }
                            if finish is not None:
                                payload["timings"] = timings()
                            self.event(json.dumps(payload, ensure_ascii=False))

                        chunk({"role": "assistant", "content": first})
                        for piece in generated:
                            if piece:
                                chunk({"content": piece})
                        chunk({}, stats["stop"])
                        self.event("[DONE]")
                    else:
                        if may_yield:
                            # Only explicitly retryable, unpublished diagnostic generations yield.
                            pieces = [first]
                            for piece in generated:
                                if self.server.use_lock.higher_priority_waiting(
                                    workload
                                ):
                                    generated.close()
                                    self.send_json(
                                        HTTPStatus.SERVICE_UNAVAILABLE,
                                        {
                                            "error": {
                                                "code": "player_waiting",
                                                "message": "Player chat is waiting. Retry this private probe.",
                                            }
                                        },
                                    )
                                    return
                                pieces.append(piece)
                            content = "".join(pieces)
                        else:
                            content = first + "".join(generated)
                        usage = {
                            "prompt_tokens": stats["prompt_tokens"],
                            "completion_tokens": stats["completion_tokens"],
                            "total_tokens": stats["prompt_tokens"]
                            + stats["completion_tokens"],
                        }
                        msg = {"role": "assistant", "content": content}
                        if getattr(model, "brain_probe", False):
                            identity["resident_brain"] = dict(model.brain_diagnostics)
                        self.send_json(
                            HTTPStatus.OK,
                            {
                                **identity,
                                "object": "chat.completion",
                                "usage": usage,
                                "timings": timings(),
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": msg,
                                        "finish_reason": stats["stop"],
                                    }
                                ],
                            },
                        )
                finally:
                    if hasattr(model, "set_regulation"):
                        model.set_regulation(None)
                        model.brain_probe = False
                        model.brain_receipt_only = False
                    generated = model = None
                    self.server.start_timer()
        except ForegroundWaiting:
            self.send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "error": {
                        "code": "player_waiting",
                        "interrupted_at": "model_stage",
                        "message": "Player chat interrupted the unpublished background computation.",
                    }
                },
            )
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except (KeyError, TypeError, ValueError) as error:
            if sent:
                self.event(json.dumps({"error": {"message": str(error)}}))
            else:
                self.send_json(
                    HTTPStatus.BAD_REQUEST, {"error": {"message": str(error)}}
                )
        except Exception as error:
            self.log_error("%s", error)
            payload = {
                "error": {
                    "message": f"{self.server.name} could not finish generation. See the local service log."
                }
            }
            if sent:
                self.event(json.dumps(payload))
            else:
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--training-lock", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    with ModelServer(
        args.directory, args.port, args.device, args.training_lock
    ) as server:
        print(f"{NAME} listening on http://127.0.0.1:{args.port}/v1", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
