"""OpenAI-compatible localhost endpoint for the separately installed Cardinal checkpoint."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request
import uuid
import torch

from balanced_serve import Handler, ModelServer
from cardinal_profile import chat_messages


def prepare_resident(server, model_id):
    """Warm the installed resident's CUDA path once, before an interactive turn."""
    from training_state import active

    start = time.monotonic()
    try:
        with server.use_lock.request("maintenance"), torch.inference_mode():
            if active(server.training_lock) or server.loaded_id is not None:
                server.resident_warmup = {"phase": "skipped", "model": model_id}
                return
            server.resident_warmup = {"phase": "loading", "model": model_id}
            model = server.acquire_model(model_id)
            try:
                if not server.use_lock.interactive_waiting():
                    from contextlib import closing
                    from cardinal_regulation import AXES

                    model.set_regulation(dict.fromkeys(AXES, 0.0))
                    controls = dict(
                        use_checkpoint_memory=True,
                        player_body=True,
                        conversation_draft=True,
                    )
                    turns = [
                        {"role": "system", "content": "."},
                        {"role": "user", "content": "."},
                    ]
                    with closing(
                        model.decode_social(turns, 2, 0.55, 0.89, 0, {}, controls)
                    ) as pieces:
                        for _ in pieces:
                            if server.use_lock.interactive_waiting():
                                break
                    model.decode_transfers.warm_host_weights(
                        server.use_lock.interactive_waiting
                    )
            finally:
                model.set_regulation(None)
                server.start_timer()
            server.resident_warmup = {
                "phase": "ready",
                "model": model_id,
                "seconds": round(time.monotonic() - start, 3),
            }
    except Exception as exc:
        server.resident_warmup = {
            "phase": "failed",
            "model": model_id,
            "detail": str(exc)[:200],
        }


@contextmanager
def trial_checkpoint(model, name):
    """Evaluate interchangeable learned readouts on the already-loaded fused backbone."""
    import re
    from safetensors.torch import load_file

    if not isinstance(name, str) or not re.fullmatch(r"cardinal-m-[a-z0-9-]+", name):
        raise ValueError("Invalid local research checkpoint name")
    root = model.directory.resolve().parent
    target = (root / name).resolve()
    if target.parent != root or not (target / "config.json").is_file():
        raise ValueError("Unknown local research checkpoint")
    candidate = json.loads((target / "config.json").read_text(encoding="utf8"))
    components = ("expression", "somatic", "pragmatic", "distilled", "experience")
    exempt = {
        "parameters",
        "experience_length",
        *(c + s for c in components for s in ("_weights", "_parameters")),
    }
    if any(
        model.config.get(k) != candidate.get(k)
        for k in (candidate.keys() | model.config.keys()) - exempt
    ):
        raise ValueError("The trial requires a different decoder configuration")
    exempt_files = {
        config.get(c + "_weights")
        for c in components
        for config in (model.config, candidate)
    }
    materialized = (target / "lexical-row-fit.json").is_file() and not (
        model.directory / "readout.q8"
    ).samefile(target / "readout.q8")
    if materialized:
        exempt_files.update(("lexical.json", "readout.q8", "lexical-bias.npy"))
    for original in model.directory.iterdir():
        if original.suffix in (
            ".bin",
            ".npy",
            ".q8",
            ".safetensors",
        ) or original.name in ("lexical.json", "blocks.json", "tokenizer.json"):
            if original.name not in exempt_files and not original.samefile(
                target / original.name
            ):
                raise ValueError(
                    "This trial does not share the serving decoder and tokenizer"
                )
    previous = {c: getattr(model, c) for c in components}
    replacements = {}
    for c in components:
        filename = candidate.get(c + "_weights")
        if filename is None:
            replacements[c] = None
        elif Path(filename).name != filename or Path(filename).suffix != ".safetensors":
            raise ValueError("Invalid weight filename")
        elif model.config.get(c + "_weights") == filename and (
            model.directory / filename
        ).samefile(target / filename):
            replacements[c] = previous[c]
        else:
            replacements[c] = load_file(
                str(target / filename), device=model.device.type
            )
    prior_config = model.config
    try:
        model.config = candidate
        for c, value in replacements.items():
            setattr(model, c, value)
        if materialized:
            from cardinal_lexical_trial import open_rows

            with open_rows(model, target):
                yield
        else:
            yield
    finally:
        model.config = prior_config
        for c, value in previous.items():
            setattr(model, c, value)


def observation_logits(observed, unobserved):
    """Context-aware decoding with a bounded likelihood ratio on plausible tokens."""
    # Both branches use the same checkpoint, neural state and generated prefix.
    # Ignore far-tail tokens whose ratios can be large under two tiny probabilities.
    eligible = observed >= observed.max() - 7.0
    contrast = (observed.log_softmax(-1) - unobserved.log_softmax(-1)).clamp(-4.0, 4.0)
    return observed + torch.where(eligible, 0.75 * contrast, torch.zeros_like(contrast))


class ReplyReadoutProbe:
    """Compare readout distributions at fixed prefixes without rerunning or sampling the transformer."""

    sides = ("without_fly", "without_human")
    positions = (1, 4, 12)

    def __init__(self, model, vectors, full):
        from cardinal_regulation import decoder_direction, validate

        if (
            not isinstance(vectors, dict)
            or set(vectors) != set(self.sides)
            or not isinstance(full, dict)
        ):
            raise ValueError("Expected matched fly and human readout interventions.")
        self.controls = []
        self.samples = {}
        self.stats = None
        original = model.physiology
        try:
            for side in self.sides:
                vector = vectors[side]
                if not isinstance(vector, dict) or set(vector) != set(full):
                    raise ValueError(
                        "Readout interventions must include the same axes as the live state."
                    )
                model.set_physiology(validate(vector))
                self.controls.append(
                    (decoder_direction(model, vector), model.physiology)
                )
        finally:
            model.physiology = original

    def observe(self, model, base_hidden, cache, logits, stats):
        position = stats["completion_tokens"] + 1
        if position not in self.positions or position in self.samples:
            return
        self.stats = stats
        norm = base_hidden.norm(dim=-1, keepdim=True)
        reference = logits.float().softmax(-1)
        original = model.physiology
        distances = []
        try:
            for direction, physiology in self.controls:
                model.physiology = physiology
                alternate = model.readout(base_hidden + norm * direction, cache)
                distance = (reference - alternate.float().softmax(-1)).abs().sum() * 0.5
                distances.append(distance)
        finally:
            model.physiology = original
        self.samples[position] = torch.stack(distances)

    def result(self):
        # EOS can produce a readout at a probe position without contributing a reply token.
        positions = [
            p
            for p in self.samples
            if self.stats and p <= self.stats["completion_tokens"]
        ]
        if not positions:
            return None
        values = torch.stack([self.samples[p] for p in positions]).mean(0)
        if not torch.isfinite(values).all():
            return None
        return {
            "method": "readout_ablation_tv_v1",
            "positions": positions,
            **dict(zip(self.sides, values.clamp(0, 1).tolist())),
        }


CHOICE_LABELS = "ABCDEFGHIJKLMNOP"


def observation_choice(model, logits, options):
    # The plain and space-prefixed spellings sometimes share an ID. Preserve both
    # masses in the score, just as when reducing each option separately.
    tables = getattr(model, "_choice_token_tables", None)
    if tables is None:
        tables = model._choice_token_tables = {}
    key = (len(options), logits.device)
    if key not in tables:
        rows = []
        for label in CHOICE_LABELS[: len(options)]:
            variants = (
                model.tokenizer.encode(label),
                model.tokenizer.encode(" " + label),
            )
            ids = [tokens[0] for tokens in variants if len(tokens) == 1]
            if not ids:
                raise ValueError("The fused tokenizer has no single-token choice label")
            rows.append(ids)
        has_padding = any(len(ids) == 1 for ids in rows)
        indices = torch.tensor(
            [[ids[0], ids[-1]] for ids in rows], device=logits.device
        )
        padding = (
            torch.tensor([[False, len(ids) == 1] for ids in rows], device=logits.device)
            if has_padding
            else None
        )
        tables[key] = (indices, padding)
    indices, padding = tables[key]
    values = logits[indices]
    if padding is not None:
        values.masked_fill_(padding, -torch.inf)
    return options[int(values.logsumexp(1).argmax())]


@torch.inference_mode()
def select_observation(model, messages, options, *, player_waiting=None):
    note = "\nChoose the option that best fits the request and the scene. Reply with its letter.\n"
    note += "\n".join(f"{CHOICE_LABELS[i]}. {line}" for i, line in enumerate(options))
    prompt = [
        *messages[:-1],
        {**messages[-1], "content": messages[-1]["content"] + note},
    ]
    ids = model.prompt(chat_messages(prompt))
    if len(ids) > model.config["context"] - 1:
        raise ValueError("The perceptual choices do not fit the checkpoint context")
    logits = model.prefill(ids, model.new_cache(), player_waiting=player_waiting)
    return None if logits is None else observation_choice(model, logits, options)


class LearningHandler(Handler):
    """Read frozen teacher-forced activations without loading a second GPU checkpoint."""

    def do_POST(self):
        if self.path == "/v1/cardinal/expect-player":
            self.server.use_lock.expect_player()
            self.send_json(200, {"received": True})
            return
        if self.path not in (
            "/v1/cardinal/teaching-states",
            "/v1/cardinal/validate-readout",
            "/v1/cardinal/teaching-memory",
        ):
            return super().do_POST()
        import io
        import numpy as np

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                raise ValueError("Invalid lesson size")
            example = json.loads(self.rfile.read(size))
            key = example["model"]
            if key not in self.server.registry:
                raise ValueError("Unknown checkpoint")
            with self.server.use_lock.request("background"), torch.inference_mode():
                model = self.server.acquire_model(key)
                try:
                    if self.path == "/v1/cardinal/validate-readout":
                        reply = model.validate_readout(
                            example["messages"],
                            example.get("resident_brain"),
                            int(example.get("budget", 32)),
                        )
                        return self.send_json(200, reply)
                    ids = model.prompt(example["messages"])
                    if self.path == "/v1/cardinal/teaching-memory":
                        turns = example["messages"]
                        if (
                            len(turns) != 1
                            or turns[0]["role"] != "system"
                            or len(ids) > 96
                        ):
                            raise ValueError("Expected one short training context")
                        roles = model.lexical["roles"]
                        ids = ids[: -len(roles["assistant"] + roles["gen"])]
                        cache = model.new_cache()
                        model.features(ids, cache)
                        from safetensors.torch import save

                        state = {
                            f"{bank}.{i}.{k}": v.detach().cpu().contiguous()
                            for bank in model.blocks
                            for i, layer in enumerate(cache[bank])
                            for k, v in layer.items()
                            if k != "position"
                        }
                        body = save(state, metadata={"length": str(len(ids))})
                    else:
                        tokens = model.tokenizer.encode(example["answer"]) + [1]
                        if (
                            not ids
                            or len(tokens) > 96
                            or len(ids) + len(tokens) > model.config["context"]
                        ):
                            raise ValueError(
                                "Lesson exceeds the supported sequence length"
                            )
                        native = example.get("native_resident") is True
                        turns = example["messages"]
                        if native:
                            if key != "Cardinal-M" or not example.get("resident_brain"):
                                raise ValueError(
                                    "Native resident capture requires a model and a regulation vector"
                                )
                            turns = chat_messages(
                                turns,
                                profile=model.config.get(
                                    "default_chat_profile", "concise"
                                ),
                            )
                            ids = model.prompt(turns)
                        previous = getattr(model, "resident_context", False)
                        try:
                            model.resident_context = native
                            cache = model.new_cache(turns if native else None)
                        finally:
                            model.resident_context = previous
                        initial = int(cache.get("initial_positions", 0))
                        if initial + len(ids) + len(tokens) > model.config["context"]:
                            raise ValueError(
                                "Teacher turn exceeds the native resident context"
                            )
                        states = model.features(
                            ids + tokens[:-1], cache, all_rows=True
                        )[len(ids) - 1 :]
                        if native:
                            from cardinal_regulation import decoder_direction

                            direction = decoder_direction(
                                model, example["resident_brain"]
                            )
                            states = (
                                states + states.norm(dim=-1, keepdim=True) * direction
                            )
                        data = io.BytesIO()
                        np.savez(
                            data,
                            state=states.cpu().numpy(),
                            tokens=np.asarray(tokens, dtype=np.int32),
                            native_resident=native,
                            initial_positions=initial,
                            checkpoint=model.directory.name,
                        )
                        body = data.getvalue()
                finally:
                    self.server.start_timer()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (KeyError, TypeError, ValueError) as exc:
            self.send_json(400, {"error": str(exc)})


def courtyard_turn(model_id, request):
    if model_id != "Cardinal-M":
        return None
    metadata = request.get("metadata") or {}
    if (
        not isinstance(metadata, dict)
        or metadata.get("cardinal_mode") == "checkpoint"
        or metadata.get("task")
    ):
        return None
    last = request["messages"][-1]
    line = last.get("content")
    if isinstance(line, list):
        if not all(
            isinstance(block, dict) and block.get("type") == "text" for block in line
        ):
            return None
        line = "".join(
            block.get("text", "") for block in line if block.get("type") == "text"
        )
    if last.get("role") != "user" or not isinstance(line, str) or not line.strip():
        return None
    marked = line.lstrip().lower().startswith("[courtyard]")
    # Explicitly framed API/structured work and Open WebUI's background title/tag requests
    # use the ordinary checkpoint. Unadorned messages to this resident use its senses.
    if not marked and (
        request.get("tools")
        or request.get("response_format")
        or any(
            m.get("role") in ("system", "developer") and m.get("content")
            for m in request["messages"]
        )
        or line.lstrip().lower().startswith(("### task", "<chat_history>"))
    ):
        return None
    command = line.lstrip()[len("[courtyard]") :].strip() if marked else line.strip()
    url = "http://127.0.0.1:8084"
    if marked and (not command or command.lower() == "look"):
        with urllib.request.urlopen(url + "/state", timeout=10) as reply:
            state = json.load(reply)
        return state["perception"] + " " + state["sensation"]
    message_id = last.get("id") or (request.get("metadata") or {}).get("message_id")
    turn_id = (
        uuid.uuid5(uuid.NAMESPACE_URL, "cardinal-courtyard:" + str(message_id))
        if message_id
        else uuid.uuid4()
    )
    advance = marked and command.lower() == "step"
    payload = {"id": str(turn_id), "text": command}
    call = urllib.request.Request(
        url + ("/step" if advance else "/talk"),
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(call, timeout=300) as reply:
        action = json.load(reply)["last"]
    if advance:
        return f"Cardinal chose {action['spoken_or_proposed']!r}. The body executed {action['executed']!r}."
    return action["spoken_or_proposed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--variant-directory", type=Path, action="append", default=[])
    p.add_argument("--port", type=int, default=8083)
    p.add_argument("--training-lock", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.directory.resolve()))
    module = importlib.import_module("cardinal_model")
    if Path(module.__file__).resolve().parent != a.directory.resolve():
        raise ValueError("The service must load the installed Cardinal package")
    for folder in a.variant_directory:
        for source in (*a.directory.glob("*.py"), *a.directory.glob("*.cu")):
            if (
                hashlib.sha256(source.read_bytes()).digest()
                != hashlib.sha256((folder / source.name).read_bytes()).digest()
            ):
                raise ValueError(
                    f"Variant {folder} requires different runtime code in {source.name}"
                )
    torch.set_num_threads(8)

    class ChatCardinal(module.Cardinal):
        trial_checkpoint = trial_checkpoint
        select_observation = select_observation

        def __init__(self, folder):
            super().__init__(folder)
            if self.config.get("model_id") == "Cardinal-M":
                self.idle_seconds = 300
            from cardinal_accelerators import configure
            from cardinal_host_weights import DecodeTransfers

            configure(self)
            self.decode_transfers = DecodeTransfers(self)

        def current_regulation(self):
            with urllib.request.urlopen(
                "http://127.0.0.1:8084/brain/control", timeout=3
            ) as response:
                return json.load(response)["regulation"]

        def set_regulation(self, vector):
            from cardinal_regulation import decoder_direction, validate, AXES

            if (
                self.somatic is not None
                and tuple(self.config["somatic_channels"]) != AXES
            ):
                raise ValueError(
                    "Physiological mapping and checkpoint channel order differ"
                )
            self.set_physiology(validate(vector))
            self.brain_direction = decoder_direction(self, vector)
            self.reply_readout_probe = None
            if vector is not None:
                self._brain_metrics = dict(
                    state=vector, passes=0, peak_hidden_shift=0.0
                )

        def set_reply_interventions(self, vectors):
            self.reply_readout_probe = ReplyReadoutProbe(
                self, vectors, self._brain_metrics["state"]
            )

        @property
        def brain_diagnostics(self):
            metrics = getattr(self, "_brain_metrics", None)
            if metrics is not None:
                result = dict(metrics)
                result["peak_hidden_shift"] = float(result["peak_hidden_shift"])
                if self.reply_readout_probe is not None:
                    effect = self.reply_readout_probe.result()
                    if effect is not None:
                        result["reply_effect"] = effect
                return result

        def decode(self, messages, *args, **kwargs):
            return super().decode(
                chat_messages(
                    messages, profile=self.config.get("default_chat_profile", "concise")
                ),
                *args,
                **kwargs,
            )

        @torch.inference_mode()
        def validate_readout(self, messages, regulation, budget):
            from safetensors import safe_open
            from safetensors.torch import load_file

            path = (
                Path(__file__).resolve().parent
                / "artifacts/cardinal-minecraft/conversation-fit/quantized-preview.safetensors"
            )
            if not 1 <= budget <= 72 or not path.is_file():
                raise ValueError("No staged readout or invalid generation budget")
            with safe_open(str(path), framework="pt") as f:
                meta = f.metadata()
            if meta["base"] != self.lexical["validation"]["readout"]["sha256"]:
                raise ValueError("The staged comparison uses another parent")
            old = getattr(self, "brain_direction", None)
            old_body = self.physiology
            try:
                self.set_regulation(regulation)
                self.validation_projection = load_file(
                    str(path), device=self.device.type
                )
                stats = {}
                words = "".join(self.decode(messages, budget, 0, 0.9, 317, stats))
                return dict(
                    reply=words, readout=meta["candidate"], stop=stats.get("stop")
                )
            finally:
                self.validation_projection = None
                self.brain_direction = old
                self.physiology = old_body

        def decode_social(
            self, messages, budget, temperature, top_p, seed, stats, controls
        ):
            from cardinal_dialogue import SocialLogits

            # The standalone checkpoint also supplies the game's spoken head.
            self.social_diagnostics = {
                "turns_with_delta": 0,
                "last_active_rows": 0,
                "readout": "checkpoint",
            }
            self.speech_control = (SocialLogits(self.tokenizer, controls), stats)
            self.resident_context = controls.get("use_checkpoint_memory") is True
            try:
                reference_messages = controls.get("observation_reference_messages")
                if (
                    isinstance(reference_messages, list)
                    and len(reference_messages) == 2
                    and all(
                        isinstance(m, dict)
                        and m.get("role") == role
                        and isinstance(m.get("content"), str)
                        and 0 < len(m["content"]) <= 2048
                        for m, role in zip(reference_messages, ("system", "user"))
                    )
                ):
                    profile = self.config.get("default_chat_profile", "concise")
                    baseline = self.prompt(
                        chat_messages(reference_messages, profile=profile)
                    )
                    prompt_length = len(
                        self.prompt(chat_messages(messages, profile=profile))
                    )
                    if len(baseline) + budget <= self.config["context"]:
                        cache = self.new_cache(reference_messages)
                        for start in range(0, len(baseline), 128):
                            chunk = baseline[start : start + 128]
                            if start + len(chunk) == len(baseline):
                                reference = self.model_logits(
                                    chunk, cache, record=False
                                )
                            else:
                                super().advance_prompt(chunk, cache)
                        self.observation_reference = dict(
                            cache=cache, logits=reference, prompt_left=prompt_length
                        )
                completion = self.decode(
                    messages, budget, temperature, top_p, seed, stats
                )
                try:
                    if not controls.get("first_utterance"):
                        yield from completion
                    else:
                        # A spontaneous opener has room for one complete utterance.
                        # Directed questions and grounded action reports retain their full budget.
                        line = ""
                        for piece in completion:
                            line += piece
                            yield piece
                            end = line.rstrip().rstrip('"”’')
                            if (
                                len(end.split()) >= 3
                                and end.endswith(("?", "!", "."))
                                and (
                                    end.rsplit(" ", 1)[-1].casefold()
                                    not in ("mr.", "mrs.", "ms.", "dr.", "e.g.", "i.e.")
                                )
                            ):
                                stats["stop"] = "stop"
                                break
                finally:
                    completion.close()
            finally:
                self.observation_reference = None
                self.speech_control = None
                self.resident_context = False

        def advance_prompt(self, ids, caches):
            if getattr(self, "brain_probe", False) and not getattr(
                self, "brain_receipt_only", False
            ):
                # The diagnostic endpoint samples the first chunk's vocabulary rows.
                self.forward(ids, caches)
                return
            self.model_logits(ids, caches, distribution=False)
            reference = getattr(self, "observation_reference", None)
            if reference:
                reference["prompt_left"] -= len(ids)

        def model_logits(
            self, ids, caches, *, record=True, distribution=True, **kwargs
        ):
            direction = getattr(self, "brain_direction", None)
            probe_weights = getattr(self, "validation_projection", None)
            if direction is not None or probe_weights is not None or not distribution:
                base_hidden = self.features(ids, caches, **kwargs)
                hidden = base_hidden
                if direction is not None:
                    shift = hidden.norm(dim=-1, keepdim=True) * direction
                    hidden = hidden + shift
                    if record:
                        metrics = self._brain_metrics
                        peak = shift.norm()
                        metrics["peak_hidden_shift"] = (
                            peak
                            if not metrics["passes"]
                            else torch.fmax(metrics["peak_hidden_shift"], peak)
                        )
                        metrics["passes"] += 1
                if not distribution:
                    return None
                logits = self.readout(hidden, caches)
                comparison = getattr(self, "reply_readout_probe", None)
                social = getattr(self, "speech_control", None)
                if (
                    comparison is not None
                    and record
                    and social
                    and probe_weights is None
                ):
                    comparison.observe(self, base_hidden, caches, logits, social[1])
                if probe_weights is not None:
                    logits.index_add_(
                        0, probe_weights["ids"], probe_weights["delta"] @ hidden[0]
                    )
                if (
                    record
                    and getattr(self, "brain_probe", False)
                    and not getattr(self, "brain_receipt_only", False)
                    and self._brain_metrics["passes"] == 1
                ):
                    # A fixed spread of vocabulary rows permits matched-prompt diagnostics.
                    probe = torch.linspace(
                        0, logits.numel() - 1, 128, device=logits.device
                    ).long()
                    self._brain_metrics["first_logits"] = logits[probe].float().tolist()
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite social readout")
            else:
                logits = super().forward(ids, caches, **kwargs)
            return logits

        def forward(self, ids, caches, **kwargs):
            self.decode_transfers.before_decode(ids, caches)
            if (
                self.decode_transfers.trace is not None
                and len(ids) == 1
                and caches["qwen"][0].get("position", 0)
            ):
                with self.decode_transfers.trace_step():
                    logits = self.model_logits(ids, caches, **kwargs)
            else:
                logits = self.model_logits(ids, caches, **kwargs)
            reference = getattr(self, "observation_reference", None)
            if reference:
                if reference["prompt_left"]:
                    reference["prompt_left"] -= len(ids)
                else:
                    reference["logits"] = self.model_logits(
                        ids, reference["cache"], record=False, **kwargs
                    )
                if reference["prompt_left"] == 0:
                    logits = observation_logits(logits, reference["logits"])
            control = getattr(self, "speech_control", None)
            if control:
                control[0].apply(logits, ids, control[1].get("completion_tokens", 0))
            return logits

    with ModelServer(
        a.directory,
        a.port,
        "cuda",
        a.training_lock,
        factory=lambda path, device: ChatCardinal(path),
        variants=a.variant_directory,
        chat_hook=courtyard_turn,
    ) as server:
        server.RequestHandlerClass = LearningHandler
        if "Cardinal-M" in server.registry:
            server.resident_warmup = {"phase": "queued", "model": "Cardinal-M"}
            threading.Thread(
                target=prepare_resident,
                args=(server, "Cardinal-M"),
                name="Resident CUDA warmup",
                daemon=True,
            ).start()
        print(
            f"{', '.join(server.registry)} listening on 127.0.0.1:{a.port}", flush=True
        )
        server.serve_forever()
