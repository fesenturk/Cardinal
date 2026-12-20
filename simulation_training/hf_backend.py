"""Offline, response-scored preference training for local Hugging Face causal decoders."""

import hashlib
from contextvars import ContextVar
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

STATE_KEYS = (
    "valence",
    "arousal",
    "affiliation",
    "exploration",
    "nociception",
    "irritability",
    "joy",
    "happiness",
    "sadness",
    "fear",
    "disgust",
    "surprise",
    "warmth",
    "curiosity",
)
TARGETS = ("q_proj", "v_proj", "c_attn", "query_key_value", "qkv_proj", "Wqkv")
_ADAPTED = ContextVar("hf_preference_adapter_active", default=True)
_BOUNDARY_ACTIVE = ContextVar("hf_turn_boundary_active", default=True)


class LowRankProjection(nn.Module):
    def __init__(self, original, rank, alpha):
        super().__init__()
        self.original = original
        if isinstance(original, nn.Linear):
            inputs, outputs = original.in_features, original.out_features
        elif type(original).__name__ == "Conv1D" and type(
            original
        ).__module__.startswith("transformers."):
            inputs, outputs = original.weight.shape
        else:
            raise ValueError(f"Unsupported target projection {type(original).__name__}")
        self.down = nn.Linear(inputs, rank, bias=False, device=original.weight.device)
        self.up = nn.Linear(rank, outputs, bias=False, device=original.weight.device)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        base = self.original(x)
        if not _ADAPTED.get():
            return base
        change = self.up(self.down(x.to(self.down.weight.dtype))) * self.scale
        return base + change.to(base.dtype)


def _state(values, device):
    values = values or {}
    if not isinstance(values, dict) or set(values).difference(STATE_KEYS):
        raise ValueError(
            f"State must be a mapping using the recorded channels {STATE_KEYS}"
        )
    vector = torch.tensor(
        [float(values.get(key, 0.0)) for key in STATE_KEYS],
        dtype=torch.float32,
        device=device,
    )
    if not torch.isfinite(vector).all():
        raise ValueError("State channels must be finite")
    return vector


class Adapter:
    def __init__(self, config):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = dict(config)
        self.retained_base = False
        directory = Path(config["model"]).resolve()
        if not directory.is_dir():
            raise ValueError(
                "model must name a local Hugging Face checkpoint directory"
            )
        self.config["model"] = str(directory)
        device = config.get("device", "cpu")
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        if config.get("chat_template"):
            self.tokenizer.chat_template = config["chat_template"]
        if not self.tokenizer.chat_template:
            raise ValueError(
                "The tokenizer needs its model's chat_template, supplied locally or in config"
            )
        dtype = config.get("dtype", "auto")
        dtypes = {
            "auto": "auto",
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        if dtype not in dtypes:
            raise ValueError(f"Unsupported model dtype {dtype}")
        self.model = AutoModelForCausalLM.from_pretrained(
            directory,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=dtypes[dtype],
        ).to(self.device)
        self.model.eval().requires_grad_(False)
        if (
            self.model.config.is_encoder_decoder
            or self.model.get_output_embeddings() is None
        ):
            raise ValueError(
                f"Expected a decoder-only causal LM, received {type(self.model).__name__}"
            )
        self.embedding = self.model.get_input_embeddings()
        rank = int(config.get("rank", 8))
        self.limit = int(config.get("max_length", 512))
        self.state_tokens = int(config.get("state_tokens", 2))
        model_limit = getattr(self.model.config, "max_position_embeddings", None)
        if (
            rank < 1
            or self.state_tokens < 0
            or self.limit < self.state_tokens + 3
            or (model_limit and self.limit > model_limit)
        ):
            raise ValueError(
                f"Invalid rank, state_tokens, or max_length for model context {model_limit}"
            )
        selected = config.get("target_modules", TARGETS)
        if isinstance(selected, str) or not selected:
            raise ValueError(
                "target_modules must be a nonempty list of projection names"
            )
        alpha = float(config.get("alpha", 2 * rank))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        self.layers = {}
        for name, module in list(self.model.named_modules()):
            if name.split(".")[-1] in selected:
                layer = LowRankProjection(module, rank, alpha)
                self.model.set_submodule(name, layer)
                self.layers[name] = layer
        if not self.layers:
            raise ValueError(
                f"No supported projections {list(selected)} found in {type(self.model).__name__}; specify target_modules"
            )
        self.physiology = None
        if self.state_tokens:
            width = self.embedding.weight.shape[1]
            self.physiology = nn.Linear(
                len(STATE_KEYS),
                self.state_tokens * width,
                bias=False,
                device=self.device,
            )
            nn.init.normal_(
                self.physiology.weight,
                std=float(getattr(self.model.config, "initializer_range", 0.02)),
            )
        self.boundary = None
        self._boundary_handle = None

    def set_turn_boundary(self, tensors):
        """Install a fitted logit residual on the model's actual end-of-turn IDs."""
        if self._boundary_handle is not None:
            self._boundary_handle.remove()
            self._boundary_handle = None
        self.boundary = None
        if tensors is None:
            return
        ids, weight, bias = (
            tensors[k].to(self.device) for k in ("ids", "weight", "bias")
        )
        eos = self.model.generation_config.eos_token_id
        allowed = set(eos if isinstance(eos, (tuple, list)) else [eos]) | {
            self.tokenizer.eos_token_id
        }
        projection = self.model.get_output_embeddings()
        if (
            ids.ndim != 1
            or not ids.numel()
            or ids.dtype != torch.long
            or len(set(ids.tolist())) != ids.numel()
            or not set(ids.tolist()).issubset(allowed)
            or weight.shape != (ids.numel(), projection.weight.shape[-1])
            or bias.shape != ids.shape
            or weight.dtype != torch.float32
            or bias.dtype != torch.float32
            or not torch.isfinite(weight).all()
            or not torch.isfinite(bias).all()
        ):
            raise ValueError(
                "Invalid learned turn-boundary tensors for the local tokenizer or output projection"
            )
        self.boundary = (ids, weight, bias)

        def add_boundary(module, inputs, output):
            if not _BOUNDARY_ACTIVE.get():
                return output
            shift = F.linear(inputs[0].float(), weight, bias).to(output.dtype)
            return output.index_add(-1, ids, shift)

        self._boundary_handle = projection.register_forward_hook(add_boundary)

    def parameters(self):
        params = {
            f"{name}.{which}": getattr(layer, which).weight
            for name, layer in self.layers.items()
            for which in ("down", "up")
        }
        if self.physiology is not None:
            params["numeric_state.weight"] = self.physiology.weight
        return params

    def tokens(self, messages, generation):
        if not messages or messages[-1].get("role") != (
            "user" if generation else "assistant"
        ):
            raise ValueError(
                "Expected a visitor question followed, when scoring, by the assistant response"
            )
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=generation, return_dict=False
        )
        return list(ids)

    def input_vectors(self, ids, state):
        text = self.embedding(torch.tensor([ids], device=self.device))
        vector = _state(state, self.device)
        if not torch.any(vector):
            return text
        if self.physiology is None:
            raise ValueError(
                "A nonzero state requires a numerical soft-prefix adapter (state_tokens > 0)"
            )
        prefix = (
            self.physiology(vector).reshape(1, self.state_tokens, -1).to(text.dtype)
        )
        return torch.cat((prefix, text), dim=1)

    def _forward(self, adapted, **inputs):
        flag = _ADAPTED.set(adapted and not self.retained_base)
        boundary = _BOUNDARY_ACTIVE.set(adapted)
        try:
            return self.model(**inputs)
        finally:
            _BOUNDARY_ACTIVE.reset(boundary)
            _ADAPTED.reset(flag)

    def _logits(self, ids, state, adapted=True):
        return self._forward(
            adapted,
            inputs_embeds=self.input_vectors(
                ids, state if adapted and not self.retained_base else None
            ),
            use_cache=False,
        ).logits[0]

    def encode_pair(self, row):
        messages = row["messages"]
        prompt = self.tokens(messages, True)
        answers = []
        for key in ("chosen", "rejected"):
            response = row[key]
            if not isinstance(response, str) or not response.strip():
                raise ValueError(f"Empty {key} response")
            full = self.tokens(
                [*messages, {"role": "assistant", "content": response}], False
            )
            if full[: len(prompt)] != prompt or len(full) == len(prompt):
                raise ValueError(
                    "Model chat template's generation prompt is not a token prefix of the answered dialogue; response boundaries are ambiguous"
                )
            answers.append(full[len(prompt) :])
        if answers[0] == answers[1]:
            raise ValueError("Chosen and rejected continuations are token-identical")
        state = row.get("state")
        reserved = self.state_tokens if torch.any(_state(state, self.device)) else 0
        room = self.limit - max(map(len, answers)) - reserved
        if room < 1:
            raise ValueError(
                "A full response exceeds max_length; increase the context limit"
            )
        return prompt[-room:], answers, state

    def stop_ids(self):
        eos = self.model.generation_config.eos_token_id
        tokens = eos if isinstance(eos, (list, tuple)) else [eos]
        return {
            int(token)
            for token in [*tokens, self.tokenizer.eos_token_id]
            if token is not None
        }

    def preferred_end_positions(self, messages, answer):
        # Only the template's shared trailing decoration is eligible. This also excludes a
        # literal end marker quoted inside the preferred answer or earlier in the dialogue.
        empty = self.tokens([*messages, {"role": "assistant", "content": ""}], False)
        shared = 0
        for actual, closing in zip(reversed(answer), reversed(empty)):
            if actual != closing:
                break
            shared += 1
        stop_ids = self.stop_ids()
        return [
            i for i in range(len(answer) - shared, len(answer)) if answer[i] in stop_ids
        ]

    def score_terms(self, pair, adapted=True, preferred_ends=()):
        prompt, answers, state = pair
        result = []
        turn_end_nll = None
        for index, answer in enumerate(answers):
            # Causal prediction starts one position before the first response token.
            logits = self._logits(prompt + answer, state, adapted)[
                -len(answer) - 1 : -1
            ].float()
            target = torch.tensor(answer, device=self.device)
            result.append(-F.cross_entropy(logits, target, reduction="mean"))
            if index == 0 and preferred_ends:
                turn_end_nll = F.cross_entropy(
                    logits[preferred_ends], target[preferred_ends], reduction="mean"
                )
        return torch.stack(result), turn_end_nll

    def scores(self, pair, adapted=True):
        return self.score_terms(pair, adapted)[0]

    @torch.no_grad()
    def next_logits(self, messages, state=None, adapted=True):
        room = self.limit - (
            self.state_tokens
            if adapted
            and not self.retained_base
            and torch.any(_state(state, self.device))
            else 0
        )
        return (
            self._logits(self.tokens(messages, True)[-room:], state, adapted)[-1]
            .float()
            .cpu()
        )

    @torch.no_grad()
    def generate_result(
        self,
        messages,
        state=None,
        max_new_tokens=48,
        adapted=True,
        *,
        use_cache=True,
        sampling_seed=None,
        temperature=0.85,
        top_p=1.0,
    ):
        conditioned = adapted and not self.retained_base
        prompt = self.tokens(messages, True)
        reserved = (
            self.state_tokens
            if conditioned and torch.any(_state(state, self.device))
            else 0
        )
        room = self.limit - reserved - int(max_new_tokens)
        if room < 1 or max_new_tokens < 1:
            raise ValueError("Generation budget does not fit max_length")
        ids = prompt[-room:]
        stops = self.stop_ids()
        generated = []
        finish = "length"
        cached = use_cache and self.model.config.model_type in ("llama", "gpt2")
        past = None
        rng = (
            None
            if sampling_seed is None
            else torch.Generator(device=self.device).manual_seed(sampling_seed)
        )
        for position in range(max_new_tokens):
            if cached:
                if past is None:
                    result = self._forward(
                        adapted,
                        inputs_embeds=self.input_vectors(
                            ids, state if conditioned else None
                        ),
                        use_cache=True,
                    )
                else:
                    result = self._forward(
                        adapted,
                        input_ids=torch.tensor([[generated[-1]]], device=self.device),
                        past_key_values=past,
                        use_cache=True,
                    )
                scores = result.logits[0, -1]
                past = result.past_key_values
                cached = past is not None
            else:
                scores = self._logits(ids + generated, state, adapted)[-1]
            if rng is None:
                token = int(scores.argmax())
            else:
                logits, ids_top = scores.float().topk(min(48, len(scores)))
                probs = (logits / temperature).softmax(0)
                probs.masked_fill_(probs.cumsum(0) - probs >= top_p, 0)
                token = int(ids_top[torch.multinomial(probs, 1, generator=rng)].item())
            if token in stops:
                finish = "stop"
                break
            generated.append(token)
        return dict(
            text=self.tokenizer.decode(generated, skip_special_tokens=True),
            generated_tokens=position + 1,
            finish_reason=finish,
        )

    def generate(self, messages, state=None, max_new_tokens=48, adapted=True):
        return self.generate_result(messages, state, max_new_tokens, adapted)["text"]


def _restore(adapter, path):
    from safetensors.torch import load_file

    weights = load_file(str(Path(path) / "adapter.safetensors"))
    parameters = adapter.parameters()
    if weights.keys() != parameters.keys():
        raise ValueError("Saved adapter target names differ from the local model")
    with torch.no_grad():
        for key, value in parameters.items():
            if weights[key].shape != value.shape:
                raise ValueError(f"Saved adapter shape mismatch for {key}")
            value.copy_(weights[key])
    folder = Path(path)
    boundary = folder / "turn_boundary.safetensors"
    adapter.set_turn_boundary(load_file(str(boundary)) if boundary.is_file() else None)
    adapter.retained_base = json.loads(
        (folder / "adapter_config.json").read_text(encoding="utf8")
    ).get("retained_base", False)


def load_adapter(path, device="auto", model=None):
    path = Path(path)
    manifest = json.loads((path / "adapter_config.json").read_text(encoding="utf8"))
    config = {**manifest["config"], "device": str(device)}
    if model is not None:
        config["model"] = str(model)
    if (
        hashlib.sha256((Path(config["model"]) / "config.json").read_bytes()).hexdigest()
        != manifest["model_config_sha256"]
    ):
        raise ValueError("Local model configuration differs from the fitted base")
    adapter = Adapter(config)
    _restore(adapter, path)
    adapter.retained_base = manifest.get("retained_base", False)
    return adapter


def _metrics(adapter, rows, pairs, reference, indices, adapted=True):
    result = {}
    with torch.no_grad():
        for i in indices:
            scores = adapter.scores(pairs[i], adapted)
            group = rows[i]["group"]
            margin = float(scores[0] - scores[1])
            ref = reference[i]
            bucket = result.setdefault(group, [])
            bucket.append(
                (
                    float(margin > 0),
                    margin,
                    float((scores - ref).abs().mean()),
                    margin - float(ref[0] - ref[1]),
                )
            )
    return {
        group: dict(
            count=len(bucket),
            **{
                name: sum(col) / len(bucket)
                for name, col in zip(
                    (
                        "preference_accuracy",
                        "mean_margin",
                        "mean_abs_reference_drift",
                        "mean_reference_relative_margin",
                    ),
                    zip(*bucket),
                )
            },
        )
        for group, bucket in result.items()
    }


def replay_distribution(adapter, pair, reference=None, *, adapted=True):
    """Distill the most likely tokens and the total remaining probability on a replay trajectory."""
    prompt, answers, state = pair
    answer = answers[0]
    scores = adapter._logits(prompt + answer, state, adapted)[
        -len(answer) - 1 : -1
    ].float()
    if reference is None:
        count = min(16, scores.shape[1] - 1)
        top = scores.topk(count, dim=1).indices
    else:
        top = reference[0].to(scores.device)
    log_z = scores.logsumexp(1, keepdim=True)
    selected = scores.gather(1, top) - log_z
    remainder = scores.scatter(1, top, -torch.inf).logsumexp(1, keepdim=True) - log_z
    logp = torch.cat([selected, remainder], dim=1)
    if reference is None:
        return top.detach().cpu(), logp.detach().cpu()
    reference_logp = reference[1].to(scores.device)
    kl = (reference_logp.exp() * (reference_logp - logp)).sum(1).mean()
    flips = scores.argmax(1).ne(top[:, 0]).float().mean()
    return kl, flips


def train(config: dict, records: list[dict], output: Path) -> dict:
    from safetensors.torch import save_file

    config = dict(config)
    config["model"] = str(Path(config["model"]).resolve())
    output = Path(output).resolve()
    if output.is_relative_to(Path(config["model"])) or (
        output.exists() and (not output.is_dir() or any(output.iterdir()))
    ):
        raise ValueError(
            "Choose a fresh adapter output directory outside the source checkpoint"
        )
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    rng = random.Random(seed)
    groups = {key: [] for key in ("train", "validation")}
    seen = {}
    pair_splits = {}
    for i, row in enumerate(records):
        split = row["split"]
        if split not in groups or not row.get("group"):
            raise ValueError(
                "Expected a group and train/validation split on each record"
            )
        key = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False)
        if seen.setdefault(key, split) != split:
            raise ValueError("Identical dialogue occurs across train and validation")
        if (
            row.get("pair_id") is not None
            and pair_splits.setdefault(row["pair_id"], split) != split
        ):
            raise ValueError("pair_id crosses training and validation")
        groups[split].append(i)
        if (
            not math.isfinite(float(row.get("weight", 1)))
            or float(row.get("weight", 1)) <= 0
        ):
            raise ValueError("Invalid sample weight")
    if not all(groups.values()):
        raise ValueError(
            "Both training and genuinely held-out validation examples are required"
        )
    if not any(records[i]["group"] == "replay" for i in groups["train"]):
        raise ValueError("Training requires a replay retention group")
    if not any(records[i]["group"] == "replay" for i in groups["validation"]):
        raise ValueError("Validation requires independent replay examples")
    parent_reference = False
    if config.get("resume_from"):
        prior = Path(config["resume_from"])
        parent_manifest = json.loads(
            (prior / "adapter_config.json").read_text(encoding="utf8")
        )
        parent_reference = True
        saved = parent_manifest["config"]
        for key in (
            "model",
            "rank",
            "alpha",
            "state_tokens",
            "target_modules",
            "chat_template",
        ):
            if key in config and key in saved and config[key] != saved[key]:
                raise ValueError(f"Changing {key} would alter the parent adapter")
            if key in saved:
                config[key] = saved[key]
    config.setdefault("rank", 8)
    config.setdefault("alpha", 2 * int(config["rank"]))
    config.setdefault("target_modules", list(TARGETS))
    config.setdefault(
        "state_tokens", 2 if any(row.get("state") for row in records) else 0
    )
    adapter = Adapter(config)
    if config.get("resume_from"):
        _restore(adapter, config["resume_from"])
    if __package__:
        from .individuality import self_chosen
    else:
        from individuality import self_chosen

    def sample_own(prompt, seed):
        return adapter.generate_result(
            [dict(role="user", content=prompt)],
            max_new_tokens=min(48, adapter.limit // 2),
            adapted=parent_reference,
            sampling_seed=seed,
        )

    authored, source_choices = self_chosen(records, sample_own)
    for index, row in enumerate(authored, len(records)):
        key = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False)
        if key in seen:
            raise ValueError("A self-authored training prompt overlaps another split")
        seen[key] = row["split"]
        groups[row["split"]].append(index)
    records = [*records, *authored]
    pairs = [adapter.encode_pair(row) for row in records]
    sft_weight = float(config.get("sft_weight", 0.0))
    eos_weight = float(config.get("eos_weight", 0.0))
    if not all(math.isfinite(x) and x >= 0 for x in (sft_weight, eos_weight)):
        raise ValueError("sft_weight and eos_weight must be nonnegative and finite")
    preferred_ends = [
        adapter.preferred_end_positions(row["messages"], pair[1][0])
        if eos_weight
        else []
        for row, pair in zip(records, pairs)
    ]
    if eos_weight and not any(preferred_ends[i] for i in groups["train"]):
        raise ValueError(
            "eos_weight is enabled but the chat template appends no actual configured stop token to any preferred training answer"
        )
    with torch.no_grad():
        reference = [
            adapter.scores(pair, adapted=parent_reference).detach() for pair in pairs
        ]
    if __package__:
        from .individuality import targets as individual_targets
    else:
        from individuality import targets as individual_targets
    offsets, individuals = individual_targets(
        records, [float(x[0] - x[1]) for x in reference]
    )
    distribution_weight = float(config.get("replay_distribution_weight", 0))
    flip_budget = float(config.get("max_replay_argmax_change", 1))
    if (
        not math.isfinite(distribution_weight)
        or distribution_weight < 0
        or not 0 <= flip_budget <= 1
    ):
        raise ValueError(
            "Invalid replay_distribution_weight or max_replay_argmax_change"
        )
    replay_reference = {}
    if distribution_weight or flip_budget < 1:
        with torch.no_grad():
            replay_reference = {
                i: replay_distribution(adapter, pairs[i], adapted=parent_reference)
                for i, row in enumerate(records)
                if row["group"] == "replay"
            }
    epochs = int(config.get("epochs", 3))
    lr = float(config.get("lr", 0.001))
    beta = float(config.get("beta", 0.5))
    replay_strength = float(config.get("replay_strength", 1))
    if (
        epochs < 1
        or not all(math.isfinite(x) and x > 0 for x in (lr, beta))
        or not math.isfinite(replay_strength)
        or replay_strength < 0
    ):
        raise ValueError("Invalid epochs, lr, beta, or replay strength")
    parameters = adapter.parameters()
    optimizer = torch.optim.AdamW(parameters.values(), lr=lr, weight_decay=0.0)
    before = _metrics(
        adapter,
        records,
        pairs,
        reference,
        groups["validation"],
        adapted=parent_reference,
    )
    retain_dialogue_on_rollback = adapter.retained_base or not parent_reference
    adapter.retained_base = False
    drift_budget = float(config.get("replay_drift_budget", 0.25))
    if not math.isfinite(drift_budget) or drift_budget < 0:
        raise ValueError("replay_drift_budget must be finite and nonnegative")
    targets = [group for group in before if group not in ("replay", "individuality")]
    if not targets:
        raise ValueError(
            "Validation requires at least one target group in addition to replay"
        )
    scales = config.get("validation_scales", [1.0])
    if not isinstance(scales, (list, tuple)) or not scales:
        raise ValueError(
            "validation_scales must contain fractions greater than zero and at most one"
        )
    scales = sorted({1.0, *map(float, scales)}, reverse=True)
    if not all(math.isfinite(s) and 0 < s <= 1 for s in scales):
        raise ValueError(
            "validation_scales must contain fractions greater than zero and at most one"
        )

    def snapshot():
        return {key: value.detach().cpu().clone() for key, value in parameters.items()}

    initial_weights = snapshot()
    best_epoch, best_scale, best_gain, best_held = 0, 0.0, 0.0, before
    best_weights = initial_weights
    selection = [
        dict(epoch=0, scale=0.0, macro_gain=0.0, replay_drift=0.0, eligible=True)
    ]
    for epoch in range(1, epochs + 1):
        order = groups["train"][:]
        rng.shuffle(order)
        for i in order:
            optimizer.zero_grad(set_to_none=True)
            scores, end_nll = adapter.score_terms(
                pairs[i], preferred_ends=preferred_ends[i]
            )
            change = scores - reference[i]
            loss = F.softplus(-beta * (change[0] - change[1]))
            personal = records[i]["group"] == "individuality"
            if personal:
                loss = (
                    change[0] - change[1] - offsets[i]
                ).square() + 0.15 * change.mean().square()
            if records[i]["group"] == "self_chosen":
                loss = loss - 0.45 * scores[0]
            if records[i]["group"] == "replay":
                loss = loss + replay_strength * change.square().mean()
                if distribution_weight:
                    kl, _ = replay_distribution(adapter, pairs[i], replay_reference[i])
                    loss = loss + distribution_weight * kl
            if sft_weight and not personal:
                loss = loss - sft_weight * scores[0]
            if end_nll is not None and not personal:
                loss = loss + eos_weight * end_nll
            loss = loss * float(records[i].get("weight", 1))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite HF preference loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters.values(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        full_weights = None
        try:
            for scale in scales:
                if scale != 1.0:
                    if full_weights is None:
                        full_weights = snapshot()
                    with torch.no_grad():
                        for key, value in parameters.items():
                            value.copy_(
                                torch.lerp(
                                    initial_weights[key], full_weights[key], scale
                                )
                            )
                held = _metrics(
                    adapter, records, pairs, reference, groups["validation"]
                )
                gain = sum(
                    held[group]["mean_reference_relative_margin"] for group in targets
                ) / len(targets)
                drift = held["replay"]["mean_abs_reference_drift"]
                flip_rate = 0.0
                if replay_reference:
                    with torch.no_grad():
                        held_replay = [
                            replay_distribution(adapter, pairs[i], replay_reference[i])
                            for i in groups["validation"]
                            if i in replay_reference
                        ]
                    kl, flips = (
                        torch.tensor([[float(kl), float(f)] for kl, f in held_replay])
                        .mean(0)
                        .tolist()
                    )
                    held["replay"].update(
                        grouped_token_kl=kl, fraction_changed_greedy_tokens=flips
                    )
                    flip_rate = flips
                eligible = drift <= drift_budget and flip_rate <= flip_budget
                if individuals:
                    with torch.no_grad():
                        errors = []
                        for i in groups["validation"]:
                            if records[i]["group"] == "individuality":
                                diff = adapter.scores(pairs[i]) - reference[i]
                                errors.append(
                                    abs(float(diff[0] - diff[1]) - offsets[i])
                                )
                        voice_error = sum(errors) / len(errors)
                        source_error = sum(
                            abs(offsets[i])
                            for i in groups["validation"]
                            if records[i]["group"] == "individuality"
                        ) / len(errors)
                        gain += 0.25 * (source_error - voice_error)
                        eligible = eligible and voice_error <= source_error + 0.15
                selection.append(
                    dict(
                        epoch=epoch,
                        scale=scale,
                        macro_gain=gain,
                        replay_drift=drift,
                        eligible=eligible,
                    )
                )
                if replay_reference:
                    selection[-1]["replay_argmax_change"] = flip_rate
                if eligible and gain > best_gain:
                    best_epoch, best_scale, best_gain, best_held = (
                        epoch,
                        scale,
                        gain,
                        held,
                    )
                    best_weights = snapshot()
                if scale == 1.0 and eligible:
                    break
        finally:
            if full_weights is not None:
                with torch.no_grad():
                    for key, value in parameters.items():
                        value.copy_(full_weights[key])
    with torch.no_grad():
        for key, value in parameters.items():
            value.copy_(best_weights[key])
    # A fresh fit that retains epoch zero must also omit the new numeric-prefix positions.
    adapter.retained_base = best_epoch == 0 and retain_dialogue_on_rollback
    report = dict(
        architecture=type(adapter.model).__name__,
        targets=list(adapter.layers),
        trainable_parameters=sum(p.numel() for p in parameters.values()),
        train_rows=len(groups["train"]),
        validation_rows=len(groups["validation"]),
        reference=(
            "frozen parent adapter"
            if parent_reference
            else "untouched causal LM with all adapters bypassed"
        ),
        held_before=before,
        held_after=best_held,
        selected_epoch=best_epoch,
        selected_scale=best_scale,
        retained_incumbent=best_epoch == 0,
        supervision=dict(
            sft_weight=sft_weight,
            eos_weight=eos_weight,
            train_preferred_eos_tokens=sum(
                len(preferred_ends[i]) for i in groups["train"]
            ),
            train_rows_with_eos=sum(bool(preferred_ends[i]) for i in groups["train"]),
            held_preferred_eos_tokens=sum(
                len(preferred_ends[i]) for i in groups["validation"]
            ),
        ),
        replay_drift_budget=drift_budget,
        replay_distribution=dict(
            weight=distribution_weight,
            max_argmax_change=flip_budget,
            bins="Reference's top 16 tokens and the remaining probability as one group",
        ),
        validation_macro_gain=best_gain,
        individuality=individuals,
        self_authored=source_choices,
        epoch_selection=selection,
        train_after=_metrics(adapter, records, pairs, reference, groups["train"]),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        format="local-causal-lora-v1",
        retained_base=adapter.retained_base,
        config=config,
        state_keys=list(STATE_KEYS),
        model_config_sha256=hashlib.sha256(
            (Path(config["model"]) / "config.json").read_bytes()
        ).hexdigest(),
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "adapter"
        stage.mkdir()
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in parameters.items()},
            str(stage / "adapter.safetensors"),
        )
        if config.get("resume_from") and adapter.boundary is not None:
            shutil.copy2(
                Path(config["resume_from"]) / "turn_boundary.safetensors",
                stage / "turn_boundary.safetensors",
            )
        (stage / "adapter_config.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf8"
        )
        (stage / "training.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
        if output.is_dir():
            output.rmdir()  # Only an empty, caller-provided destination can be replaced.
        stage.rename(output)
    return report
