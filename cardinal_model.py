"""Generate from the standalone Cardinal checkpoint using its single coupled text graph."""

import argparse
import codecs
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from balanced_tokenizer import EOS, Tokenizer
from cardinal_blocks import NativeBlock, rms
from cardinal_correspondence import couple, constructive
from cardinal_quant import Kernels, PackedSource


def rotated(q, g):
    n = g.shape[-1]
    return torch.cat(
        (
            (q[..., :n] + g) * math.sqrt(0.5),
            q[..., n:],
            (q[..., :n] - g) * math.sqrt(0.5),
        ),
        dim=-1,
    )


def separate(features, width=5120):
    g_width = features.shape[-1] - width
    even, tail, odd = features.split((g_width, width - g_width, g_width), dim=-1)
    return torch.cat(((even + odd) * math.sqrt(0.5), tail), dim=-1), (
        even - odd
    ) * math.sqrt(0.5)


def utterance_embedding(embeddings):
    """Pool the child's own input vectors identically during training and inference."""
    vectors = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    position = torch.linspace(1, 0.25, len(vectors), device=vectors.device).unsqueeze(1)
    pooled = torch.stack(
        (
            vectors.mean(0),
            (vectors * position).mean(0),
            (vectors * position.flip(0)).mean(0),
        )
    )
    return torch.nn.functional.normalize(pooled, dim=-1).flatten()


class Cardinal:
    def __init__(self, directory, cache_gib=9.2):
        self.directory = Path(directory)
        self.device = torch.device("cuda")
        self.config = self.json("config.json")
        self.on_inference_stage = None
        if self.config["architecture"] != "cardinal-coupled-text-v1":
            raise ValueError("Unsupported Cardinal checkpoint")
        self.tokenizer = Tokenizer.load(self.directory / "tokenizer.json")
        self.lexical = self.json("lexical.json")
        blocks = self.json("blocks.json")
        if self.tokenizer.size != self.lexical["vocabulary"]:
            raise ValueError("Checkpoint tokenizer and lexical operators disagree")
        storage = np.memmap(self.directory / "blocks.bin", mode="r", dtype=np.uint8)
        if len(storage) != blocks["bytes"]:
            raise ValueError("The packed decoder weights are incomplete")
        banks = {"qwen": {}, "gemma": {}}
        for key, t in blocks["entries"].items():
            _, bank, name = key.split(".", 2)
            arr = np.ndarray(
                t["raw_shape"], dtype=t["dtype"], buffer=storage, offset=t["offset"]
            )
            banks[bank][name] = SimpleNamespace(
                data=arr, tensor_type=t["type"], shape=t["shape"]
            )
        budget = int(cache_gib * 2**30)
        kernel = Kernels(self.directory / "cardinal_kernels.cu")
        self.depths = blocks["depths"]
        self.banks = {
            p: PackedSource(
                entries, blocks["fields"][p], kernel, int(budget * fraction)
            )
            for (p, entries), fraction in zip(banks.items(), (0.59, 0.07), strict=True)
        }
        self.blocks = {
            p: [NativeBlock(bank, p, i) for i in range(self.depths[p][-1] + 1)]
            for p, bank in self.banks.items()
        }
        weight = load_file(
            str(self.directory / "correspondence.safetensors"), device="cuda"
        )
        self.maps = [
            {
                k.split(".")[-1]: v
                for k, v in weight.items()
                if k.startswith(f"stage.{i}.")
            }
            for i in range(8)
        ]
        self.norms = [src.read("output_norm.weight") for src in self.banks.values()]
        rows = self.lexical["rows"]
        self.shared = (
            load_file(str(self.directory / "shared-axes.safetensors"), device="cuda")
            if "shared_lexical_width" in self.config
            else None
        )
        width = self.config.get("shared_lexical_width", sum(self.config["widths"]))
        stride = width // 32 * 34
        tables = {}
        for k in ("embedding", "readout"):
            path = ("common-" if self.shared else "") + k + ".q8"
            array = np.memmap(
                self.directory / path, mode="r", dtype=np.uint8, shape=(rows, stride)
            )
            tables[k] = SimpleNamespace(data=array, tensor_type=8, shape=(width, rows))
        self.lex = PackedSource(tables, {}, kernel, int(budget * 0.34))
        self.bias = torch.from_numpy(np.load(self.directory / "lexical-bias.npy")).to(
            "cuda"
        )
        self.energy = (
            load_file(str(self.directory / "readout-energy.safetensors"), device="cuda")
            if "readout_energy" in self.config
            else None
        )
        self.expression = (
            load_file(
                str(self.directory / self.config["expression_weights"]),
                device=self.device.type,
            )
            if "expression_weights" in self.config
            else None
        )
        self.somatic = (
            load_file(
                str(self.directory / self.config["somatic_weights"]),
                device=self.device.type,
            )
            if "somatic_weights" in self.config
            else None
        )
        self.pragmatic = (
            load_file(
                str(self.directory / self.config["pragmatic_weights"]),
                device=self.device.type,
            )
            if "pragmatic_weights" in self.config
            else None
        )
        self.distilled = (
            load_file(
                str(self.directory / self.config["distilled_weights"]),
                device=self.device.type,
            )
            if "distilled_weights" in self.config
            else None
        )
        self.experience = (
            load_file(
                str(self.directory / self.config["experience_weights"]),
                device=self.device.type,
            )
            if "experience_weights" in self.config
            else None
        )
        self.physiology = None

    def json(self, name):
        return json.loads((self.directory / name).read_text(encoding="utf-8"))

    def prompt(self, messages):
        roles = self.lexical["roles"]
        ids = []
        for m in messages:
            role, content = m["role"], m["content"]
            if role not in ("system", "assistant", "user"):
                raise ValueError(f"Unsupported role {role}")
            if isinstance(content, list):
                if any(part.get("type") != "text" for part in content):
                    raise ValueError(
                        "Cardinal's current conversational decoder accepts text"
                    )
                content = "".join(part["text"] for part in content)
            if not isinstance(content, str):
                raise ValueError("Message content must be text")
            ids.extend(roles[role])
            ids.extend(self.tokenizer.encode(content))
            ids.extend(roles["end"])
        ids.extend(roles["assistant"] + roles["gen"])
        return ids

    def experience_length(self, messages):
        if getattr(self, "experience", None) is None or not messages:
            return 0
        if any(turn["role"] == "system" for turn in messages) and not (
            "routing.weight" in self.experience
            and getattr(self, "resident_context", False)
        ):
            return 0
        return int(self.config["experience_length"])

    def new_cache(self, messages=None):
        cache = {p: [{} for _ in layers] for p, layers in self.blocks.items()}
        length = self.experience_length(messages)
        routed = bool(length and "routing.weight" in self.experience)
        route = None
        if (self.expression is not None or routed) and messages:
            for turn in reversed(messages):
                if turn["role"] == "user":
                    text = turn["content"]
                    if isinstance(text, list):
                        text = "".join(part["text"] for part in text)
                    tokens = self.tokenizer.encode(text.strip().casefold())[:192]
                    if tokens:
                        features = utterance_embedding(
                            self.lex.read("embedding", tokens)
                        )
                        if self.expression is not None:
                            cache["expression"] = torch.sigmoid(
                                self.expression["weight"] @ features
                                + self.expression["bias"]
                            )
                        if routed:
                            route = (
                                self.experience["routing.weight"] @ features
                                + self.experience["routing.bias"]
                            )
                        if self.pragmatic is not None:
                            cache["pragmatic"] = torch.sigmoid(
                                self.pragmatic["attention"] @ features
                                + self.pragmatic["offset"]
                            )
                            if self.distilled is not None and len(messages) == 1:
                                cache["distilled"] = cache["pragmatic"]
                    break
        if length and (not routed or (route is not None and bool(route >= 0))):
            # Each layer replaces its native state when it reads a new token.
            for key, value in self.experience.items():
                if key.startswith("routing."):
                    continue
                branch, layer, field = key.split(".")
                cache[branch][int(layer)][field] = value
            for branch in self.blocks:
                for layer in cache[branch]:
                    layer["position"] = length
            cache["initial_positions"] = length
        return cache

    def readout(self, hidden, cache):
        if "distilled" in cache:
            z = (
                hidden * self.distilled["inverse_scale"] - self.distilled["center"]
            ) @ self.distilled["basis"]
            residual = z @ self.distilled["projection"] + self.distilled["shift"]
            hidden = hidden + cache["distilled"] * residual
        logits = self.lex.linear("readout", hidden)[0] + self.bias
        state = cache.get("expression")
        if state is not None:
            edit = self.expression["delta"] @ hidden[0]
            logits.index_add_(0, self.expression["ids"], state[0] * edit)
        if self.somatic is not None and self.physiology is not None:
            z = hidden[0] @ self.somatic["basis"]
            modulated = torch.outer(self.physiology, z).flatten()
            logits.index_add_(
                0,
                self.somatic["ids"],
                (self.somatic["weight"] @ modulated).clamp(-9.0, 9.0),
            )
        if "pragmatic" in cache:
            projected = hidden[0] @ self.pragmatic["basis"]
            delta = self.pragmatic["weight"] @ projected + self.pragmatic["bias"]
            logits.index_add_(
                0, self.pragmatic["ids"], cache["pragmatic"] * delta.clamp(-10.0, 10.0)
            )
        return logits

    def set_physiology(self, values):
        if values is None or self.somatic is None:
            self.physiology = None
        else:
            state = self.somatic["weight"].new_tensor(values)
            if (
                state.shape != (len(self.config["somatic_channels"]),)
                or not torch.isfinite(state).all()
            ):
                raise ValueError("Invalid physiological channel vector")
            self.physiology = state / state.norm().clamp_min(1.0)

    def features(
        self,
        ids,
        caches,
        *,
        coupling=True,
        diagnostics=None,
        all_rows=False,
        branch_stats=None,
    ):
        joint = self.lex.read("embedding", ids)
        if self.shared:
            q, g = [
                joint @ self.shared["embedding." + p + "s"]
                + self.shared["embedding." + p + "m"]
                for p in ("q", "g")
            ]
        else:
            q, g = separate(joint)
        g = g * math.sqrt(g.shape[-1])
        states = [q, g]
        on_stage = getattr(self, "on_inference_stage", None)
        for stage, correspondence in enumerate(self.maps):
            if on_stage:
                on_stage()
            for j, (p, layers) in enumerate(self.blocks.items()):
                ends = self.depths[p]
                start = 0 if not stage else ends[stage - 1] + 1
                for i in range(start, ends[stage] + 1):
                    layer = layers[i]
                    states[j] = layer(states[j], caches[p][i])
                    layer.events.clear()
                    # Only packed weights and recurrent state persist between tokens.
                    layer.weights.clear()
            if coupling:
                joined = couple(
                    *states,
                    correspondence,
                    cancel=self.config.get("cancel_internal", False),
                )
                if diagnostics is not None:
                    diagnostics.append(
                        [
                            float(
                                (after[-1] - before[-1]).norm()
                                / before[-1].norm().clamp_min(1e-8)
                            )
                            for before, after in zip(states, joined)
                        ]
                    )
                states = list(joined)
        q, g = [
            rms(state if all_rows else state[-1:], norm)
            for state, norm in zip(states, self.norms)
        ]
        if self.shared:
            a, b = [
                x @ self.shared["readout." + p + "s"].T for x, p in ((q, "q"), (g, "g"))
            ]
            sq, sg = [x.norm(dim=-1, keepdim=True).clamp_min(1e-8) for x in (a, b)]
            gain = (sg / sq).sqrt()
            if branch_stats is not None:
                branch_stats.update(
                    qwen_norm=float(sq[-1]),
                    gemma_norm=float(sg[-1]),
                    equalized_norm=float((sq * sg)[-1].sqrt()),
                )
            a, b = a * gain, b / gain
            if self.config.get("cancel_disagreement"):
                plus = a + b
                common = constructive(a, b) * 2
                return common * (
                    plus.norm(dim=-1, keepdim=True)
                    / common.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                )
            return a + b
        if self.energy is not None:
            sq = (q @ self.energy["q"]).norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sg = (g @ self.energy["g"]).norm(dim=-1, keepdim=True).clamp_min(1e-8)
            gain = (sg / sq).sqrt()
            if branch_stats is not None:
                branch_stats.update(
                    qwen_std=float(sq[-1]),
                    gemma_std=float(sg[-1]),
                    equalized_std=float((sq * sg)[-1].sqrt()),
                )
            q, g = q * gain, g / gain
        return rotated(q, g)

    def forward(self, ids, caches, *, coupling=True, diagnostics=None):
        features = self.features(
            ids, caches, coupling=coupling, diagnostics=diagnostics
        )
        logits = self.readout(features, caches)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite joint output distribution")
        return logits

    def advance_prompt(self, ids, cache):
        # The coupled layers update both branches' recurrent and attention state.
        # The vocabulary projection only scores a next token and never changes the cache.
        self.features(ids, cache)

    def prefill(self, ids, cache, *, player_waiting=None):
        for start in range(0, len(ids), 128):
            if player_waiting is not None and player_waiting():
                return None
            chunk = ids[start : start + 128]
            if start + len(chunk) == len(ids):
                return self.forward(chunk, cache)
            self.advance_prompt(chunk, cache)

    @torch.inference_mode()
    def decode(
        self,
        messages,
        budget=64,
        temperature=0,
        top_p=0.95,
        seed=42,
        stats=None,
        *,
        raw=False,
    ):
        stats = {} if stats is None else stats
        ids = self.prompt(messages)
        cache = self.new_cache(messages)
        limit = self.config["context"] - cache.get("initial_positions", 0)
        if len(ids) >= limit:
            raise ValueError(
                f"Prompt needs {len(ids)} tokens and the context limit is {limit}"
            )
        stats.update(prompt_tokens=len(ids), completion_tokens=0, stop="length")
        rng = torch.Generator(device=self.device).manual_seed(seed)
        guarded = not raw and self.config.get("decoding_policy") == "utf8-cycle-v1"
        reader = codecs.getincrementaldecoder("utf-8")(
            "strict" if guarded else "replace"
        )
        history = []
        # Prefill in bounded chunks so a full conversation fits the same GPU budget.
        logits = self.prefill(ids, cache)
        for step in range(min(budget, limit - len(ids))):
            if step:
                logits = self.forward([selected], cache)
            if guarded:
                from cardinal_generation import safe_next

                selected = safe_next(
                    logits,
                    self.tokenizer,
                    history,
                    reader,
                    min(budget, limit - len(ids)) - step,
                    temperature,
                    top_p,
                    rng,
                    stats,
                )
            elif temperature > 0:
                prob = (logits / temperature).softmax(-1)
                sorted_prob, order = prob.sort(descending=True)
                sorted_prob.masked_fill_(
                    sorted_prob.cumsum(0) - sorted_prob >= top_p, 0
                )
                selected = int(order[torch.multinomial(sorted_prob, 1, generator=rng)])
            else:
                selected = int(logits.argmax())
            if selected == EOS:
                stats["stop"] = "stop"
                break
            stats["completion_tokens"] += 1
            history.append(selected)
            yield reader.decode(self.tokenizer.bytes(selected))
        yield reader.decode(b"", final=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--raw", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(8)
    model = Cardinal(a.directory)
    for text in model.decode(
        [{"role": "user", "content": a.prompt}], a.tokens, raw=a.raw
    ):
        print(text, end="", flush=True)
    print()
