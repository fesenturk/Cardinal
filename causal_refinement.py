"""A causal decoder repair trained on the fused child's own states."""

import torch
from torch import nn
from torch.nn import functional as F


class MemoryBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention = nn.Linear(width, width, bias=False)
        self.expand = nn.Linear(width, 3 * width, bias=False)
        self.contract = nn.Linear(3 * width, width, bias=False)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.contract.weight)

    def forward(self, state, positions, cache, parent, local_only):
        size = state.shape[-1]
        value = F.rms_norm(state, (size,), eps=1e-6)
        query, key, payload = (
            parent.split_heads(part) for part in self.qkv(value).chunk(3, dim=-1)
        )
        query, key = parent.rotate(query, positions), parent.rotate(key, positions)
        past = cache is not None and "keys" in cache
        if past:
            key = torch.cat((cache["keys"], key), dim=2)
            payload = torch.cat((cache["values"], payload), dim=2)
        if cache is not None:
            cache.update(keys=key, values=payload)
        attention = (
            payload
            if local_only
            else F.scaled_dot_product_attention(query, key, payload, is_causal=not past)
        )
        state = state + self.attention(parent.merge_heads(attention))
        hidden = self.expand(F.rms_norm(state, (size,), eps=1e-6))
        return state + self.contract(F.silu(hidden))


class LanguageRoutes(nn.Module):
    def __init__(self, model_width, width, count):
        super().__init__()
        self.count = count
        self.classifier = nn.Linear(2 * width, count)
        self.expand = nn.Linear(2 * width, count * width, bias=False)
        self.write = nn.Linear(count * width, model_width, bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, state, context):
        width = state.shape[-1]
        query = torch.cat(
            (
                F.rms_norm(state, (width,), eps=1e-6),
                F.rms_norm(context, (width,), eps=1e-6),
            ),
            dim=-1,
        )
        logits = self.classifier(query)
        experts = F.silu(self.expand(query)).unflatten(-1, (self.count, width))
        weights = logits.float().softmax(dim=-1).to(experts.dtype)
        return self.write((experts * weights[..., None]).flatten(-2)), logits


class CausalRefinement(nn.Module):
    def __init__(
        self,
        model_width,
        width,
        heads,
        intermediate_count=0,
        *,
        lexical_query=False,
        pointer_generator=False,
        memory_depth=0,
        context_query=False,
        language_routes=0,
    ):
        super().__init__()
        if width % (2 * heads):
            raise ValueError(
                "The refinement width must be divisible by twice the head count"
            )
        self.heads = heads
        self.embedding = nn.Linear(model_width, width, bias=False)
        self.local_qkv = nn.Linear(width, 3 * width, bias=False)
        self.local_output = nn.Linear(width, width, bias=False)
        self.memory_layers = nn.ModuleList(
            MemoryBlock(width) for _ in range(memory_depth)
        )
        self.recall_kv = nn.Linear(width, 2 * width, bias=False)
        self.recall_query = nn.Linear(model_width, width, bias=False)
        self.context_query = (
            nn.Linear(width, width, bias=False) if context_query else None
        )
        if self.context_query is not None:
            nn.init.zeros_(self.context_query.weight)
        self.lexical_query = (
            nn.Linear(model_width, width, bias=False) if lexical_query else None
        )
        if self.lexical_query is not None:
            nn.init.zeros_(self.lexical_query.weight)
        self.intermediate_query = nn.ModuleList(
            nn.Linear(model_width, width, bias=False) for _ in range(intermediate_count)
        )
        self.recall_output = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 2 * width, bias=False)
        self.down = nn.Linear(2 * width, width, bias=False)
        self.write = nn.Linear(width, model_width, bias=False)
        nn.init.zeros_(self.write.weight)
        self.language_routes = (
            LanguageRoutes(model_width, width, language_routes)
            if language_routes
            else None
        )
        self.pointer_gate = nn.Linear(width, 1) if pointer_generator else None
        if self.pointer_gate is not None:
            nn.init.zeros_(self.pointer_gate.weight)
            nn.init.zeros_(self.pointer_gate.bias)
        pairs = width // (2 * heads)
        self.register_buffer(
            "frequencies",
            10000 ** (-torch.arange(pairs, dtype=torch.float32) / pairs),
            persistent=False,
        )

    def split_heads(self, value):
        return value.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def merge_heads(self, value):
        return value.transpose(1, 2).flatten(2)

    def rotate(self, value, positions):
        phase = positions[:, None, :, None] * self.frequencies
        sine, cosine = phase.sin().to(value.dtype), phase.cos().to(value.dtype)
        even, odd = value[..., ::2], value[..., 1::2]
        return torch.stack(
            (even * cosine - odd * sine, odd * cosine + even * sine), dim=-1
        ).flatten(-2)

    def remember(self, embeddings, positions, cache=None, *, local_only=False):
        x = self.embedding(F.rms_norm(embeddings, (embeddings.shape[-1],), eps=1e-6))
        q, k, v = (
            self.split_heads(part) for part in self.local_qkv(x).chunk(3, dim=-1)
        )
        q, k = self.rotate(q, positions), self.rotate(k, positions)
        has_past = cache is not None and "local_keys" in cache
        if has_past:
            k = torch.cat((cache["local_keys"], k), dim=2)
            v = torch.cat((cache["local_values"], v), dim=2)
        if cache is not None:
            cache.update(local_keys=k, local_values=v)
        local = (
            v
            if local_only
            else F.scaled_dot_product_attention(q, k, v, is_causal=not has_past)
        )
        x = x + self.local_output(self.merge_heads(local))
        for number, block in enumerate(self.memory_layers):
            memory = (
                cache.setdefault(f"memory_layer_{number}", {})
                if cache is not None
                else None
            )
            x = block(x, positions, memory, self, local_only)
        k, v = (self.split_heads(part) for part in self.recall_kv(x).chunk(2, dim=-1))
        k = self.rotate(k, positions)
        if has_past:
            k = torch.cat((cache["recall_keys"], k), dim=2)
            v = torch.cat((cache["recall_values"], v), dim=2)
        if cache is not None:
            cache.update(recall_keys=k, recall_values=v)
        return k, v, x

    def recall(
        self,
        state,
        positions,
        keys,
        values,
        intermediate,
        lexical,
        context,
        *,
        local_only=False,
        align=False,
        pointer=False,
        routes=False,
    ):
        query = self.recall_query(state)
        if self.context_query is not None:
            query = query + self.context_query(
                F.rms_norm(context, (context.shape[-1],), eps=1e-6)
            )
        if self.lexical_query is not None:
            query = query + self.lexical_query(
                F.rms_norm(lexical, (lexical.shape[-1],), eps=1e-6)
            )
        for layer, fused_state in zip(
            self.intermediate_query, intermediate, strict=True
        ):
            query = (
                query
                + layer(F.rms_norm(fused_state, (fused_state.shape[-1],), eps=1e-6))
                * 0.5
            )
        q = self.rotate(self.split_heads(query), positions)
        if local_only:
            picks = positions[:, None, :, None].expand(
                -1, self.heads, -1, values.shape[-1]
            )
            result = values.gather(2, picks)
        else:
            allowed = (
                torch.arange(keys.shape[2], device=state.device) <= positions[..., None]
            )
            result = F.scaled_dot_product_attention(
                q, keys, values, attn_mask=allowed[:, None]
            )
        x = self.merge_heads(q) + self.recall_output(self.merge_heads(result))
        x = x + self.down(F.silu(self.up(F.rms_norm(x, (x.shape[-1],), eps=1e-6))))
        update = self.write(x)
        route_logits = None
        if self.language_routes is not None:
            extra, route_logits = self.language_routes(x, context)
            update = update + extra
        if align or pointer:
            alignment = (q[:, 0] @ keys[:, 0].transpose(1, 2)) / (q.shape[-1] ** 0.5)
            update = (
                (update, alignment, self.pointer_gate(x).squeeze(-1))
                if pointer
                else (update, alignment)
            )
        return (update, route_logits) if routes else update

    def forward(
        self,
        normalized,
        embeddings,
        positions,
        cache=None,
        *,
        intermediate=(),
        local_only=False,
        align=False,
        pointer=False,
        routes=False,
    ):
        incremental = cache is not None and "local_keys" in cache
        if incremental:
            if embeddings.shape[1] != 1 or local_only:
                raise ValueError(
                    "An incremental refinement accepts one token at a time"
                )
            indices = positions
        else:
            indices = torch.arange(embeddings.shape[1], device=embeddings.device).view(
                1, -1
            )
        keys, values, context = self.remember(
            embeddings, indices, cache, local_only=local_only
        )
        lexical = embeddings
        if self.lexical_query is not None and not incremental:
            lexical = embeddings.gather(
                1, positions[..., None].expand(-1, -1, embeddings.shape[-1])
            )
        if (
            self.context_query is not None or self.language_routes is not None
        ) and not incremental:
            context = context.gather(
                1, positions[..., None].expand(-1, -1, context.shape[-1])
            )
        return self.recall(
            normalized,
            positions,
            keys,
            values,
            intermediate,
            lexical,
            context,
            local_only=local_only,
            align=align,
            pointer=pointer,
            routes=routes,
        )

    def update(
        self, state, embeddings, output_norm, positions, cache, rms, intermediate
    ):
        unit = state / rms
        update = self(
            unit * output_norm,
            embeddings,
            positions,
            cache,
            intermediate=intermediate,
            pointer=self.pointer_gate is not None,
        )
        if self.pointer_gate is None:
            delta = update
        else:
            delta, attention, weight = update
            cache.update(pointer_scores=attention[:, -1], pointer_weight=weight[:, -1])
        return state + delta * rms
