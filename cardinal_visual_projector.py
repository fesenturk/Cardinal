"""Cross-attention projector mapping LLM hidden states and a 14-element conditioning vector
into (B, 77, 1024) UNet cross-attention conditioning tensors.
"""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_DIR = Path(__file__).resolve().parent / "artifacts/cardinal-visual-cortex"
DEFAULT_WEIGHTS = DEFAULT_DIR / "topdown_projector.safetensors"
DEFAULT_CONFIG = DEFAULT_DIR / "topdown_projector.json"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * inv).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class SelfAttnBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        attn_mask = (
            key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
        )
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(y)
        x = x + self.ffn(self.norm2(x))
        return x


class CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm_ffn = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, q_len, d = queries.shape
        t = context.shape[1]
        qn = self.norm_q(queries)
        kvn = self.norm_kv(context)
        q = self.q_proj(qn).view(b, q_len, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(kvn).chunk(2, dim=-1)
        k = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        attn_mask = context_mask[:, None, None, :] if context_mask is not None else None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(b, q_len, d)
        queries = queries + self.out_proj(y)
        queries = queries + self.ffn(self.norm_ffn(queries))
        return queries


class TopDownVisualProjector(nn.Module):
    """Perceiver-style cross-attention adapter from LLM states to UNet conditioning.

    Inputs:
    - `h_emb`: token embeddings `(B, T, llm_dim)`.
    - `h_ctx`: optional contextual states `(B, T, llm_dim)`; in `SharedVisualCortex`, a
      single pooled vector is broadcast across `T`.
    - `regulation`: optional `(limbic_dim,)` or `(B, limbic_dim)` FiLM conditioning vector.
    Output: `(B, n_queries, out_dim)` conditioning tensor.
    """

    def __init__(
        self,
        llm_dim: int = 7936,
        d_model: int = 768,
        out_dim: int = 1024,
        n_queries: int = 77,
        max_tokens: int = 64,
        n_enc_layers: int = 3,
        n_cross_layers: int = 3,
        heads: int = 12,
        limbic_dim: int = 14,
    ):
        super().__init__()
        self.cfg = dict(
            llm_dim=llm_dim,
            d_model=d_model,
            out_dim=out_dim,
            n_queries=n_queries,
            max_tokens=max_tokens,
            n_enc_layers=n_enc_layers,
            n_cross_layers=n_cross_layers,
            heads=heads,
            limbic_dim=limbic_dim,
        )
        self.emb_norm = RMSNorm(llm_dim)
        self.emb_in = nn.Sequential(
            nn.Linear(llm_dim, d_model, bias=False),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.ctx_norm = RMSNorm(llm_dim)
        self.ctx_in = nn.Sequential(
            nn.Linear(llm_dim, d_model // 2, bias=False),
            RMSNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model, bias=False),
        )
        self.ctx_gate = nn.Parameter(torch.zeros(1))

        self.tok_pos = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)
        self.enc_layers = nn.ModuleList(
            [
                SelfAttnBlock(d_model, heads, int(d_model * 2.5))
                for _ in range(n_enc_layers)
            ]
        )
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)
        self.cross_layers = nn.ModuleList(
            [
                CrossAttnBlock(d_model, heads, int(d_model * 2.5))
                for _ in range(n_cross_layers)
            ]
        )
        self.limbic_mlp = nn.Sequential(
            nn.Linear(limbic_dim, 128),
            nn.SiLU(),
            nn.Linear(128, d_model * 2),
        )
        nn.init.zeros_(self.limbic_mlp[-1].weight)
        nn.init.zeros_(self.limbic_mlp[-1].bias)

        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, out_dim)
        self.register_buffer("target_mean", torch.zeros(1, n_queries, out_dim))

    def forward(
        self,
        h_emb: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        h_ctx: torch.Tensor | None = None,
        regulation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = h_emb.shape
        max_t = self.cfg["max_tokens"]
        if t > max_t:
            h_emb = h_emb[:, :max_t]
            if h_ctx is not None:
                h_ctx = h_ctx[:, :max_t]
            if mask is not None:
                mask = mask[:, :max_t]
            t = max_t

        x = self.emb_in(self.emb_norm(h_emb))
        if h_ctx is not None:
            gate = torch.tanh(self.ctx_gate)
            x = x + gate * self.ctx_in(self.ctx_norm(h_ctx))
        x = x + self.tok_pos[:, :t]

        for layer in self.enc_layers:
            x = layer(x, key_padding_mask=mask)

        q = self.queries.expand(b, -1, -1)
        if regulation is not None:
            reg = regulation.to(dtype=q.dtype, device=q.device)
            if reg.ndim == 1:
                reg = reg.unsqueeze(0).expand(b, -1)
            gamma, beta = self.limbic_mlp(reg).chunk(2, dim=-1)
            q = q * (1.0 + 0.08 * torch.tanh(gamma[:, None, :])) + 0.08 * torch.tanh(
                beta[:, None, :]
            )

        for layer in self.cross_layers:
            q = layer(q, x, context_mask=mask)

        return self.target_mean + self.out_proj(self.out_norm(q))

    def save(self, folder: Path = DEFAULT_DIR, metadata: dict | None = None) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        weights_path = folder / "topdown_projector.safetensors"
        cfg_path = folder / "topdown_projector.json"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
            str(weights_path),
        )
        payload = {
            "config": self.cfg,
            "parameters": sum(p.numel() for p in self.parameters()),
        }
        if metadata:
            payload["metrics"] = metadata
        cfg_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return weights_path

    @classmethod
    def load(
        cls, folder: Path = DEFAULT_DIR, device: str | torch.device = "cuda"
    ) -> "TopDownVisualProjector":
        folder = Path(folder)
        cfg_data = json.loads(
            (folder / "topdown_projector.json").read_text(encoding="utf-8")
        )
        model = cls(**cfg_data["config"])
        state = load_file(
            str(folder / "topdown_projector.safetensors"), device=str(device)
        )
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        model.metrics = cfg_data.get("metrics", {})
        return model
