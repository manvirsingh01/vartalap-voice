"""MiniCPM-4 style transformer: RMSNorm, GQA attention with LongRoPE, SwiGLU MLP, optional muP scaling.

The parameter names (``embed_tokens``, ``layers.N.self_attn.q_proj`` ...) match VoxCPM checkpoints exactly,
so weights load without key remapping.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import LMConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps)).to(dtype) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    dtype = q.dtype
    q, k = q.float(), k.float()
    return ((q * cos) + (_rotate_half(q) * sin)).to(dtype), ((k * cos) + (_rotate_half(k) * sin)).to(dtype)


class LongRoPE(nn.Module):
    """Rotary embedding with MiniCPM's LongRoPE per-frequency extension factors."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self.build()

    def build(self, device=None):
        """(Re)compute the cos/sin tables in fp32 (called again after meta-device construction)."""
        cfg = self.cfg
        dim = cfg.head_dim
        rs = cfg.rope_scaling
        device = device if device is not None else self.cos_cached.device
        if device.type == "meta":
            device = None
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
        orig_max = rs.original_max_position_embeddings if rs else cfg.max_position_embeddings
        scale = cfg.max_position_embeddings / orig_max
        scaling = math.sqrt(1 + math.log(scale) / math.log(orig_max)) if scale > 1 else 1.0
        if rs and rs.short_factor:
            factors = rs.long_factor if cfg.max_position_embeddings > orig_max else rs.short_factor
            ext = torch.tensor(factors, dtype=torch.float32, device=device)
        else:
            ext = torch.ones(dim // 2, dtype=torch.float32, device=device)
        t = torch.arange(cfg.max_position_embeddings, dtype=torch.float32, device=device)
        freqs = torch.outer(t, 1.0 / ext) * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos() * scaling
        self.sin_cached = emb.sin() * scaling

    def forward(self, position_ids: torch.Tensor):
        return self.cos_cached[position_ids], self.sin_cached[position_ids]


class Attention(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)

    def _qkv(self, x: torch.Tensor, rope):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = apply_rope(q, k, *rope)
        return q.contiguous(), k.contiguous(), v.contiguous()

    def _sdpa(self, q, k, v, **kw):
        if self.n_kv != self.n_heads:  # expand KV heads (portable alternative to enable_gqa)
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(q, k, v, **kw)

    def forward(self, x: torch.Tensor, rope, is_causal: bool, attn_mask: torch.Tensor | None = None):
        b, t, _ = x.shape
        q, k, v = self._qkv(x, rope)
        if attn_mask is not None:
            out = self._sdpa(q, k, v, attn_mask=attn_mask)
        else:
            out = self._sdpa(q, k, v, is_causal=is_causal)
        out = out.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim)
        return self.o_proj(out), (k, v)

    def forward_step(self, x: torch.Tensor, rope, pos: int, cache: tuple[torch.Tensor, torch.Tensor]):
        """One decoding step. ``x``: [B, H]; writes K/V at ``pos`` into the static cache."""
        b = x.shape[0]
        q, k, v = self._qkv(x.unsqueeze(1), rope)
        k_cache, v_cache = cache
        k_cache[:, :, pos] = k[:, :, 0]
        v_cache[:, :, pos] = v[:, :, 0]
        out = self._sdpa(q, k_cache[:, :, : pos + 1], v_cache[:, :, : pos + 1])
        return self.o_proj(out.transpose(1, 2).reshape(b, self.n_heads * self.head_dim))


class MLP(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.res_scale = cfg.scale_depth / math.sqrt(cfg.num_hidden_layers) if cfg.use_mup else 1.0

    def forward(self, x, rope, is_causal: bool, attn_mask=None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, is_causal, attn_mask)
        x = x + h * self.res_scale
        x = x + self.mlp(self.post_attention_layernorm(x)) * self.res_scale
        return x, kv

    def forward_step(self, x, rope, pos, cache):
        x = x + self.self_attn.forward_step(self.input_layernorm(x), rope, pos, cache) * self.res_scale
        return x + self.mlp(self.post_attention_layernorm(x)) * self.res_scale


class StaticKVCache:
    def __init__(self, n_layers, n_kv, head_dim, batch, max_len, device, dtype):
        self.k = torch.zeros(n_layers, batch, n_kv, max_len, head_dim, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.length = 0
        self.max_len = max_len

    def layer(self, i):
        return self.k[i], self.v[i]

    def fill(self, kvs: list[tuple[torch.Tensor, torch.Tensor]]):
        n = kvs[0][0].shape[2]
        if n > self.max_len:
            raise ValueError(f"prompt of {n} positions exceeds KV cache size {self.max_len}")
        for i, (k, v) in enumerate(kvs):
            self.k[i, :, :, :n] = k
            self.v[i, :, :, :n] = v
        self.length = n

    def next_pos(self) -> int:
        if self.length >= self.max_len:
            raise RuntimeError("KV cache is full")
        p = self.length
        self.length += 1
        return p


class MiniCPMModel(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.vocab_size > 0:
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rope = None if cfg.no_rope else LongRoPE(cfg)
        self.kv_cache: StaticKVCache | None = None
        self.gradient_checkpointing = False

    def forward(self, x: torch.Tensor, is_causal: bool = True, attn_mask: torch.Tensor | None = None):
        rope = None
        if self.rope is not None:
            rope = self.rope(torch.arange(x.shape[1], device=x.device))
        kvs = []
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x, kv = checkpoint(layer, x, rope, is_causal, attn_mask, use_reentrant=False)
            else:
                x, kv = layer(x, rope, is_causal, attn_mask)
            kvs.append(kv)
        return self.norm(x), kvs

    def setup_cache(self, batch: int, max_len: int, device, dtype):
        c = self.cfg
        self.kv_cache = StaticKVCache(c.num_hidden_layers, c.num_key_value_heads, c.head_dim, batch, max_len, device, dtype)

    def forward_step(self, x: torch.Tensor) -> torch.Tensor:
        """Append one position (``x``: [B, H]) using the KV cache, return its hidden state."""
        pos = self.kv_cache.next_pos()
        rope = None
        if self.rope is not None:
            rope = self.rope(torch.tensor([pos], device=x.device))
        for i, layer in enumerate(self.layers):
            x = layer.forward_step(x, rope, pos, self.kv_cache.layer(i))
        return self.norm(x)
