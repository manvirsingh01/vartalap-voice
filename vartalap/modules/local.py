"""Patch-level modules: FSQ bottleneck, LocEnc (patch -> vector) and LocDiT (vector -> patch velocity)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LMConfig
from .minicpm import MiniCPMModel


class ScalarQuantizer(nn.Module):
    """Finite scalar quantization: tanh, round to ``scale`` levels, straight-through gradient."""

    def __init__(self, in_dim: int, out_dim: int, latent_dim: int, scale: int = 9):
        super().__init__()
        self.scale = scale
        self.in_proj = nn.Linear(in_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, out_dim)

    def forward(self, x):
        h = torch.tanh(self.in_proj(x))
        q = torch.round(h * self.scale) / self.scale
        h = h + (q - h).detach() if self.training else q
        return self.out_proj(h)


class LocEnc(nn.Module):
    """Encodes each patch of ``P`` latent frames into one vector via a CLS-style special token."""

    def __init__(self, cfg: LMConfig, input_dim: int):
        super().__init__()
        self.special_token = nn.Parameter(torch.randn(1, 1, 1, cfg.hidden_size))
        self.in_proj = nn.Linear(input_dim, cfg.hidden_size)
        self.encoder = MiniCPMModel(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, P, D] -> [B, T, H]"""
        b, t, p, _ = x.shape
        x = self.in_proj(x)
        x = torch.cat([self.special_token.expand(b, t, 1, -1).to(x.dtype), x], dim=2)
        out, _ = self.encoder(x.reshape(b * t, p + 1, -1), is_causal=False)
        return out[:, 0].reshape(b, t, -1)


def sinusoidal_embedding(t: torch.Tensor, dim: int, scale: float = 1000.0) -> torch.Tensor:
    if t.ndim == 0:
        t = t.unsqueeze(0)
    half = dim // 2
    freqs = torch.exp(torch.arange(half, dtype=t.dtype, device=t.device) * -(math.log(10000) / (half - 1)))
    emb = scale * t.unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimestepMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


class LocDiT(nn.Module):
    """Velocity estimator for flow matching over one patch.

    Sequence fed to the (bidirectional) transformer: ``[mu tokens, time token, cond patch, noisy patch]``.
    v1.5 uses a single mu token added to the time token; v2 feeds ``mu`` as its own tokens (one per
    ``hidden``-sized chunk: the base-LM and residual-LM projections) followed by the time token.
    """

    def __init__(self, cfg: LMConfig, in_channels: int, separate_mu_tokens: bool):
        super().__init__()
        h = cfg.hidden_size
        self.hidden = h
        self.separate_mu_tokens = separate_mu_tokens
        self.in_proj = nn.Linear(in_channels, h)
        self.cond_proj = nn.Linear(in_channels, h)
        self.out_proj = nn.Linear(h, in_channels)
        self.time_mlp = TimestepMLP(h)
        self.delta_time_mlp = TimestepMLP(h)
        self.decoder = MiniCPMModel(cfg)

    def forward(self, x, mu, t, cond, dt):
        """x: [N, C, P] noisy patch; mu: [N, H*k]; t, dt: [N]; cond: [N, C, P'] -> velocity [N, C, P]"""
        x = self.in_proj(x.transpose(1, 2))
        cond = self.cond_proj(cond.transpose(1, 2))
        temb = self.time_mlp(sinusoidal_embedding(t, self.hidden).to(x.dtype))
        temb = temb + self.delta_time_mlp(sinusoidal_embedding(dt, self.hidden).to(x.dtype))
        if self.separate_mu_tokens:
            mu = mu.reshape(x.shape[0], -1, self.hidden)
            prefix = [mu, temb.unsqueeze(1)]
        else:
            mu = mu.reshape(x.shape[0], 1, self.hidden)
            prefix = [mu + temb.unsqueeze(1)]
        n_prefix = sum(p.shape[1] for p in prefix) + cond.shape[1]
        h, _ = self.decoder(torch.cat(prefix + [cond, x], dim=1), is_causal=False)
        return self.out_proj(h[:, n_prefix:]).transpose(1, 2)
