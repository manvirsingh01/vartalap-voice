"""Conditional flow matching around the LocDiT estimator: Euler sampler with CFG-Zero* and the training loss.

Convention (same as VoxCPM): ``x_t = (1 - t) * x_data + t * noise``, the network predicts ``v = noise - x_data``,
sampling integrates from t=1 (noise) to t=0 (data).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CFMConfig
from .local import LocDiT


class FlowMatching(nn.Module):
    def __init__(self, cfg: CFMConfig, estimator: LocDiT, in_channels: int):
        super().__init__()
        self.cfg = cfg
        self.in_channels = in_channels
        self.estimator = estimator

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(
        self,
        mu: torch.Tensor,
        cond: torch.Tensor,
        patch_size: int,
        n_steps: int = 10,
        cfg_value: float = 2.0,
        temperature: float = 1.0,
        sway: float = 1.0,
        cfg_zero_star: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """mu: [B, Hmu], cond: [B, C, P'] -> patch [B, C, P]"""
        b = mu.shape[0]
        x = torch.randn((b, self.in_channels, patch_size), device=mu.device, dtype=mu.dtype, generator=generator)
        x = x * temperature
        t_span = torch.linspace(1, 0, n_steps + 1, device=mu.device, dtype=mu.dtype)
        t_span = t_span + sway * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)

        t, dt = t_span[0], t_span[0] - t_span[1]
        zero_init_steps = max(1, int(len(t_span) * 0.04))
        mu2 = torch.cat([mu, torch.zeros_like(mu)], 0)  # conditional / unconditional
        cond2 = torch.cat([cond, cond], 0)
        for step in range(1, len(t_span)):
            if cfg_zero_star and step <= zero_init_steps:
                v = torch.zeros_like(x)
            else:
                tt = t.expand(2 * b)
                out = self.estimator(torch.cat([x, x], 0), mu2, tt, cond2, torch.zeros_like(tt))
                v_c, v_u = out[:b], out[b:]
                if cfg_zero_star:
                    pos, neg = v_c.reshape(b, -1), v_u.reshape(b, -1)
                    s = (pos * neg).sum(1, keepdim=True) / ((neg**2).sum(1, keepdim=True) + 1e-8)
                    s = s.view(b, 1, 1)
                else:
                    s = 1.0
                v = v_u * s + cfg_value * (v_c - v_u * s)
            x = x - dt * v
            t = t - dt
            if step < len(t_span) - 1:
                dt = t - t_span[step + 1]
        return x

    # ------------------------------------------------------------------ training
    def sample_t(self, n: int, device, dtype) -> torch.Tensor:
        if self.cfg.t_scheduler == "log-norm":
            return torch.sigmoid(torch.randn(n, device=device, dtype=dtype) - 0.4)
        return torch.rand(n, device=device, dtype=dtype)

    def loss(self, x1: torch.Tensor, mu: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor | None = None):
        """x1: [N, C, P] target patches; mu: [N, Hmu]; cond: [N, C, P]; mask: [N, P] (1 = supervise)."""
        n = x1.shape[0]
        if self.training and self.cfg.training_cfg_rate > 0:
            keep = (torch.rand(n, device=x1.device) > self.cfg.training_cfg_rate).to(mu.dtype)
            mu = mu * keep.view(-1, 1)
        t = self.sample_t(n, x1.device, x1.dtype)
        z = torch.randn_like(x1)
        y = (1 - t.view(-1, 1, 1)) * x1 + t.view(-1, 1, 1) * z
        pred = self.estimator(y, mu, t, cond, torch.zeros_like(t))
        per_frame = F.mse_loss(pred.float(), (z - x1).float(), reduction="none").mean(dim=1)  # [N, P]
        if mask is None:
            return per_frame.mean()
        mask = mask.float()
        return (per_frame * mask).sum() / mask.sum().clamp(min=1.0)
