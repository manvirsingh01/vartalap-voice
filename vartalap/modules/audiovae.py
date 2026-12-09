"""Causal convolutional audio VAE (DAC-style, Snake activations, weight-normalised convs).

One implementation covers both codecs:
- v1 (VoxCPM1.5): 44.1 kHz in and out.
- v2 (VoxCPM2): 16 kHz in, 48 kHz out, decoder stages FiLM-conditioned on a target sample-rate bucket.

Weight norm is implemented directly (``weight_g`` / ``weight_v`` parameters), so checkpoints load with the
original key names and no deprecated torch API is needed. Streaming decode keeps each causal conv's left context
between calls, so a latent patch can be decoded on its own without overlap.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AudioVAEConfig


def _wn(v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return v * (g / v.flatten(1).norm(dim=1).view(-1, *([1] * (v.dim() - 1))))


class _StreamMixin:
    stream_state: dict | None = None  # set by AudioVAE.streaming(); None = offline


class CausalConv1d(nn.Module, _StreamMixin):
    def __init__(self, cin, cout, kernel_size, stride=1, dilation=1, groups=1, padding=0, output_padding=0, bias=True):
        super().__init__()
        self.stride, self.dilation, self.groups = stride, dilation, groups
        self.left_pad = padding * 2 - output_padding
        self.weight_v = nn.Parameter(torch.empty(cout, cin // groups, kernel_size))
        self.weight_g = nn.Parameter(torch.ones(cout, 1, 1))
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None
        nn.init.trunc_normal_(self.weight_v, std=0.02)
        with torch.no_grad():
            self.weight_g.copy_(self.weight_v.flatten(1).norm(dim=1).view(-1, 1, 1))

    def forward(self, x):
        p = self.left_pad
        st = self.stream_state
        if st is not None and p > 0:
            prev = st.get(id(self))
            x_pad = torch.cat([prev, x], -1) if prev is not None else F.pad(x, (p, 0))
            st[id(self)] = x_pad[..., -p:].detach()
        else:
            x_pad = F.pad(x, (p, 0))
        return F.conv1d(x_pad, _wn(self.weight_v, self.weight_g), self.bias, self.stride, 0, self.dilation, self.groups)


class CausalConvTranspose1d(nn.Module, _StreamMixin):
    def __init__(self, cin, cout, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.stride, self.kernel_size = stride, kernel_size
        self.trim = padding * 2 - output_padding
        self.weight_v = nn.Parameter(torch.empty(cin, cout, kernel_size))
        self.weight_g = nn.Parameter(torch.ones(cin, 1, 1))
        self.bias = nn.Parameter(torch.zeros(cout))
        nn.init.trunc_normal_(self.weight_v, std=0.02)
        with torch.no_grad():
            self.weight_g.copy_(self.weight_v.flatten(1).norm(dim=1).view(-1, 1, 1))

    def _conv(self, x):
        return F.conv_transpose1d(x, _wn(self.weight_v, self.weight_g), self.bias, self.stride)

    def forward(self, x):
        st = self.stream_state
        ctx = (self.kernel_size - 1) // self.stride
        if st is None or ctx == 0:
            return self._conv(x)[..., : -self.trim]
        prev = st.get(id(self))
        x_full = torch.cat([prev, x], -1) if prev is not None else F.pad(x, (ctx, 0))
        st[id(self)] = x_full[..., -ctx:].detach()
        out = self._conv(x_full)
        return out[..., ctx * self.stride : -self.trim]


class Snake1d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, ch, 1))

    def forward(self, x):
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class ResidualUnit(nn.Module):
    def __init__(self, dim, dilation, groups):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(dim),
            CausalConv1d(dim, dim, 7, dilation=dilation, padding=3 * dilation, groups=groups),
            Snake1d(dim),
            CausalConv1d(dim, dim, 1),
        )

    def forward(self, x):
        return x + self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, out_dim, stride, groups, output_padding: bool):
        super().__init__()
        d = out_dim // 2
        self.block = nn.Sequential(
            ResidualUnit(d, 1, groups), ResidualUnit(d, 3, groups), ResidualUnit(d, 9, groups),
            Snake1d(d),
            CausalConv1d(d, out_dim, 2 * stride, stride=stride, padding=math.ceil(stride / 2),
                         output_padding=(stride % 2) if output_padding else 0),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, cfg: AudioVAEConfig):
        super().__init__()
        d = cfg.encoder_dim
        blocks: list[nn.Module] = [CausalConv1d(1, d, 7, padding=3)]
        for s in cfg.encoder_rates:
            d *= 2
            blocks.append(EncoderBlock(d, s, d // 2 if cfg.depthwise else 1, cfg.encoder_output_padding))
        self.block = nn.Sequential(*blocks)
        self.fc_mu = CausalConv1d(d, cfg.latent_dim, 3, padding=1)
        self.fc_logvar = CausalConv1d(d, cfg.latent_dim, 3, padding=1)

    def forward(self, x):
        return self.fc_mu(self.block(x))


class DecoderBlock(nn.Module):
    def __init__(self, cin, cout, stride, groups):
        super().__init__()
        self.input_channels = cin
        self.block = nn.Sequential(
            Snake1d(cin),
            CausalConvTranspose1d(cin, cout, 2 * stride, stride, math.ceil(stride / 2), stride % 2),
            ResidualUnit(cout, 1, groups), ResidualUnit(cout, 3, groups), ResidualUnit(cout, 9, groups),
        )

    def forward(self, x):
        return self.block(x)


class SampleRateFiLM(nn.Module):
    def __init__(self, dim, buckets):
        super().__init__()
        self.scale_embed = nn.Embedding(buckets, dim)
        self.bias_embed = nn.Embedding(buckets, dim)
        nn.init.ones_(self.scale_embed.weight)
        nn.init.zeros_(self.bias_embed.weight)

    def forward(self, x, idx):
        return x * self.scale_embed(idx).unsqueeze(-1) + self.bias_embed(idx).unsqueeze(-1)


class Decoder(nn.Module):
    def __init__(self, cfg: AudioVAEConfig):
        super().__init__()
        ch, cin = cfg.decoder_dim, cfg.latent_dim
        if cfg.depthwise:
            layers: list[nn.Module] = [CausalConv1d(cin, cin, 7, padding=3, groups=cin), CausalConv1d(cin, ch, 1)]
        else:
            layers = [CausalConv1d(cin, ch, 7, padding=3)]
        out = ch
        for i, s in enumerate(cfg.decoder_rates):
            i_dim, out = ch // 2**i, ch // 2 ** (i + 1)
            layers.append(DecoderBlock(i_dim, out, s, out if cfg.depthwise else 1))
        layers += [Snake1d(out), CausalConv1d(out, 1, 7, padding=3), nn.Tanh()]
        self.model = nn.ModuleList(layers)
        if cfg.sr_bin_boundaries:
            self.register_buffer("sr_bin_boundaries", torch.tensor(cfg.sr_bin_boundaries, dtype=torch.int32))
            n = len(cfg.sr_bin_boundaries) + 1
            self.sr_cond_model = nn.ModuleList(
                SampleRateFiLM(m.input_channels, n) if isinstance(m, DecoderBlock) else None for m in layers
            )
        else:
            self.sr_bin_boundaries = None
            self.sr_cond_model = None

    def forward(self, z, sr: torch.Tensor | None = None):
        idx = torch.bucketize(sr, self.sr_bin_boundaries) if self.sr_cond_model is not None else None
        for i, layer in enumerate(self.model):
            if self.sr_cond_model is not None and self.sr_cond_model[i] is not None:
                z = self.sr_cond_model[i](z, idx)
            z = layer(z)
        return z


class AudioVAE(nn.Module):
    def __init__(self, cfg: AudioVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.sample_rate = cfg.sample_rate
        self.out_sample_rate = cfg.output_rate
        self.hop_length = cfg.hop_length
        self.decode_hop_length = cfg.decode_hop_length
        self.latent_dim = cfg.latent_dim

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] or [B, 1, T] at ``sample_rate`` -> latents [B, D, T/hop] (posterior mean)."""
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        pad = (-wav.shape[-1]) % self.hop_length
        return self.encoder(F.pad(wav, (0, pad)))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B, D, T] -> wav [B, 1, T * decode_hop] at ``out_sample_rate``."""
        sr = None
        if self.decoder.sr_cond_model is not None:
            sr = torch.full((z.shape[0],), self.out_sample_rate, device=z.device, dtype=torch.int32)
        return self.decoder(z, sr)

    @contextmanager
    def streaming(self):
        """Inside this context, successive ``decode`` calls continue one causal stream."""
        state: dict = {}
        mods = [m for m in self.decoder.modules() if isinstance(m, _StreamMixin)]
        for m in mods:
            m.stream_state = state
        try:
            yield self
        finally:
            for m in mods:
                m.stream_state = None
