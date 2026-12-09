"""VartalapTTS: tokenizer-free autoregressive diffusion TTS (VoxCPM-compatible architecture).

Pipeline per LM step (one *patch* = ``patch_size`` VAE latent frames = 160 ms):

    text ids ─ embed ─┐
                      ├─ base_lm (causal) ─ FSQ (audio positions) ─┐
    latent patches ─ LocEnc ─ enc_to_lm_proj ─┘                     ├─ residual_lm (causal)
                                                                    │
    DiT condition = lm_to_dit_proj(base) ⊕ res_to_dit_proj(residual) ─ LocDiT flow matching ─ next patch
    stop_head(stop_proj(base)) decides when to end.

``⊕`` is a sum in v1.5 and a concatenation (two DiT prefix tokens) in v2; v2 also fuses the residual LM input
with ``fusion_concat_proj`` instead of a sum. Sequence layout and special tokens follow VoxCPM:

    [103 ref_patches 104] text 101 target_patches 102
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .modules.audiovae import AudioVAE
from .modules.cfm import FlowMatching
from .modules.local import LocDiT, LocEnc, ScalarQuantizer
from .modules.minicpm import MiniCPMModel

AUDIO_START, AUDIO_END, REF_START, REF_END = 101, 102, 103, 104


@dataclass
class Batch:
    """Packed training/inference sequence. Shapes: tokens/masks [B, T]; feats [B, T, P, D]."""

    text_tokens: torch.Tensor
    text_mask: torch.Tensor
    audio_feats: torch.Tensor
    audio_mask: torch.Tensor
    loss_mask: torch.Tensor | None = None
    stop_labels: torch.Tensor | None = None
    pad_mask: torch.Tensor | None = None  # 1 = real position (for right-padded batches)

    def to(self, device, dtype=None):
        def mv(x, float_like=False):
            if x is None:
                return None
            return x.to(device, dtype=dtype) if (float_like and dtype is not None) else x.to(device)

        return Batch(mv(self.text_tokens), mv(self.text_mask), mv(self.audio_feats, True), mv(self.audio_mask),
                     mv(self.loss_mask), mv(self.stop_labels), mv(self.pad_mask))


class VartalapTTS(nn.Module):
    def __init__(self, cfg: ModelConfig, with_vae: bool = True):
        super().__init__()
        self.cfg = cfg
        lm = cfg.lm
        H = lm.hidden_size
        self.base_lm = MiniCPMModel(lm)
        self.residual_lm = MiniCPMModel(cfg.residual_lm_config())
        self.feat_encoder = LocEnc(cfg.encoder_lm_config(), cfg.feat_dim)
        dit = LocDiT(cfg.dit_lm_config(), cfg.feat_dim, separate_mu_tokens=cfg.is_v2)
        self.feat_decoder = FlowMatching(cfg.cfm, dit, cfg.feat_dim)
        self.fsq_layer = ScalarQuantizer(H, H, cfg.fsq_latent_dim, cfg.fsq_scale)
        self.enc_to_lm_proj = nn.Linear(cfg.encoder.hidden_dim, H)
        self.lm_to_dit_proj = nn.Linear(H, cfg.dit.hidden_dim)
        self.res_to_dit_proj = nn.Linear(H, cfg.dit.hidden_dim)
        if cfg.is_v2:
            self.fusion_concat_proj = nn.Linear(2 * H, H)
        self.stop_proj = nn.Linear(H, H)
        self.stop_head = nn.Linear(H, 2, bias=False)
        # The VAE is kept outside the trainable graph; it is always fp32 and frozen.
        self.audio_vae = AudioVAE(cfg.vae) if with_vae else None

    # ------------------------------------------------------------------ helpers
    @property
    def patch_size(self) -> int:
        return self.cfg.patch_size

    @property
    def dtype(self) -> torch.dtype:
        return self.stop_proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.stop_proj.weight.device

    def _text_scale(self) -> float:
        return self.cfg.lm.scale_emb if self.cfg.lm.use_mup else 1.0

    def _residual_input(self, lm_out, feat_embed):
        if self.cfg.is_v2:
            return self.fusion_concat_proj(torch.cat((lm_out, feat_embed), dim=-1))
        return lm_out + feat_embed

    def _dit_condition(self, lm_hidden, res_hidden):
        a, b = self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(res_hidden)
        return torch.cat((a, b), dim=-1) if self.cfg.is_v2 else a + b

    def _stop_logits(self, lm_hidden):
        return self.stop_head(F.silu(self.stop_proj(lm_hidden)))

    def set_gradient_checkpointing(self, on: bool = True):
        for m in self.modules():
            if isinstance(m, MiniCPMModel):
                m.gradient_checkpointing = on

    def _encode_prefix(self, b: Batch):
        """Shared prefill: returns (lm_out after FSQ, feat_embed, residual_out, base kv, residual kv)."""
        dt = self.dtype
        text_mask = b.text_mask.to(dt).unsqueeze(-1)
        audio_mask = b.audio_mask.to(dt).unsqueeze(-1)
        feat_embed = self.enc_to_lm_proj(self.feat_encoder(b.audio_feats.to(dt)))
        text_embed = self.base_lm.embed_tokens(b.text_tokens.long()) * self._text_scale()
        x = text_mask * text_embed + audio_mask * feat_embed
        lm_out, base_kv = self.base_lm(x, is_causal=True)
        lm_out = self.fsq_layer(lm_out) * audio_mask + lm_out * text_mask
        res_out, res_kv = self.residual_lm(self._residual_input(lm_out, audio_mask * feat_embed), is_causal=True)
        return lm_out, feat_embed, res_out, base_kv, res_kv

    # ------------------------------------------------------------------ training
    def forward(self, b: Batch) -> dict[str, torch.Tensor]:
        """Teacher-forced losses. Position t predicts patch t from LM states at t-1 and patch t-1 as DiT prefix."""
        B, T, P, D = b.audio_feats.shape
        lm_out, _, res_out, _, _ = self._encode_prefix(b)
        shift = lambda h: torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), dim=1)  # noqa: E731
        lm_hidden, res_hidden = shift(lm_out), shift(res_out)

        loss_mask = b.loss_mask.float()
        sel = loss_mask.reshape(-1) > 0  # only run the DiT where there is something to learn (saves VRAM)
        mu = self._dit_condition(lm_hidden, res_hidden).reshape(B * T, -1)[sel]
        feats = b.audio_feats.to(self.dtype)
        target = feats.reshape(B * T, P, D)[sel].transpose(1, 2)
        cond = shift(feats).reshape(B * T, P, D)[sel].transpose(1, 2)
        diff_loss = self.feat_decoder.loss(target, mu, cond) if sel.any() else lm_out.sum() * 0

        stop_logits = self._stop_logits(lm_hidden).float()
        stop_ce = F.cross_entropy(stop_logits.transpose(1, 2), b.stop_labels.long(), reduction="none")
        stop_loss = (stop_ce * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
        return {"diff": diff_loss, "stop": stop_loss}

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate_latents(
        self,
        b: Batch,
        min_len: int = 2,
        max_len: int = 2000,
        n_steps: int = 10,
        cfg_value: float = 2.0,
        generator: torch.Generator | None = None,
    ):
        """Autoregressively yield predicted patches ``[1, P, D]`` until the stop head fires (batch size 1)."""
        lm_out, _, res_out, base_kv, res_kv = self._encode_prefix(b)
        n = lm_out.shape[1]
        cache_len = min(self.cfg.max_length, n + max_len + 1)
        self.base_lm.setup_cache(1, cache_len, self.device, self.dtype)
        self.residual_lm.setup_cache(1, cache_len, self.device, self.dtype)
        self.base_lm.kv_cache.fill(base_kv)
        self.residual_lm.kv_cache.fill(res_kv)

        lm_hidden, res_hidden = lm_out[:, -1], res_out[:, -1]
        prev = b.audio_feats[:, -1].to(self.dtype)  # [1, P, D] (zeros unless continuing a prompt)
        for i in range(max_len):
            mu = self._dit_condition(lm_hidden, res_hidden)
            patch = self.feat_decoder.sample(mu, prev.transpose(1, 2), self.patch_size, n_steps, cfg_value,
                                             generator=generator).transpose(1, 2)
            yield patch
            if i > min_len and self._stop_logits(lm_hidden).argmax(-1)[0].item() == 1:
                break
            if self.base_lm.kv_cache.length >= cache_len:
                break
            emb = self.enc_to_lm_proj(self.feat_encoder(patch.unsqueeze(1)))[:, 0]
            lm_hidden = self.fsq_layer(self.base_lm.forward_step(emb))
            res_hidden = self.residual_lm.forward_step(self._residual_input(lm_hidden, emb))
            prev = patch

    def free_caches(self):
        self.base_lm.kv_cache = None
        self.residual_lm.kv_cache = None
