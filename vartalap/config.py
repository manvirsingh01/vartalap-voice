"""Model configuration.

Reads the same ``config.json`` that VoxCPM1.5 / VoxCPM2 ship with, so a checkpoint directory from
Hugging Face (or one produced by ``vartalap export``) can be loaded as-is. ``variant`` is "v15" or "v2";
the differences between them are listed in REPORT.md section 4.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class RopeScaling:
    type: str = "longrope"
    long_factor: list[float] = field(default_factory=list)
    short_factor: list[float] = field(default_factory=list)
    original_max_position_embeddings: int = 32768


@dataclass
class LMConfig:
    """One MiniCPM-4 transformer stack (used by base LM, residual LM, LocEnc and LocDiT)."""

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    num_hidden_layers: int = 24
    kv_channels: int | None = None
    vocab_size: int = 73448
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: RopeScaling | None = None
    use_mup: bool = False
    scale_emb: float = 12.0
    dim_model_base: int = 256
    scale_depth: float = 1.4
    no_rope: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2

    @property
    def head_dim(self) -> int:
        return self.kv_channels or self.hidden_size // self.num_attention_heads


@dataclass
class StackConfig:
    """LocEnc / LocDiT width settings (everything else is inherited from the LM config)."""

    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 8
    kv_channels: int | None = None


@dataclass
class CFMConfig:
    sigma_min: float = 1e-6
    solver: str = "euler"
    t_scheduler: str = "log-norm"
    training_cfg_rate: float = 0.1
    inference_cfg_rate: float = 2.0


@dataclass
class AudioVAEConfig:
    encoder_dim: int = 128
    encoder_rates: list[int] = field(default_factory=lambda: [2, 5, 8, 8])
    latent_dim: int = 64
    decoder_dim: int = 2048
    decoder_rates: list[int] = field(default_factory=lambda: [8, 6, 5, 2, 2, 2])
    depthwise: bool = True
    sample_rate: int = 16000
    out_sample_rate: int | None = 48000
    sr_bin_boundaries: list[int] | None = field(default_factory=lambda: [20000, 30000, 40000])
    # v2 encoder blocks pass output_padding=stride%2 into the causal conv; v1 does not.
    encoder_output_padding: bool = True

    @property
    def hop_length(self) -> int:
        n = 1
        for r in self.encoder_rates:
            n *= r
        return n

    @property
    def decode_hop_length(self) -> int:
        n = 1
        for r in self.decoder_rates:
            n *= r
        return n

    @property
    def output_rate(self) -> int:
        return self.out_sample_rate or self.sample_rate


@dataclass
class ModelConfig:
    variant: str = "v2"  # "v15" or "v2"
    lm: LMConfig = field(default_factory=LMConfig)
    encoder: StackConfig = field(default_factory=StackConfig)
    dit: StackConfig = field(default_factory=StackConfig)
    cfm: CFMConfig = field(default_factory=CFMConfig)
    vae: AudioVAEConfig = field(default_factory=AudioVAEConfig)
    patch_size: int = 4
    feat_dim: int = 64
    residual_lm_num_layers: int = 8
    residual_lm_no_rope: bool = False
    fsq_latent_dim: int = 512
    fsq_scale: int = 9
    max_length: int = 8192

    # ---- derived sub-stack configs -------------------------------------------------------------
    def residual_lm_config(self) -> LMConfig:
        c = copy.deepcopy(self.lm)
        c.num_hidden_layers = self.residual_lm_num_layers
        c.vocab_size = 0
        c.no_rope = self.residual_lm_no_rope
        return c

    def _stack(self, s: StackConfig) -> LMConfig:
        c = copy.deepcopy(self.lm)
        c.hidden_size = s.hidden_dim
        c.intermediate_size = s.ffn_dim
        c.num_attention_heads = s.num_heads
        c.num_hidden_layers = s.num_layers
        c.kv_channels = s.kv_channels
        c.vocab_size = 0
        c.no_rope = False
        return c

    def encoder_lm_config(self) -> LMConfig:
        return self._stack(self.encoder)

    def dit_lm_config(self) -> LMConfig:
        return self._stack(self.dit)

    @property
    def is_v2(self) -> bool:
        return self.variant == "v2"

    # ---- (de)serialisation ---------------------------------------------------------------------
    @classmethod
    def from_voxcpm_json(cls, data: dict[str, Any]) -> "ModelConfig":
        variant = "v2" if data.get("architecture", "voxcpm") == "voxcpm2" else "v15"
        lm_raw = dict(data["lm_config"])
        rs = lm_raw.pop("rope_scaling", None)
        lm = _build(LMConfig, lm_raw)
        lm.rope_scaling = _build(RopeScaling, rs) if rs else None

        dit_raw = dict(data.get("dit_config", {}))
        cfm = _build(CFMConfig, dit_raw.pop("cfm_config", {}))

        vae_raw = dict(data.get("audio_vae_config") or {})
        vae = _build(AudioVAEConfig, vae_raw)
        if variant == "v15":
            # VoxCPM1.5's AudioVAE (v1): symmetric codec, no sample-rate conditioning.
            vae.out_sample_rate = vae_raw.get("out_sample_rate")
            vae.sr_bin_boundaries = vae_raw.get("sr_bin_boundaries")
            vae.encoder_output_padding = False
            vae.encoder_dim = vae_raw.get("encoder_dim", 128)
            vae.decoder_dim = vae_raw.get("decoder_dim", 1536)

        return cls(
            variant=variant,
            lm=lm,
            encoder=_build(StackConfig, data.get("encoder_config", {})),
            dit=_build(StackConfig, dit_raw),
            cfm=cfm,
            vae=vae,
            patch_size=data.get("patch_size", 4),
            feat_dim=data.get("feat_dim", 64),
            residual_lm_num_layers=data.get("residual_lm_num_layers", 8),
            residual_lm_no_rope=data.get("residual_lm_no_rope", False),
            fsq_latent_dim=data.get("scalar_quantization_latent_dim", 512),
            fsq_scale=data.get("scalar_quantization_scale", 9),
            max_length=data.get("max_length", 8192),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "ModelConfig":
        path = Path(path)
        if path.is_dir():
            path = path / "config.json"
        return cls.from_voxcpm_json(json.loads(path.read_text(encoding="utf-8")))

    def to_voxcpm_json(self) -> dict[str, Any]:
        """Write back in VoxCPM's format so exported checkpoints stay interchangeable."""
        lm = asdict(self.lm)
        lm.pop("no_rope", None)
        dit = asdict(self.dit)
        dit["cfm_config"] = asdict(self.cfm)
        vae = asdict(self.vae)
        vae.pop("encoder_output_padding", None)
        if not self.is_v2:
            vae.pop("out_sample_rate", None)
            vae.pop("sr_bin_boundaries", None)
        return {
            "architecture": "voxcpm2" if self.is_v2 else "voxcpm",
            "lm_config": lm,
            "patch_size": self.patch_size,
            "feat_dim": self.feat_dim,
            "scalar_quantization_latent_dim": self.fsq_latent_dim,
            "scalar_quantization_scale": self.fsq_scale,
            "residual_lm_num_layers": self.residual_lm_num_layers,
            "residual_lm_no_rope": self.residual_lm_no_rope,
            "encoder_config": asdict(self.encoder),
            "dit_config": dit,
            "audio_vae_config": vae,
            "max_length": self.max_length,
        }

    @classmethod
    def tiny(cls, variant: str = "v2") -> "ModelConfig":
        """A few-million-parameter config with the real topology, for tests and smoke runs."""
        lm = LMConfig(
            hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=2, vocab_size=128, max_position_embeddings=512,
            rope_scaling=RopeScaling(long_factor=[1.0] * 8, short_factor=[1.0] * 8, original_max_position_embeddings=512),
        )
        stack = StackConfig(hidden_dim=32, ffn_dim=64, num_heads=4, num_layers=2, kv_channels=16)
        if variant == "v2":
            vae = AudioVAEConfig(encoder_dim=8, encoder_rates=[2, 5, 8, 8], latent_dim=16, decoder_dim=64,
                                 decoder_rates=[8, 6, 5, 2, 2, 2])
        else:
            vae = AudioVAEConfig(encoder_dim=8, encoder_rates=[2, 3, 6, 7, 7], latent_dim=16, decoder_dim=64,
                                 decoder_rates=[7, 7, 6, 3, 2], sample_rate=44100, out_sample_rate=None,
                                 sr_bin_boundaries=None, encoder_output_padding=False)
        return cls(variant=variant, lm=lm, encoder=stack, dit=copy.deepcopy(stack), vae=vae, patch_size=4,
                   feat_dim=16, residual_lm_num_layers=2, residual_lm_no_rope=variant == "v2",
                   fsq_latent_dim=16, max_length=512)


def _build(cls, raw: dict[str, Any] | None):
    raw = raw or {}
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in names})
