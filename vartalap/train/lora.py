"""LoRA for the Vartalap model.

``LoRALinear`` keeps the wrapped layer's ``weight``/``bias`` names, so a model with LoRA still loads base
checkpoints unchanged. Adapters are saved alone (a few tens of MB) together with the settings needed to re-apply
them, and can be merged into the base weights for export.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoRASettings:
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    lm: bool = True  # base_lm + residual_lm
    dit: bool = True  # feat_decoder.estimator
    encoder: bool = False  # feat_encoder
    proj: bool = True  # small projections between stacks
    targets: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                         "up_proj", "down_proj"])
    proj_targets: list[str] = field(default_factory=lambda: ["enc_to_lm_proj", "lm_to_dit_proj", "res_to_dit_proj",
                                                              "fusion_concat_proj", "stop_proj"])


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.r, self.scaling = r, alpha / r
        dev = base.weight.device
        # LoRA params stay fp32 even when the base is fp16: fp16 Adam updates on tiny deltas underflow.
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True
        self.merged = False

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if not self.enabled or self.merged:
            return out
        h = F.linear(F.linear(self.dropout(x).to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return out + (h * self.scaling).to(out.dtype)

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.weight += (self.lora_B @ self.lora_A * self.scaling).to(self.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.weight -= (self.lora_B @ self.lora_A * self.scaling).to(self.weight.dtype)
            self.merged = False


def _wrap_named(root: nn.Module, names: list[str], s: LoRASettings) -> int:
    count = 0
    for parent in list(root.modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in names and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, s.r, s.alpha, s.dropout))
                count += 1
    return count


def apply_lora(model: nn.Module, s: LoRASettings) -> int:
    """Wrap target layers, freeze everything else. Returns the number of wrapped layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    if s.lm:
        n += _wrap_named(model.base_lm, s.targets, s) + _wrap_named(model.residual_lm, s.targets, s)
    if s.dit:
        n += _wrap_named(model.feat_decoder.estimator, s.targets, s)
    if s.encoder:
        n += _wrap_named(model.feat_encoder, s.targets, s)
    if s.proj:
        for name in s.proj_targets:
            m = getattr(model, name, None)
            if isinstance(m, nn.Linear):
                setattr(model, name, LoRALinear(m, s.r, s.alpha, s.dropout))
                n += 1
    model.lora_settings = s
    return n


def lora_modules(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if ".lora_" in k or k.startswith("lora_")}


def save_adapter(model: nn.Module, path: str | Path, extra_meta: dict | None = None):
    from safetensors.torch import save_file

    meta = {"lora_settings": json.dumps(asdict(model.lora_settings)), "variant": model.cfg.variant}
    meta.update({k: json.dumps(v) for k, v in (extra_meta or {}).items()})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(lora_state_dict(model), str(path), metadata=meta)


def read_adapter(path: str | Path) -> tuple[LoRASettings, dict[str, torch.Tensor], dict]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    settings = LoRASettings(**json.loads(meta["lora_settings"]))
    return settings, tensors, meta


def load_adapter(model: nn.Module, path: str | Path) -> LoRASettings:
    """Apply LoRA (if the model has none yet) and load adapter weights. Strict on names and shapes."""
    settings, tensors, meta = read_adapter(path)
    if meta.get("variant") and meta["variant"] != model.cfg.variant:
        raise ValueError(f"adapter was trained for {meta['variant']}, model is {model.cfg.variant}")
    if not lora_modules(model):
        apply_lora(model, settings)
    elif asdict(getattr(model, "lora_settings", settings)) != asdict(settings):
        raise ValueError("model already has LoRA layers with different settings; reload the base model first")
    sd = model.state_dict()
    for k, v in tensors.items():
        if k not in sd:
            raise KeyError(f"adapter tensor {k} has no matching LoRA layer")
        if sd[k].shape != v.shape:
            raise ValueError(f"adapter tensor {k}: shape {tuple(v.shape)} vs {tuple(sd[k].shape)}")
    missing = [k for k in sd if ".lora_" in k and k not in tensors]
    if missing:
        raise KeyError(f"adapter is missing {len(missing)} LoRA tensors, e.g. {missing[:3]}")
    model.load_state_dict(tensors, strict=False)
    for m in lora_modules(model):
        m.enabled = True
    return settings


def set_lora_enabled(model: nn.Module, on: bool):
    for m in lora_modules(model):
        m.enabled = on


def merge_lora(model: nn.Module) -> nn.Module:
    """Fold LoRA deltas into base weights and replace LoRALinear with plain Linear (for export)."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                child.merge()
                lin = nn.Linear(child.in_features, child.out_features, bias=child.bias is not None,
                                device="meta")
                lin.weight, lin.bias = child.weight, child.bias
                setattr(parent, name, lin)
    if hasattr(model, "lora_settings"):
        del model.lora_settings
    return model
