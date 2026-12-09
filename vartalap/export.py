"""Turn training output into a standalone checkpoint directory.

- LoRA run: merge an adapter into the base weights (``merge_adapter``), or ship the adapter alone and pass it
  to ``VoiceEngine.from_pretrained(..., adapter=...)``.
- Full fine-tune run: write the weights from ``last.pt`` (``export_full_run``).

The output has VoxCPM's layout, so it also loads in the upstream ``voxcpm`` package.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .train.lora import load_adapter, merge_lora
from .weights import load_model, save_checkpoint


def merge_adapter(base: str | Path, adapter: str | Path, out: str | Path, dtype: torch.dtype = torch.bfloat16):
    model = load_model(base, device="cpu", dtype=torch.float32)
    load_adapter(model, adapter)
    merge_lora(model)
    model.to(dtype)
    model.audio_vae.float()
    return save_checkpoint(model, out, tokenizer_src=base)


def export_full_run(base: str | Path, run_dir: str | Path, out: str | Path, dtype: torch.dtype = torch.bfloat16):
    model = load_model(base, device="cpu", dtype=torch.float32)
    state = torch.load(Path(run_dir) / "last.pt", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["weights"], strict=False)
    if unexpected:
        raise KeyError(f"unexpected keys in run checkpoint: {unexpected[:5]}")
    model.to(dtype)
    model.audio_vae.float()
    return save_checkpoint(model, out, tokenizer_src=base)
