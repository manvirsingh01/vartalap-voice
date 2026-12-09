"""Load VoxCPM / Vartalap checkpoints into :class:`VartalapTTS`.

A checkpoint directory contains ``config.json``, ``model.safetensors``, ``audiovae.pth`` (or
``audiovae.safetensors``) and tokenizer files: exactly what Hugging Face ``openbmb/VoxCPM1.5`` and
``openbmb/VoxCPM2`` ship, and what ``vartalap export`` writes.

The model is built on the ``meta`` device first, so a 2.3B-parameter model never exists in fp32: weights are
streamed from the memory-mapped safetensors file straight into their final dtype and device.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open

from .config import ModelConfig
from .model import VartalapTTS
from .modules.minicpm import LongRoPE

HF_REPOS = {"v15": "openbmb/VoxCPM1.5", "v2": "openbmb/VoxCPM2"}
_FILES = ["config.json", "model.safetensors", "audiovae.pth", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json"]


def download_pretrained(variant: str, dest: str | Path | None = None) -> Path:
    """Download the pretrained checkpoint (Apache-2.0) from Hugging Face; returns the local directory."""
    from huggingface_hub import snapshot_download

    repo = HF_REPOS[variant]
    return Path(snapshot_download(repo, local_dir=str(dest) if dest else None, allow_patterns=_FILES))


def resolve_device(device: str | None = "auto") -> torch.device:
    if device in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def default_dtype(device: torch.device) -> torch.dtype:
    """bf16 on GPUs that have it, fp16 on older CUDA (T4), fp32 on MPS/CPU (low precision drifts there)."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return torch.float32


def _read_vae_state(ckpt: Path) -> dict[str, torch.Tensor]:
    st = ckpt / "audiovae.safetensors"
    if st.exists():
        from safetensors.torch import load_file

        return load_file(str(st))
    sd = torch.load(ckpt / "audiovae.pth", map_location="cpu", weights_only=True)
    return sd.get("state_dict", sd)


def build_empty(cfg: ModelConfig, device: torch.device, dtype: torch.dtype, with_vae: bool = True) -> VartalapTTS:
    """Allocate an uninitialised model: LM parts in ``dtype``, VAE in fp32, RoPE tables rebuilt."""
    with torch.device("meta"):
        model = VartalapTTS(cfg, with_vae=with_vae)
    model.to(dtype)
    if model.audio_vae is not None:
        model.audio_vae.float()
    model.to_empty(device=device)
    for m in model.modules():
        if isinstance(m, LongRoPE):
            m.build(device)
    return model


def load_model(
    ckpt_dir: str | Path,
    device: str | torch.device | None = "auto",
    dtype: torch.dtype | None = None,
    with_vae: bool = True,
    strict: bool = True,
) -> VartalapTTS:
    ckpt = Path(ckpt_dir)
    cfg = ModelConfig.from_file(ckpt)
    device = resolve_device(device) if not isinstance(device, torch.device) else device
    dtype = dtype or default_dtype(device)
    model = build_empty(cfg, device, dtype, with_vae)
    params = dict(model.named_parameters())
    params.update(dict(model.named_buffers()))
    seen: set[str] = set()

    def put(name: str, tensor: torch.Tensor):
        if name not in params:
            if strict:
                raise KeyError(f"unexpected tensor in checkpoint: {name}")
            return
        dst = params[name]
        if tuple(dst.shape) != tuple(tensor.shape):
            raise ValueError(f"shape mismatch for {name}: checkpoint {tuple(tensor.shape)} vs model {tuple(dst.shape)}")
        with torch.no_grad():
            dst.copy_(tensor.to(device=device, dtype=dst.dtype))
        seen.add(name)

    with safe_open(str(ckpt / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            put(k, f.get_tensor(k))
    if with_vae:
        for k, v in _read_vae_state(ckpt).items():
            put(f"audio_vae.{k}", v)

    persistent = {n for n, _ in model.named_parameters()} | {
        n for n, _ in model.named_buffers() if n.rsplit(".", 1)[-1] not in ("cos_cached", "sin_cached")
    }
    missing = sorted(persistent - seen)
    if missing and strict:
        raise KeyError(f"{len(missing)} model tensors missing from checkpoint, e.g. {missing[:5]}")
    return model.eval()


def save_checkpoint(model: VartalapTTS, out_dir: str | Path, tokenizer_src: str | Path | None = None):
    """Write a self-contained checkpoint directory (VoxCPM-compatible layout)."""
    import json
    import shutil

    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(model.cfg.to_voxcpm_json(), indent=2), encoding="utf-8")
    sd = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items() if not k.startswith("audio_vae.")}
    save_file(sd, str(out / "model.safetensors"))
    if model.audio_vae is not None:
        vae = {k: v.detach().contiguous().cpu() for k, v in model.audio_vae.state_dict().items()}
        save_file(vae, str(out / "audiovae.safetensors"))
    if tokenizer_src:
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = Path(tokenizer_src) / name
            if src.exists() and src.resolve() != (out / name).resolve():
                shutil.copy(src, out / name)
    return out
