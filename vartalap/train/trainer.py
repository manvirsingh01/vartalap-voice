"""Fine-tuning loop.

Designed for a Colab T4 (16 GB, fp16 only, sessions that die): frozen fp16 base + fp32 LoRA, autocast with loss
scaling, gradient checkpointing, gradient accumulation, and a resumable checkpoint written every
``save_every`` steps (point ``out_dir`` at Google Drive). Also runs full fine-tuning on bigger GPUs (``mode: full``).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ..data.dataset import BucketBatchSampler, LatentDataset, collate_fn
from ..weights import load_model, resolve_device
from .lora import LoRASettings, apply_lora, lora_state_dict, save_adapter


@dataclass
class TrainConfig:
    base_model: str = "checkpoints/voxcpm2"  # pretrained checkpoint dir
    data: str = "data/prepared/latents"  # output of `vartalap precompute`
    out_dir: str = "runs/my_voice"  # use /content/drive/MyDrive/... on Colab
    mode: str = "lora"  # "lora" or "full"
    lora: LoRASettings = field(default_factory=LoRASettings)
    precision: str = "auto"  # auto | fp16 | bf16 | fp32
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 3000
    max_tokens: int = 1200  # padded positions per micro-batch
    grad_accum: int = 4
    grad_clip: float = 1.0
    stop_loss_weight: float = 1.0
    ref_prob: float = 0.5  # v2: share of samples trained with an isolated same-speaker reference clip
    max_patches: int = 75  # 12 s of target audio
    gradient_checkpointing: bool = True
    optimizer: str = "auto"  # auto | adamw | adamw8bit
    save_every: int = 250
    eval_every: int = 250
    keep_adapters: int = 3
    sample_text: str = "नमस्ते, यह मेरी आवाज़ है। Hello, this is my cloned voice speaking."
    num_workers: int = 2
    seed: int = 1234

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> "TrainConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw.update(overrides or {})
        lora = LoRASettings(**(raw.pop("lora", None) or {}))
        names = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(lora=lora, **raw)


def _precision(name: str, device: torch.device) -> tuple[torch.dtype, torch.dtype | None]:
    """Returns (weight dtype for the frozen base, autocast dtype or None)."""
    if device.type != "cuda":
        return torch.float32, None
    if name == "auto":
        name = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    return {"fp16": (torch.float16, torch.float16), "bf16": (torch.bfloat16, torch.bfloat16),
            "fp32": (torch.float32, None)}[name]


def _optimizer(params, cfg: TrainConfig, device):
    name = cfg.optimizer
    if name in ("auto", "adamw8bit") and device.type == "cuda":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        except ImportError:
            if name == "adamw8bit":
                raise
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.99))


def _lr_lambda(cfg: TrainConfig):
    def f(step):
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        p = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    return f


class Trainer:
    def __init__(self, cfg: TrainConfig, device: str = "auto", tokenizer=None):
        self.cfg = cfg
        self.tokenizer = tokenizer  # only needed for audio samples; loaded from base_model when None
        self.device = resolve_device(device)
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

        w_dtype, self.amp_dtype = _precision(cfg.precision, self.device)
        if cfg.mode == "full":
            w_dtype = torch.float32  # fp32 master weights; compute in autocast
        self.model = load_model(cfg.base_model, device=self.device, dtype=w_dtype)
        if cfg.mode == "lora":
            n = apply_lora(self.model, cfg.lora)
            print(f"LoRA on {n} layers")
        else:
            for p in self.model.parameters():
                p.requires_grad_(True)
        if self.model.audio_vae is not None:
            for p in self.model.audio_vae.parameters():
                p.requires_grad_(False)
        self.model.set_gradient_checkpointing(cfg.gradient_checkpointing)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in self.params)
        n_all = sum(p.numel() for p in self.model.parameters())
        print(f"trainable {n_train / 1e6:.2f}M / {n_all / 1e6:.1f}M params, weights {w_dtype}, autocast {self.amp_dtype}")

        ref_prob = cfg.ref_prob if self.model.cfg.is_v2 else 0.0
        self.train_ds = LatentDataset(cfg.data, "train", ref_prob=ref_prob, max_patches=cfg.max_patches, seed=cfg.seed)
        self.val_ds = LatentDataset(cfg.data, "val", ref_prob=0.0, max_patches=cfg.max_patches)
        if len(self.train_ds) == 0:
            raise ValueError(f"no training items under {cfg.data}")
        self.sampler = BucketBatchSampler(self.train_ds, cfg.max_tokens, seed=cfg.seed)
        self.loader = DataLoader(self.train_ds, batch_sampler=self.sampler, collate_fn=collate_fn,
                                 num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)

        self.opt = _optimizer(self.params, cfg, self.device)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, _lr_lambda(cfg))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.step = 0
        self.log_path = self.out / "log.jsonl"
        self._resume()
        (self.out / "train_config.yaml").write_text(yaml.safe_dump(asdict(cfg), allow_unicode=True))

    # ------------------------------------------------------------------ checkpointing
    def _trainable_state(self):
        if self.cfg.mode == "lora":
            return lora_state_dict(self.model)
        return {k: v.detach().cpu() for k, v in self.model.state_dict().items() if not k.startswith("audio_vae.")}

    def save(self):
        state = {"step": self.step, "weights": self._trainable_state(), "opt": self.opt.state_dict(),
                 "sched": self.sched.state_dict(), "scaler": self.scaler.state_dict(),
                 "sampler_epoch": self.sampler.epoch, "rng": torch.get_rng_state()}
        tmp = self.out / "last.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.out / "last.pt")  # atomic: a killed session never leaves a half-written checkpoint
        if self.cfg.mode == "lora":
            save_adapter(self.model, self.out / f"adapter_step{self.step:06d}.safetensors",
                         {"step": self.step, "base_model": str(self.cfg.base_model)})
            adapters = sorted(self.out.glob("adapter_step*.safetensors"))
            for old in adapters[: -self.cfg.keep_adapters]:
                old.unlink()

    def _resume(self):
        ck = self.out / "last.pt"
        if not ck.exists():
            return
        state = torch.load(ck, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["weights"], strict=False)
        self.opt.load_state_dict(state["opt"])
        self.sched.load_state_dict(state["sched"])
        self.scaler.load_state_dict(state["scaler"])
        self.sampler.epoch = state.get("sampler_epoch", 0)
        torch.set_rng_state(state["rng"])
        self.step = state["step"]
        print(f"resumed from step {self.step}")

    # ------------------------------------------------------------------ steps
    def _loss(self, batch):
        batch = batch.to(self.device)
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            out = self.model(batch)
        loss = out["diff"] + self.cfg.stop_loss_weight * out["stop"]
        return loss, {k: v.item() for k, v in out.items()}

    @torch.no_grad()
    def evaluate(self, max_batches: int = 50) -> dict:
        if len(self.val_ds) == 0:
            return {}
        self.model.eval()
        torch.manual_seed(0)  # fixed noise/t so val numbers are comparable between evals
        sampler = BucketBatchSampler(self.val_ds, self.cfg.max_tokens, shuffle=False)
        tot, n = {"diff": 0.0, "stop": 0.0}, 0
        for i, idx in enumerate(sampler):
            if i >= max_batches:
                break
            _, parts = self._loss(collate_fn([self.val_ds[j] for j in idx]))
            for k in tot:
                tot[k] += parts[k]
            n += 1
        self.model.train()
        return {f"val_{k}": v / max(n, 1) for k, v in tot.items()}

    @torch.no_grad()
    def sample(self):
        """Synthesize ``sample_text`` in the voice of a validation clip so progress can be *heard*."""
        if self.model.audio_vae is None or len(self.val_ds) == 0:
            return
        from ..audio import save_audio
        from ..engine import GenerationSettings, Voice, VoiceEngine
        from ..text.tokenizer import TextTokenizer

        self.model.eval()
        self.model.set_gradient_checkpointing(False)
        try:
            if self.tokenizer is None:
                self.tokenizer = TextTokenizer(self.cfg.base_model)
            eng = VoiceEngine(self.model, self.tokenizer)
            item = self.val_ds.items[0]
            feats = self.val_ds._feats(0)
            voice = Voice(prompt_feats=feats, prompt_text=item["text"])
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                wav = eng.speak(self.cfg.sample_text, voice, GenerationSettings(max_seconds=20, retry_badcase=False,
                                                                                 seed=0))
            (self.out / "samples").mkdir(exist_ok=True)
            save_audio(self.out / "samples" / f"step{self.step:06d}.wav", wav, eng.sample_rate)
        except Exception as e:  # a failed preview must never kill a long training run
            print(f"sample generation failed at step {self.step}: {e!r}", flush=True)
        finally:
            self.model.set_gradient_checkpointing(self.cfg.gradient_checkpointing)
            self.model.train()

    def log(self, rec: dict):
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def train(self):
        cfg = self.cfg
        self.model.train()
        it = iter(self.loader)
        t0, acc = time.time(), {"diff": 0.0, "stop": 0.0}
        while self.step < cfg.max_steps:
            self.opt.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(self.loader)
                    batch = next(it)
                loss, parts = self._loss(batch)
                if not torch.isfinite(loss):
                    print(f"step {self.step}: non-finite loss, skipping micro-batch")
                    continue
                self.scaler.scale(loss / cfg.grad_accum).backward()
                for k in acc:
                    acc[k] += parts[k] / cfg.grad_accum
            self.scaler.unscale_(self.opt)
            gnorm = torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip)
            self.scaler.step(self.opt)
            self.scaler.update()
            self.sched.step()
            self.step += 1

            if self.step % 10 == 0:
                rec = {"step": self.step, "lr": self.sched.get_last_lr()[0], "grad_norm": float(gnorm),
                       **{k: v / 10 for k, v in acc.items()}, "sec_per_step": (time.time() - t0) / 10}
                if self.device.type == "cuda":
                    rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                      flush=True)
                self.log(rec)
                t0, acc = time.time(), {"diff": 0.0, "stop": 0.0}
            if self.step % cfg.eval_every == 0 or self.step == cfg.max_steps:
                ev = self.evaluate()
                if ev:
                    print("eval", ev, flush=True)
                    self.log({"step": self.step, **ev})
                self.sample()
            if self.step % cfg.save_every == 0 or self.step == cfg.max_steps:
                self.save()
        return self.out
