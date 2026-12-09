"""High-level API.

    from vartalap import VoiceEngine
    engine = VoiceEngine.from_pretrained("checkpoints/voxcpm2")            # or a fine-tuned export
    voice = engine.clone("me.wav")                                       # reference-only cloning (v2)
    voice = engine.clone("me.wav", prompt_text="what I said in me.wav")  # continuation cloning (v1.5 + v2)
    wav = engine.speak("नमस्ते! How are you?", voice)                    # float32 numpy at engine.sample_rate
    for chunk in engine.stream("Long text ...", voice): ...

A :class:`Voice` holds only VAE latents (no raw audio), so it can be cached and saved with ``voice.save()``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from .audio import load_audio, trim_silence
from .data.packing import pack_inference
from .model import VartalapTTS
from .text.normalize import normalize_text
from .text.tokenizer import TextTokenizer
from .weights import load_model, resolve_device


@dataclass
class Voice:
    ref_feats: torch.Tensor | None = None  # [M, P, D] reference latents (isolated by tokens 103/104; v2 only)
    prompt_feats: torch.Tensor | None = None  # [K, P, D] continuation prompt latents
    prompt_text: str = ""
    adapter: str | None = None  # optional LoRA adapter path this voice was fine-tuned with
    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path):
        torch.save({"ref_feats": self.ref_feats, "prompt_feats": self.prompt_feats, "prompt_text": self.prompt_text,
                    "adapter": self.adapter, "meta": self.meta}, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "Voice":
        return cls(**torch.load(str(path), map_location="cpu", weights_only=True))


@dataclass
class GenerationSettings:
    steps: int = 10  # diffusion steps per patch (quality vs speed)
    cfg: float = 2.0  # classifier-free guidance strength
    max_seconds: float = 60.0
    retry_badcase: bool = True  # retry if output is implausibly long for the text
    seed: int | None = None


_SENT_SPLIT = re.compile(r"(?<=[.!?।॥])\s+")


def split_text(text: str, max_chars: int = 220) -> list[str]:
    """Split long input on sentence boundaries; each chunk is synthesised separately (bounded memory)."""
    chunks, cur = [], ""
    for s in _SENT_SPLIT.split(text.strip()):
        if cur and len(cur) + len(s) + 1 > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


class VoiceEngine:
    def __init__(self, model: VartalapTTS, tokenizer: TextTokenizer, ckpt_dir: Path | None = None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.ckpt_dir = ckpt_dir
        self.vae = model.audio_vae
        self.patch = model.cfg.patch_size
        self.sample_rate = self.vae.out_sample_rate
        self.input_rate = self.vae.sample_rate
        self._default_adapter: str | None = None  # used by voices that don't name their own adapter
        self._active_adapter: str | None = None

    @classmethod
    def from_pretrained(cls, ckpt_dir: str | Path, device: str = "auto", dtype: torch.dtype | None = None,
                        adapter: str | Path | None = None) -> "VoiceEngine":
        ckpt_dir = Path(ckpt_dir)
        model = load_model(ckpt_dir, device=resolve_device(device), dtype=dtype)
        eng = cls(model, TextTokenizer(ckpt_dir), ckpt_dir)
        if adapter:
            eng.use_adapter(adapter)
        return eng

    # ------------------------------------------------------------------ adapters
    def use_adapter(self, path: str | Path | None):
        """Set the engine's default LoRA adapter (None = base model). A voice's own ``adapter`` overrides it."""
        self._default_adapter = str(path) if path else None
        self._activate(self._default_adapter)

    def _activate(self, path: str | None):
        from .train.lora import load_adapter, set_lora_enabled

        if path == self._active_adapter:
            return
        if path is None:
            set_lora_enabled(self.model, False)
        else:
            load_adapter(self.model, path)
        self._active_adapter = path

    # ------------------------------------------------------------------ voices
    @torch.no_grad()
    def encode_audio(self, wav: np.ndarray, pad_left: bool) -> torch.Tensor:
        """Mono float32 at ``input_rate`` -> latent patches [T, P, D]."""
        patch_len = self.patch * self.vae.hop_length
        pad = (-len(wav)) % patch_len
        wav = np.pad(wav, (pad, 0) if pad_left else (0, pad))
        x = torch.from_numpy(wav).to(self.model.device).float().unsqueeze(0)
        z = self.vae.encode(x)[0]  # [D, T]
        return z.reshape(z.shape[0], -1, self.patch).permute(1, 2, 0).cpu()

    def clone(self, audio, prompt_text: str | None = None, reference=None, trim: bool = True,
              adapter: str | None = None) -> Voice:
        """Make a voice from a recording.

        - ``clone(wav)``: reference-only cloning (v2). The clip is isolated as a style/timbre reference.
        - ``clone(wav, prompt_text=...)``: continuation cloning; the transcript must match the audio exactly.
          Highest fidelity, and the only mode VoxCPM1.5 supports.
        - ``clone(wav, prompt_text=..., reference=other_wav)``: both (v2).
        ``audio``/``reference`` may be a path, bytes, or a float32 numpy array at ``input_rate``.
        """
        def prep(a):
            w = a if isinstance(a, np.ndarray) else load_audio(a, self.input_rate)
            return trim_silence(w, self.input_rate) if trim else w

        v = Voice(adapter=adapter)
        if prompt_text is None:
            if not self.model.cfg.is_v2:
                raise ValueError("VoxCPM1.5-based models need prompt_text (the transcript of the clip)")
            v.ref_feats = self.encode_audio(prep(audio), pad_left=False)
        else:
            v.prompt_feats = self.encode_audio(prep(audio), pad_left=True)
            v.prompt_text = normalize_text(prompt_text)
            if reference is not None:
                if not self.model.cfg.is_v2:
                    raise ValueError("a separate reference clip needs a v2 model")
                v.ref_feats = self.encode_audio(prep(reference), pad_left=False)
        return v

    # ------------------------------------------------------------------ synthesis
    def _batch(self, text: str, voice: Voice | None):
        voice = voice or Voice()
        ids = self.tokenizer(voice.prompt_text + text)
        D = self.model.cfg.feat_dim
        return pack_inference(ids, voice.ref_feats, voice.prompt_feats, self.patch, D).to(self.model.device), len(
            self.tokenizer(text))

    def _context(self, voice: Voice | None, n: int = 3) -> torch.Tensor | None:
        if voice is None or voice.prompt_feats is None or voice.prompt_feats.shape[0] == 0:
            return None
        return voice.prompt_feats[-n:]

    def _latents(self, text: str, voice: Voice | None, s: GenerationSettings) -> Iterator[torch.Tensor]:
        self._activate((voice.adapter if voice is not None else None) or self._default_adapter)
        batch, n_text = self._batch(text, voice)
        max_patches = int(s.max_seconds * self.vae.sample_rate / (self.vae.hop_length * self.patch))
        max_len = min(max_patches, int(n_text * 6 + 10))
        gen = None
        if s.seed is not None:
            gen = torch.Generator(device=self.model.device).manual_seed(s.seed)
        try:
            yield from self.model.generate_latents(batch, max_len=max_len, n_steps=s.steps, cfg_value=s.cfg,
                                                   generator=gen)
        finally:
            self.model.free_caches()

    @torch.no_grad()
    def _decode(self, patches: list[torch.Tensor], context: torch.Tensor | None) -> np.ndarray:
        """patches: list of [P, D]; context: [K, P, D] prompt tail decoded first for a smooth start, then cut."""
        D = self.model.cfg.feat_dim
        seq = torch.stack(patches, 0) if patches else torch.zeros(0, self.patch, D)
        n_ctx = 0
        if context is not None:
            seq = torch.cat([context.to(seq.dtype), seq], 0)
            n_ctx = context.shape[0]
        if seq.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        z = seq.to(self.model.device).float().permute(2, 0, 1).reshape(1, D, -1)  # [1, D, T*P]
        wav = self.vae.decode(z)[0, 0]
        cut = n_ctx * self.patch * self.vae.decode_hop_length
        return wav[cut:].float().cpu().numpy()

    @torch.no_grad()
    def speak(self, text: str, voice: Voice | None = None, settings: GenerationSettings | None = None,
              normalize: bool = True) -> np.ndarray:
        s = settings or GenerationSettings()
        text = normalize_text(text) if normalize else text
        pieces: list[np.ndarray] = []
        gap = np.zeros(int(0.12 * self.sample_rate), dtype=np.float32)
        for chunk in split_text(text):
            n_text = len(self.tokenizer(chunk))
            for _ in range(3 if s.retry_badcase else 1):
                patches = [p[0].cpu() for p in self._latents(chunk, voice, s)]
                if len(patches) < n_text * 6:  # stopped on its own: accept
                    break
            if pieces:
                pieces.append(gap)
            pieces.append(self._decode(patches, self._context(voice)))
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

    @torch.no_grad()
    def stream(self, text: str, voice: Voice | None = None, settings: GenerationSettings | None = None,
               normalize: bool = True) -> Iterator[np.ndarray]:
        """Yield audio chunks (one per 160 ms patch) as they are generated."""
        s = settings or GenerationSettings(retry_badcase=False)
        text = normalize_text(text) if normalize else text
        dev = self.model.device
        for chunk in split_text(text):
            with self.vae.streaming():
                ctx = self._context(voice)
                if ctx is not None:  # prime the causal decoder state with the tail of the prompt
                    self.vae.decode(ctx.to(dev).float().permute(2, 0, 1).reshape(1, ctx.shape[-1], -1))
                for patch in self._latents(chunk, voice, s):
                    z = patch.float().permute(0, 2, 1)  # [1, D, P]
                    yield self.vae.decode(z)[0, 0].cpu().numpy()
            yield np.zeros(int(0.12 * self.sample_rate), dtype=np.float32)
