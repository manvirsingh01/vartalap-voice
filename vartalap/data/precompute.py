"""Stage 2: run the frozen AudioVAE encoder once over the prepared dataset and store latents + token ids.

Training then never touches audio or the VAE: each epoch reads small fp16 ``.npy`` files
(25 frames/s x 64 dims x 2 bytes = 3.2 KB per second of speech; 10 hours ~ 115 MB).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..audio import load_audio
from ..modules.audiovae import AudioVAE


@torch.no_grad()
def precompute(prepared_dir: str | Path, vae: AudioVAE, tokenizer, patch_size: int, out: str | Path | None = None,
               device: str | torch.device = "cpu") -> dict:
    prepared_dir = Path(prepared_dir)
    out = Path(out) if out else prepared_dir / "latents"
    (out / "feats").mkdir(parents=True, exist_ok=True)
    vae = vae.to(device).float().eval()
    patch_len = patch_size * vae.hop_length
    items = [json.loads(line) for line in (prepared_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    index = []
    for i, it in enumerate(items):
        wav = load_audio(prepared_dir / it["audio"], vae.sample_rate)
        wav = np.pad(wav, (0, (-len(wav)) % patch_len))
        z = vae.encode(torch.from_numpy(wav).to(device).unsqueeze(0))[0]  # [D, T]
        feats = z.reshape(z.shape[0], -1, patch_size).permute(1, 2, 0)  # [N, P, D]
        rel = f"feats/{it['id']}.npy"
        np.save(out / rel, feats.cpu().numpy().astype(np.float16))
        index.append({**it, "feats": rel, "n_patches": int(feats.shape[0]), "text_ids": tokenizer(it["text"])})
        if (i + 1) % 200 == 0:
            print(f"  encoded {i + 1}/{len(items)}", flush=True)
    with open(out / "index.jsonl", "w", encoding="utf-8") as f:
        for it in index:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    meta = {"patch_size": patch_size, "latent_dim": vae.latent_dim, "sample_rate": vae.sample_rate,
            "items": len(index)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
