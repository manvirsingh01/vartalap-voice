"""Stage 3: training dataset over precomputed latents, with length-bucketed batching.

With probability ``ref_prob`` (v2 models) a sample gets another clip of the *same speaker* as an isolated
reference ``[103 ref 104]``, which teaches reference-only cloning. Otherwise it is a plain ``text -> audio``
sample, which teaches the model the voice itself and continuation-style cloning.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .packing import collate, pack_training


class LatentDataset(Dataset):
    def __init__(self, latents_dir: str | Path, split: str = "train", ref_prob: float = 0.0,
                 max_ref_patches: int = 63, max_patches: int = 200, seed: int = 0):
        self.root = Path(latents_dir)
        meta = json.loads((self.root / "meta.json").read_text())
        self.patch, self.dim = meta["patch_size"], meta["latent_dim"]
        rows = [json.loads(line) for line in (self.root / "index.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.items = [r for r in rows if r.get("split", "train") == split and 0 < r["n_patches"] <= max_patches]
        self.ref_prob = ref_prob
        self.max_ref = max_ref_patches
        self.by_speaker: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(self.items):
            self.by_speaker[r.get("speaker", "")].append(i)
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def _feats(self, i: int) -> torch.Tensor:
        return torch.from_numpy(np.load(self.root / self.items[i]["feats"]).astype(np.float32))

    def length(self, i: int) -> int:
        """Approximate packed length (for bucketing); reference clips add up to ``max_ref + 2``."""
        r = self.items[i]
        return len(r["text_ids"]) + r["n_patches"] + 2 + (self.max_ref + 2 if self.ref_prob > 0 else 0)

    def __getitem__(self, i: int):
        r = self.items[i]
        ref = None
        peers = self.by_speaker[r.get("speaker", "")]
        if self.ref_prob > 0 and len(peers) > 1 and self.rng.random() < self.ref_prob:
            j = self.rng.choice([p for p in peers if p != i])
            ref = self._feats(j)
            if ref.shape[0] > self.max_ref:
                start = self.rng.randrange(0, ref.shape[0] - self.max_ref + 1)
                ref = ref[start:start + self.max_ref]
        return pack_training(r["text_ids"], self._feats(i), ref, self.patch, self.dim)


class BucketBatchSampler(Sampler[list[int]]):
    """Groups similar-length samples; each batch holds at most ``max_tokens`` padded positions."""

    def __init__(self, ds: LatentDataset, max_tokens: int, shuffle: bool = True, seed: int = 0):
        self.ds, self.max_tokens, self.shuffle = ds, max_tokens, shuffle
        self.epoch, self.seed = 0, seed

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        idx = list(range(len(self.ds)))
        if self.shuffle:
            rng.shuffle(idx)
        out = []
        for chunk_start in range(0, len(idx), 256):  # sort within windows: shuffled but bucketed
            chunk = sorted(idx[chunk_start:chunk_start + 256], key=self.ds.length)
            batch, longest = [], 0
            for i in chunk:
                L = self.ds.length(i)
                if batch and max(longest, L) * (len(batch) + 1) > self.max_tokens:
                    out.append(batch)
                    batch, longest = [], 0
                batch.append(i)
                longest = max(longest, L)
            if batch:
                out.append(batch)
        if self.shuffle:
            rng.shuffle(out)
        return out

    def __iter__(self):
        yield from self._batches()
        self.epoch += 1

    def __len__(self):
        return len(self._batches())


def collate_fn(samples):
    return collate(samples)
