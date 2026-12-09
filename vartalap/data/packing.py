"""Build the packed [text | audio] sequences the model consumes, for training and for inference.

Layouts (one row per LM position; ``·`` = zero patch, ``0`` = pad token):

    training, no reference:   text… 101  a1 … aN  102
    training, with reference: 103 r1 … rM 104 text… 101 a1 … aN 102
    inference, reference:     103 r1 … rM 104 text… 101
    inference, continuation:  prompt_text+text… 101 p1 … pK        (generation continues the prompt audio)
    inference, both:          103 r… 104 prompt_text+text… 101 p1 … pK
"""

from __future__ import annotations

import torch

from ..model import AUDIO_END, AUDIO_START, REF_END, REF_START, Batch


class _Seq:
    def __init__(self, patch: int, dim: int):
        self.tok: list[torch.Tensor] = []
        self.feat: list[torch.Tensor] = []
        self.tm: list[torch.Tensor] = []
        self.am: list[torch.Tensor] = []
        self.lm: list[torch.Tensor] = []
        self.p, self.d = patch, dim

    def text(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long).reshape(-1)
        n = ids.numel()
        self.tok.append(ids)
        self.feat.append(torch.zeros(n, self.p, self.d))
        self.tm.append(torch.ones(n))
        self.am.append(torch.zeros(n))
        self.lm.append(torch.zeros(n))

    def audio(self, feats: torch.Tensor, supervise: bool):
        n = feats.shape[0]
        self.tok.append(torch.zeros(n, dtype=torch.long))
        self.feat.append(feats.float().cpu())
        self.tm.append(torch.zeros(n))
        self.am.append(torch.ones(n))
        self.lm.append(torch.full((n,), 1.0 if supervise else 0.0))

    def batch(self, stop_labels: bool = False) -> Batch:
        tok = torch.cat(self.tok)
        lm = torch.cat(self.lm)
        labels = None
        if stop_labels:
            labels = torch.zeros_like(tok)
            sup = lm.nonzero()
            if len(sup):
                labels[sup[-1, 0]] = 1  # "stop after this patch" on the last supervised patch
        return Batch(
            text_tokens=tok.unsqueeze(0),
            text_mask=torch.cat(self.tm).unsqueeze(0),
            audio_feats=torch.cat(self.feat).unsqueeze(0),
            audio_mask=torch.cat(self.am).unsqueeze(0),
            loss_mask=lm.unsqueeze(0),
            stop_labels=labels.unsqueeze(0) if labels is not None else None,
            pad_mask=torch.ones(1, tok.numel()),
        )


def _ref(seq: _Seq, ref_feats: torch.Tensor | None):
    if ref_feats is not None and ref_feats.shape[0] > 0:
        seq.text([REF_START])
        seq.audio(ref_feats, supervise=False)
        seq.text([REF_END])


def pack_training(text_ids, target_feats: torch.Tensor, ref_feats: torch.Tensor | None = None,
                  patch: int = 4, dim: int = 64) -> Batch:
    s = _Seq(patch, dim)
    _ref(s, ref_feats)
    s.text(list(text_ids) + [AUDIO_START])
    s.audio(target_feats, supervise=True)
    s.text([AUDIO_END])
    return s.batch(stop_labels=True)


def pack_inference(text_ids, ref_feats: torch.Tensor | None = None, prompt_feats: torch.Tensor | None = None,
                   patch: int = 4, dim: int = 64) -> Batch:
    s = _Seq(patch, dim)
    _ref(s, ref_feats)
    s.text(list(text_ids) + [AUDIO_START])
    if prompt_feats is not None and prompt_feats.shape[0] > 0:
        s.audio(prompt_feats, supervise=False)
    return s.batch()


def collate(batches: list[Batch]) -> Batch:
    """Right-pad single-sequence batches to a common length."""
    T = max(b.text_tokens.shape[1] for b in batches)

    def pad(x, value=0.0):
        n = T - x.shape[1]
        if n == 0:
            return x
        shape = (x.shape[0], n) + tuple(x.shape[2:])
        return torch.cat([x, torch.full(shape, value, dtype=x.dtype)], dim=1)

    return Batch(
        text_tokens=torch.cat([pad(b.text_tokens) for b in batches]),
        text_mask=torch.cat([pad(b.text_mask) for b in batches]),
        audio_feats=torch.cat([pad(b.audio_feats) for b in batches]),
        audio_mask=torch.cat([pad(b.audio_mask) for b in batches]),
        loss_mask=torch.cat([pad(b.loss_mask) for b in batches]),
        stop_labels=torch.cat([pad(b.stop_labels) for b in batches]),
        pad_mask=torch.cat([pad(b.pad_mask) for b in batches]),
    )
