import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from vartalap.config import ModelConfig
from vartalap.model import VartalapTTS
from vartalap.weights import save_checkpoint


class CharTokenizer:
    """Stand-in for the 73k-vocab tokenizer, sized for the tiny test model (vocab 128)."""

    unk_token_id = 0

    def __call__(self, text):
        return [5 + (ord(c) % 90) for c in text]

    def unk_ratio(self, text):
        return 0.0


@pytest.fixture
def tok():
    return CharTokenizer()


@pytest.fixture(params=["v2", "v15"])
def tiny_ckpt(request, tmp_path):
    torch.manual_seed(0)
    model = VartalapTTS(ModelConfig.tiny(request.param))
    return save_checkpoint(model, tmp_path / f"tiny_{request.param}")


@pytest.fixture
def tiny_v2_ckpt(tmp_path):
    torch.manual_seed(0)
    return save_checkpoint(VartalapTTS(ModelConfig.tiny("v2")), tmp_path / "tiny_v2")


def make_dataset(root: Path, n: int = 30, sr: int = 16000, speakers=("a", "b")) -> Path:
    """Synthetic 'speech': random tones with matching-length fake transcripts, as a JSONL manifest."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []
    for i in range(n):
        dur = rng.uniform(1.2, 3.0)
        t = np.arange(int(dur * sr)) / sr
        wav = 0.3 * np.sin(2 * np.pi * rng.uniform(100, 300) * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
        sf.write(root / f"u{i}.wav", wav.astype(np.float32), sr)
        lines.append({"audio": f"u{i}.wav", "text": "hello world " * max(1, int(dur * 1.5)),
                      "speaker": speakers[i % len(speakers)], "consent": True})
    (root / "manifest.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    return root / "manifest.jsonl"
