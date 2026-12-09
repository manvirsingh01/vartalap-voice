"""Our module tree must declare exactly the tensors VoxCPM checkpoints contain (names + shapes).

Fixtures come from the REA evidence in ``evidence/`` (static reads of the real checkpoint headers), so this runs
without downloading any weights. Models are built on the meta device: no memory is allocated.
"""

import json
from pathlib import Path

import pytest
import torch

from vartalap.config import ModelConfig
from vartalap.model import VartalapTTS

FIX = Path(__file__).parent / "fixtures"


def _load(path):
    return {k: [int(x) for x in v] for k, v in json.loads(path.read_text()).items()}


def _shapes(module):
    sd = module.state_dict()
    return {k: list(v.shape) for k, v in sd.items()}


@pytest.mark.parametrize("name", ["voxcpm1.5", "voxcpm2"])
def test_state_dict_matches_checkpoint(name):
    cfg = ModelConfig.from_file(FIX / f"{name}_config.json")
    with torch.device("meta"):
        model = VartalapTTS(cfg)
    ours = _shapes(model)
    ours_lm = {k: v for k, v in ours.items() if not k.startswith("audio_vae.")}
    ours_vae = {k[len("audio_vae."):]: v for k, v in ours.items() if k.startswith("audio_vae.")}

    ref_lm = _load(FIX / f"{name}_model_shapes.json")
    ref_vae = {k.removeprefix("state_dict."): v for k, v in _load(FIX / f"{name}_audiovae_shapes.json").items()}

    assert sorted(set(ref_lm) - set(ours_lm)) == [], "tensors in checkpoint but not in our model"
    assert sorted(set(ours_lm) - set(ref_lm)) == [], "tensors in our model but not in checkpoint"
    assert {k: ref_lm[k] for k in ref_lm if ref_lm[k] != ours_lm[k]} == {}

    assert sorted(set(ref_vae) ^ set(ours_vae)) == []
    assert {k: ref_vae[k] for k in ref_vae if ref_vae[k] != ours_vae[k]} == {}


def test_param_counts_match_report():
    """REPORT.md: VoxCPM1.5 801.7M, VoxCPM2 2.29B (TTS model, excluding the VAE)."""
    for name, expected in [("voxcpm1.5", 801.7e6), ("voxcpm2", 2.290e9)]:
        cfg = ModelConfig.from_file(FIX / f"{name}_config.json")
        with torch.device("meta"):
            m = VartalapTTS(cfg, with_vae=False)
        n = sum(p.numel() for p in m.parameters())
        assert abs(n - expected) / expected < 0.002, (name, n)


def test_rates():
    v2 = ModelConfig.from_file(FIX / "voxcpm2_config.json")
    assert v2.vae.sample_rate / v2.vae.hop_length == 25
    assert v2.vae.decode_hop_length * 25 == 48000
    v15 = ModelConfig.from_file(FIX / "voxcpm1.5_config.json")
    assert v15.vae.sample_rate / v15.vae.hop_length == 25 and v15.vae.output_rate == 44100


def test_config_roundtrip():
    for name in ["voxcpm1.5", "voxcpm2"]:
        cfg = ModelConfig.from_file(FIX / f"{name}_config.json")
        again = ModelConfig.from_voxcpm_json(json.loads(json.dumps(cfg.to_voxcpm_json())))
        assert again == cfg
