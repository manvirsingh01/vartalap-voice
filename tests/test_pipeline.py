"""End-to-end on the tiny model: prepare -> precompute -> train (LoRA) -> resume -> adapter -> engine -> server."""

import json

import numpy as np
import pytest
import torch
import yaml

from vartalap.config import ModelConfig
from vartalap.data.dataset import BucketBatchSampler, LatentDataset
from vartalap.data.precompute import precompute
from vartalap.data.prepare import PrepareSettings, prepare
from vartalap.engine import GenerationSettings, VoiceEngine
from vartalap.export import merge_adapter
from vartalap.modules.audiovae import AudioVAE
from vartalap.train.trainer import Trainer, TrainConfig
from vartalap.weights import _read_vae_state, load_model

from .conftest import make_dataset


def _latents(tmp_path, ckpt, tok):
    cfg = ModelConfig.from_file(ckpt)
    manifest = make_dataset(tmp_path / "raw", sr=cfg.vae.sample_rate)
    stats = prepare(manifest, tmp_path / "prep", tok, PrepareSettings(sample_rate=cfg.vae.sample_rate))
    assert stats["kept"] == 30 and stats["rejected"] == 0
    vae = AudioVAE(cfg.vae)
    vae.load_state_dict(_read_vae_state(ckpt))
    meta = precompute(tmp_path / "prep", vae, tok, cfg.patch_size)
    assert meta["items"] == 30
    return tmp_path / "prep" / "latents"


def test_prepare_rejects_bad_items(tmp_path, tok):
    manifest = make_dataset(tmp_path / "raw", n=3)
    rows = [json.loads(x) for x in manifest.read_text().splitlines()]
    rows[0]["text"] = ""
    rows[1]["text"] = "x" * 500
    manifest.write_text("\n".join(json.dumps(r) for r in rows))
    stats = prepare(manifest, tmp_path / "prep", tok)
    assert stats["kept"] == 1 and stats["rejected"] == 2


def test_dataset_and_buckets(tmp_path, tiny_v2_ckpt, tok):
    lat = _latents(tmp_path, tiny_v2_ckpt, tok)
    ds = LatentDataset(lat, "train", ref_prob=1.0)
    assert len(ds) > 0
    b = ds[0]
    assert b.text_tokens[0, 0].item() == 103  # reference segment present
    sampler = BucketBatchSampler(ds, max_tokens=400)
    batches = list(sampler)
    assert sorted(i for bt in batches for i in bt) == list(range(len(ds)))
    assert all(max(ds.length(i) for i in bt) * len(bt) <= 400 or len(bt) == 1 for bt in batches)


def test_train_resume_export_and_speak(tmp_path, tiny_ckpt, tok):
    lat = _latents(tmp_path, tiny_ckpt, tok)
    cfg = TrainConfig(base_model=str(tiny_ckpt), data=str(lat), out_dir=str(tmp_path / "run"), max_steps=6,
                      save_every=3, eval_every=3, max_tokens=600, grad_accum=2, num_workers=0, warmup_steps=2,
                      lr=1e-3, sample_text="hello")
    tr = Trainer(cfg, device="cpu", tokenizer=tok)
    tr.cfg.max_steps = 3
    tr.train()
    assert (tmp_path / "run" / "last.pt").exists()
    assert (tmp_path / "run" / "samples" / "step000003.wav").exists()

    cfg.max_steps = 6
    tr2 = Trainer(cfg, device="cpu", tokenizer=tok)  # resumes from step 3
    assert tr2.step == 3
    tr2.train()
    adapters = sorted((tmp_path / "run").glob("adapter_step*.safetensors"))
    assert adapters[-1].name == "adapter_step000006.safetensors"
    logs = [json.loads(x) for x in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert any("val_diff" in r for r in logs)

    # engine with adapter == engine on merged export
    eng = VoiceEngine(load_model(tiny_ckpt, device="cpu"), tok)
    eng.use_adapter(adapters[-1])
    variant = eng.model.cfg.variant
    ref = np.random.default_rng(0).standard_normal(eng.input_rate * 2).astype(np.float32) * 0.1
    voice = eng.clone(ref) if variant == "v2" else eng.clone(ref, prompt_text="hello world")
    s = GenerationSettings(seed=0, max_seconds=2, retry_badcase=False)
    wav_a = eng.speak("hello there", voice, s)
    assert wav_a.ndim == 1 and wav_a.size > 0 and np.isfinite(wav_a).all()

    # merged export computes the same function as base + adapter (compare a deterministic forward pass;
    # full generations of a random tiny model can flip a near-0.5 stop decision on rounding noise)
    merged = merge_adapter(tiny_ckpt, adapters[-1], tmp_path / "merged", dtype=torch.float32)
    m2 = load_model(merged, device="cpu")
    batch = LatentDataset(lat, "train")[0]
    torch.manual_seed(7)
    la = eng.model(batch)
    torch.manual_seed(7)
    lb = m2(batch)
    assert torch.allclose(la["diff"], lb["diff"], atol=1e-4) and torch.allclose(la["stop"], lb["stop"], atol=1e-4)

    chunks = list(eng.stream("hello there", voice, GenerationSettings(seed=0, max_seconds=2, retry_badcase=False)))
    assert len(chunks) >= 2


def test_server(tmp_path, tiny_v2_ckpt, tok):
    from fastapi.testclient import TestClient

    from vartalap.audio import to_wav_bytes
    from vartalap.server.app import create_app

    eng = VoiceEngine(load_model(tiny_v2_ckpt, device="cpu"), tok)
    client = TestClient(create_app(eng, tmp_path / "voices"))
    assert client.get("/health").json()["variant"] == "v2"
    wav = to_wav_bytes(np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1, 16000)
    vid = client.post("/voices", files={"audio": ("ref.wav", wav, "audio/wav")}).json()["voice_id"]
    assert vid in client.get("/voices").json()["voices"]
    r = client.post("/tts", json={"text": "hello", "voice_id": vid, "max_seconds": 1, "seed": 0})
    assert r.status_code == 200 and r.content[:4] == b"RIFF"
    r = client.post("/tts/stream", json={"text": "hello", "voice_id": vid, "max_seconds": 1})
    assert r.status_code == 200 and len(r.content) > 0 and r.headers["x-sample-rate"] == str(eng.sample_rate)
    assert client.post("/tts", json={"text": "hi", "voice_id": "../etc"}).status_code == 400
    assert client.post("/tts", json={"text": "hi", "voice_id": "nope"}).status_code == 404
    assert client.delete(f"/voices/{vid}").status_code == 200
