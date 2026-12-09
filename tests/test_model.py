import torch

from vartalap.config import ModelConfig
from vartalap.data.packing import collate, pack_inference, pack_training
from vartalap.model import AUDIO_END, AUDIO_START, REF_END, REF_START, VartalapTTS
from vartalap.train.lora import LoRASettings, apply_lora, load_adapter, merge_lora, save_adapter


def test_packing_layout():
    b = pack_training([7, 8], torch.ones(3, 4, 16), torch.ones(2, 4, 16), 4, 16)
    assert b.text_tokens[0].tolist() == [REF_START, 0, 0, REF_END, 7, 8, AUDIO_START, 0, 0, 0, AUDIO_END]
    assert b.audio_mask[0].tolist() == [0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0]
    assert b.loss_mask[0].tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0]
    assert b.stop_labels[0].tolist() == [0] * 9 + [1, 0]
    i = pack_inference([7], None, torch.ones(2, 4, 16), 4, 16)
    assert i.text_tokens[0].tolist() == [7, AUDIO_START, 0, 0] and i.audio_mask[0].tolist() == [0, 0, 1, 1]


def test_padding_does_not_change_loss():
    """Right-padding a sequence inside a longer batch must not change its stop loss (causal attention + masks)."""
    torch.manual_seed(0)
    m = VartalapTTS(ModelConfig.tiny("v2"), with_vae=False).eval()
    D = m.cfg.feat_dim
    short = pack_training([5, 6], torch.randn(4, 4, D), None, 4, D)
    long = pack_training([5, 6, 7, 8], torch.randn(9, 4, D), None, 4, D)
    alone = m(collate([short]))["stop"]
    padded = collate([short, long])
    row0 = type(padded)(**{k: (v[:1] if v is not None else None) for k, v in vars(padded).items()})
    assert row0.text_tokens.shape[1] > short.text_tokens.shape[1]
    assert torch.allclose(m(row0)["stop"], alone, atol=1e-6)


def test_kv_cache_step_matches_full_forward():
    torch.manual_seed(0)
    m = VartalapTTS(ModelConfig.tiny("v2"), with_vae=False).eval()
    lm = m.base_lm
    x = torch.randn(1, 7, m.cfg.lm.hidden_size)
    full, kvs = lm(x)
    lm.setup_cache(1, 16, x.device, x.dtype)
    prefix, kv5 = lm(x[:, :5])
    lm.kv_cache.fill(kv5)
    s5 = lm.forward_step(x[:, 5])
    s6 = lm.forward_step(x[:, 6])
    assert torch.allclose(s5, full[:, 5], atol=1e-5) and torch.allclose(s6, full[:, 6], atol=1e-5)


def test_lora_zero_init_merge_and_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = VartalapTTS(ModelConfig.tiny("v2"), with_vae=False).eval()
    D = m.cfg.feat_dim
    b = collate([pack_training([5, 6, 7], torch.randn(5, 4, D), None, 4, D)])

    def stop_loss():
        torch.manual_seed(3)
        return m(b)["stop"]

    base = stop_loss()
    n = apply_lora(m, LoRASettings(r=4, alpha=8))
    assert n > 0
    assert torch.allclose(stop_loss(), base)  # B=0 at init → identical function
    for name, p in m.named_parameters():
        assert p.requires_grad == (".lora_" in name)
        if name.endswith("lora_B"):
            torch.nn.init.normal_(p, std=0.05)
    tuned = stop_loss()
    assert not torch.allclose(tuned, base)

    save_adapter(m, tmp_path / "a.safetensors")
    m2 = VartalapTTS(ModelConfig.tiny("v2"), with_vae=False).eval()
    m2.load_state_dict({k: v for k, v in m.state_dict().items() if ".lora_" not in k}, strict=False)
    load_adapter(m2, tmp_path / "a.safetensors")
    torch.manual_seed(3)
    assert torch.allclose(m2(b)["stop"], tuned, atol=1e-6)

    merge_lora(m)
    assert not any(".lora_" in k for k in m.state_dict())
    assert torch.allclose(stop_loss(), tuned, atol=1e-5)


def test_overfit_one_batch():
    """Loss must drop clearly when training on a single batch (sanity check of the whole graph)."""
    torch.manual_seed(0)
    m = VartalapTTS(ModelConfig.tiny("v2"), with_vae=False).train()
    D = m.cfg.feat_dim
    b = collate([pack_training([5, 6, 7], torch.randn(6, 4, D), torch.randn(2, 4, D), 4, D)])
    m.feat_decoder.cfg.training_cfg_rate = 0.0
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(150):
        out = m(b)
        loss = out["diff"] + out["stop"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    assert last < 0.5 * first, (first, last)
