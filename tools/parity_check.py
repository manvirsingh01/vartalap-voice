"""Numerical parity: Vartalap vs the upstream ``voxcpm`` package (2.0.3) on real pretrained weights.

Runs each implementation in its own subprocess (two fp32 copies of the model don't fit in 8 GB together),
on CPU in fp32, with identical inputs and RNG seeds, then compares:

  1. AudioVAE encode (latents of a real speech clip) and decode (waveform)
  2. LocDiT velocity for fixed random inputs
  3. Base-LM / residual-LM prefill hidden states for a packed text+prompt sequence
  4. A full autoregressive generation: every predicted latent patch, and the step where it stops

Usage:  python tools/parity_check.py <ckpt_dir> <ref.wav> "<ref transcript>" ["<target text>"]
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

SEED = 1234
MAX_LEN = 40


def _inputs(ckpt: Path, wav_path: str, ref_text: str, target: str, enc_rate: int, patch: int, hop: int):
    from vartalap.audio import load_audio
    from vartalap.text.tokenizer import TextTokenizer

    wav = load_audio(wav_path, enc_rate)
    patch_len = patch * hop
    pad = (-len(wav)) % patch_len
    wav = torch.nn.functional.pad(torch.from_numpy(wav), (pad, 0))  # left pad, like prompt audio
    ids = TextTokenizer(ckpt)(ref_text + target)
    return wav, ids


def run_ours(ckpt: Path, wav_path, ref_text, target, out: Path):
    from vartalap.data.packing import pack_inference
    from vartalap.weights import load_model

    torch.set_grad_enabled(False)
    m = load_model(ckpt, device="cpu", dtype=torch.float32)
    vae = m.audio_vae
    wav, ids = _inputs(ckpt, wav_path, ref_text, target, vae.sample_rate, m.cfg.patch_size, vae.hop_length)
    z = vae.encode(wav.unsqueeze(0))
    recon = vae.decode(z)
    feats = z[0].reshape(z.shape[1], -1, m.cfg.patch_size).permute(1, 2, 0)
    b = pack_inference(ids, None, feats, m.cfg.patch_size, m.cfg.feat_dim)

    g = torch.Generator().manual_seed(0)
    est = m.feat_decoder.estimator
    n_mu = 2 if m.cfg.is_v2 else 1
    x = torch.randn(3, m.cfg.feat_dim, m.cfg.patch_size, generator=g)
    mu = torch.randn(3, m.cfg.dit.hidden_dim * n_mu, generator=g)
    t = torch.rand(3, generator=g)
    cond = torch.randn(3, m.cfg.feat_dim, m.cfg.patch_size, generator=g)
    vel = est(x, mu, t, cond, torch.zeros(3))

    lm_out, _, res_out, _, _ = m._encode_prefix(b)
    torch.manual_seed(SEED)
    patches = torch.cat(list(m.generate_latents(b, max_len=MAX_LEN)), 0)
    torch.save({"wav": wav.unsqueeze(0), "z": z, "recon": recon, "vel": vel, "lm": lm_out, "res": res_out, "gen": patches,
                "inputs": (b.text_tokens, b.text_mask, b.audio_feats, b.audio_mask), "dit_in": (x, mu, t, cond)}, out)


def run_upstream(ckpt: Path, ours_file: Path, out: Path):
    from transformers import LlamaTokenizerFast

    torch.set_grad_enabled(False)
    cfg_raw = json.loads((ckpt / "config.json").read_text())
    v2 = cfg_raw.get("architecture") == "voxcpm2"
    if v2:
        from voxcpm.model.voxcpm2 import VoxCPM2Model as M, VoxCPMConfig
        from voxcpm.modules.audiovae import AudioVAEV2 as VAE
    else:
        from voxcpm.model.voxcpm import VoxCPMModel as M, VoxCPMConfig
        from voxcpm.modules.audiovae import AudioVAE as VAE
    cfg = VoxCPMConfig.model_validate(cfg_raw)
    cfg.dtype = "float32"
    vae = VAE(config=cfg.audio_vae_config)
    sd = torch.load(ckpt / "audiovae.pth", map_location="cpu", weights_only=True)
    vae.load_state_dict(sd.get("state_dict", sd))
    model = M(cfg, LlamaTokenizerFast.from_pretrained(str(ckpt)), vae, device="cpu")
    from safetensors.torch import load_file

    missing, unexpected = model.load_state_dict(load_file(str(ckpt / "model.safetensors")), strict=False)
    assert not unexpected and all(k.startswith("audio_vae.") for k in missing), (missing[:5], unexpected[:5])
    model = model.float().eval()

    ours = torch.load(ours_file, weights_only=False)
    tok, tmask, feats, amask = ours["inputs"]
    z = ours["z"]
    up_z = model.audio_vae.encode(ours["wav"], model.audio_vae.sample_rate)
    recon = model.audio_vae.decode(z)
    x, mu, t, cond = ours["dit_in"]
    vel = model.feat_decoder.estimator(x, mu, t, cond, torch.zeros(3))

    feat_embed = model.enc_to_lm_proj(model.feat_encoder(feats))
    text_embed = model.base_lm.embed_tokens(tok.long())
    combined = tmask.float().unsqueeze(-1) * text_embed + amask.float().unsqueeze(-1) * feat_embed
    enc, _ = model.base_lm(inputs_embeds=combined, is_causal=True)
    enc = model.fsq_layer(enc) * amask.float().unsqueeze(-1) + enc * tmask.float().unsqueeze(-1)
    if v2:
        rin = model.fusion_concat_proj(torch.cat((enc, amask.float().unsqueeze(-1) * feat_embed), -1))
    else:
        rin = enc + amask.float().unsqueeze(-1) * feat_embed
    res, _ = model.residual_lm(inputs_embeds=rin, is_causal=True)

    torch.manual_seed(SEED)
    res_gen = next(model._inference(tok, tmask, feats.float(), amask, max_len=MAX_LEN, streaming=False))
    gen = res_gen[1]  # generated feats [T, P, D]
    if not v2:  # VoxCPM1.5's _inference prepends min(2, prompt patches) context patches to its output
        gen = gen[min(2, int(amask.sum())):]
    torch.save({"z": up_z, "recon": recon, "vel": vel, "lm": enc, "res": res, "gen": gen}, out)


def compare(a: dict, b: dict) -> dict:
    rep = {}
    for k in ["z", "recon", "vel", "lm", "res"]:
        d = (a[k].float() - b[k].float()).abs().max().item()
        rep[k] = {"max_abs_diff": d, "ref_scale": b[k].float().abs().max().item()}
    ga, gb = a["gen"].float(), b["gen"].float()
    rep["gen"] = {"ours_patches": ga.shape[0], "upstream_patches": gb.shape[0]}
    n = min(ga.shape[0], gb.shape[0])
    rep["gen"]["max_abs_diff_common"] = (ga[:n] - gb[:n]).abs().max().item() if n else None
    return rep


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("--ours", "--upstream"):
        phase, ckpt = sys.argv[1], Path(sys.argv[2])
        if phase == "--ours":
            run_ours(ckpt, sys.argv[3], sys.argv[4], sys.argv[5], Path(sys.argv[6]))
        else:
            run_upstream(ckpt, Path(sys.argv[3]), Path(sys.argv[4]))
        return
    ckpt, wav, ref_text = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    target = sys.argv[4] if len(sys.argv) > 4 else " This sentence is new."
    tmp = Path(tempfile.mkdtemp())
    py = sys.executable
    subprocess.run([py, __file__, "--ours", str(ckpt), wav, ref_text, target, str(tmp / "ours.pt")], check=True)
    subprocess.run([py, __file__, "--upstream", str(ckpt), str(tmp / "ours.pt"), str(tmp / "up.pt")], check=True)
    rep = compare(torch.load(tmp / "ours.pt", weights_only=False), torch.load(tmp / "up.pt", weights_only=False))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
