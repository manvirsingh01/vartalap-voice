# Vartalap: how VoxCPM is built, read from its weights

This is a reverse-engineering study of **VoxCPM1.5** and **VoxCPM2** (OpenBMB, Apache-2.0), done with
[REA](https://github.com/morluto/rea). REA read each model file's declarations statically: tensor names, dtypes,
shapes and parameter counts. It never loaded the weights, never unpickled anything and never ran inference.
Every claim below points at REA evidence in `evidence/`, the published `config.json`, or a line of the
VoxCPM source in `../same_same_but_diffrent/src/voxcpm` (upstream 2.0.3).

## 1. What REA inspected

| File | Format | Tensors | Parameters | dtype | Evidence |
| --- | --- | ---: | ---: | --- | --- |
| VoxCPM1.5 `model.safetensors` | safetensors | 467 | **801.7M** | BF16 | `evidence/voxcpm1.5/model.safetensors.rea.json` |
| VoxCPM1.5 `audiovae.pth` | PyTorch ZIP | 299 | 86.5M | float32 | `evidence/voxcpm1.5/audiovae.pth.rea.json` |
| VoxCPM2 `model.safetensors` | safetensors | 577 | **2.29B** | BF16 | `evidence/voxcpm2/model.safetensors.rea.json` |
| VoxCPM2 `audiovae.pth` | PyTorch ZIP | 312 | 94.2M | float32 (+3 int32) | `evidence/voxcpm2/audiovae.pth.rea.json` |

Full per-tensor tables: `evidence/voxcpm1.5/summary.md` and `evidence/voxcpm2/summary.md`.

**How the files were obtained.**
- VoxCPM1.5 is the copy the app downloaded in `../same_same_but_diffrent/models/` (read-only).
- VoxCPM2's `audiovae.pth` was downloaded in full.
- VoxCPM2's 4.58 GB `model.safetensors` was *not* downloaded. Only its 8-byte length prefix and its 71,496-byte JSON header were fetched with HTTP range requests, then written into a sparse file of the exact published size (`weights/voxcpm2/model.safetensors.header-only`, 72 KB on disk). REA's default `--hash header` mode reads only that prefix, and it reported every tensor's storage as `consistent` with the declared file size. The payload region is zeros and was never read. The limitation REA attaches applies here: a header digest is not a commitment to the weights.

## 2. The architecture, in one picture

Both versions share one pipeline. The tensor prefixes in the weights name each stage:

```
text tokens ──► base_lm.embed_tokens ─┐
                                      ├─► base_lm (MiniCPM-4 decoder, causal) ──► fsq_layer (on audio positions)
reference audio ─► AudioVAE.encoder ─► feat_encoder (LocEnc, per patch) ─► enc_to_lm_proj ─┘        │
                                                                                                    ▼
                                                        residual_lm (small causal LM over the same sequence)
                                                                                                    │
                 lm_to_dit_proj(base hidden) ⊕ res_to_dit_proj(residual hidden) ──► feat_decoder (LocDiT,
                 flow-matching / CFM, Euler solver, CFG) ──► next latent patch ──► AudioVAE.decoder ──► waveform
                 stop_proj ─► stop_head decides when to end
```

- **There is no audio tokenizer.** Audio moves as continuous 64-d VAE latents (`feat_dim` 64) grouped into patches of 4 (`patch_size` 4). The "tokenizer-free" claim shows up in the weights: no codebook tensor exists anywhere, and the only quantizer is `fsq_layer`, a 2-matrix bottleneck (finite scalar quantization) on the LM's audio outputs.
- **The base LM plans and the DiT draws.** The base LM sees text and past audio and emits one hidden state per patch. A local diffusion transformer (`feat_decoder.estimator.*`, conditioned through `cond_proj` and a `delta_time_mlp`) turns that state into the next 4 latent frames.
- **The residual LM** is a short side-stack. It refines the base LM's output with the acoustic detail of what was just generated. Its hidden state is concatenated with the base LM's before entering the DiT.

## 3. Rates: why 6.25 tokens per second

| | VoxCPM1.5 | VoxCPM2 |
| --- | --- | --- |
| VAE input rate | 44.1 kHz | **16 kHz** |
| Encoder strides | 2·3·6·7·7 = 1764 | 2·5·8·8 = 640 |
| Latent frame rate | 44100 / 1764 = **25 Hz** | 16000 / 640 = **25 Hz** |
| LM step (patch of 4 frames) | **6.25 Hz** | **6.25 Hz** |
| Decoder strides | 7·7·6·3·2 = 1764 | 8·6·5·2·2·2 = **1920** |
| Output rate | 25 × 1764 = 44.1 kHz | 25 × 1920 = **48 kHz** |

From `config.json` `audio_vae_config`, confirmed by REA's encoder/decoder layer inventories.

The main finding: VoxCPM2's codec is **asymmetric**. It *encodes* at 16 kHz but *decodes* at 48 kHz, so the
decoder upsamples 3× more than the encoder downsamples. The super-resolution is built into the vocoder (section 5).

## 4. What changed from 1.5 to 2 (tensor diff)

All 467 VoxCPM1.5 tensor names (layer index collapsed) still exist in VoxCPM2. Nothing was removed. The differences:

**Wider and deeper backbone.** 40 tensor groups were reshaped:

| | VoxCPM1.5 | VoxCPM2 | Evidence |
| --- | --- | --- | --- |
| Base LM width / FFN | 1024 / 4096 | **2048 / 6144** | `base_lm.layers.N.mlp.gate_proj.weight` 4096×1024 → 6144×2048 |
| Base LM layers | 24 | **28** | layer indices in `base_lm.layers.N` |
| Attention | 16 query heads × 64, 2 KV heads (GQA 8:1) | 16 × **128**, 2 KV heads × 128 | `q_proj` 1024×1024 → 2048×2048; `k_proj` 128×1024 → 256×2048 |
| LocEnc / LocDiT layers | 8 / 8 | **12 / 12** (width stays 1024) | `feat_encoder.encoder.layers.N`, `feat_decoder.estimator.decoder.layers.N` |
| Residual LM | 8 layers, width 1024 | 8 layers, width **2048**, **no RoPE** (`residual_lm_no_rope`) | `residual_lm.*`; RoPE has no weights, so the config is the only evidence for "no RoPE" |
| FSQ bottleneck | 1024 → 256 → 1024 | 2048 → **512** → 2048 | `fsq_layer.in_proj.weight` |
| Embedding | 73448 × 1024 | 73448 × **2048** (same vocabulary) | `base_lm.embed_tokens.weight` |

Parameters: base LM 434M → **1.47B** (64% of the model), residual LM 120M → 378M, LocDiT 124M → 212M, LocEnc 120M → 208M.

**One new tensor in the TTS model: `fusion_concat_proj` (2048 × 4096 + bias).** It changes how the residual LM gets its input.
- VoxCPM1.5 *adds* the two signals: `residual_inputs = enc_outputs + audio_mask * feat_embed` (`model/voxcpm.py:286`).
- VoxCPM2 *concatenates* the base LM output with the audio embedding and projects the 4096-d result back to 2048: `fusion_concat_proj(cat(enc_outputs, audio_mask * feat_embed))` (`model/voxcpm2.py:334`).

A learned fusion keeps the two signals separable instead of mixing them by sum.

**New AudioVAE tensors: a sample-rate-conditioned decoder.**
- `decoder.sr_bin_boundaries` (int32, `[20000, 30000, 40000]`) splits target sample rates into 4 buckets (`torch.bucketize`, `audio_vae_v2.py:343`).
- `decoder.sr_cond_model.N.scale_embed` / `bias_embed` (4 × 2048 each) sit on decoder stages **2–7**. They scale and shift the feature maps per bucket (FiLM-style, `audio_vae_v2.py:261`). The decoder defaults to the 48 kHz bucket (`audio_vae_v2.py:472`).
- The encoder doubled its base width (64 → 128 channels: `encoder.block.N.*` 64 → 128) and lost one stride stage (5 → 4 blocks), matching the move to 16 kHz input.

**Not visible in weights, but in the source: reference-audio tokens.**
- VoxCPM2 adds `ref_audio_start_token` 103 and `ref_audio_end_token` 104 next to the audio tokens 101/102 (`model/voxcpm2.py:183-186`).
- A reference clip is wrapped in its own `[ref_start … ref_end]` segment (`model/voxcpm2.py:425`). That's how "clone from audio only, no transcript" works: the voice prompt is kept structurally apart from the continuation prompt.
- These are IDs inside the existing 73,448-token vocabulary, so the embedding shape doesn't change.

## 5. What this means in practice (for the app in `same_same_but_diffrent`)

- **Cost per second of speech.** Both versions run the LM at 6.25 steps per second of audio, and each step runs the DiT `inference_timesteps` times (×2 with CFG). VoxCPM2's per-step cost is roughly 2.9× VoxCPM1.5's: 2.29B vs 0.80B parameters, and the base LM, which dominates, grew 3.4×. On an 8 GB M2 that's why VoxCPM1.5 stays the fast default and VoxCPM2 is the quality option.
- **Memory.** 2.29B BF16 parameters is 4.6 GB for the weights alone, before the KV cache (8192 max positions), the AudioVAE (94M fp32, 0.38 GB) and SenseVoice. That's tight on 8 GB of unified memory, which is why the app keeps one model loaded at a time.
- **Prompt cache.** Prompt audio passes through the AudioVAE encoder and LocEnc once per prompt, and the results are reusable. That's what the app's per-profile prompt cache exploits.
- **Reference audio quality.** VoxCPM2 reads reference audio at 16 kHz. Uploading 48 kHz references gains nothing on input, because the 48 kHz detail is produced by the decoder.

## 6. Limits

- REA's facts are **declarations**: names, shapes, dtypes, offsets. Weight values, behaviour and runtime compatibility were not verified (REA states this in every evidence file's `limitations`).
- Data-flow claims (sections 2 and 4) come from the upstream source, not the weights. Each one cites the line it came from.
- The VoxCPM2 safetensors evidence comes from a header-only sparse file (section 1). Its full-file SHA-256 is unknown.
- Tokenizer behaviour (`tokenization_voxcpm2.py`) wasn't analyzed beyond the special-token IDs.

## Reproduce

```bash
cd /Users/manvirsingh/Developer/vartalap
./run_rea.sh          # re-runs REA on all four files and rebuilds the summaries
```
