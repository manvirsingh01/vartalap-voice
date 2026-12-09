# vartalap

A voice-cloning text-to-speech engine you can fine-tune on your own data. It's our own PyTorch implementation of
the VoxCPM architecture (see `REPORT.md`). It loads the Apache-2.0 VoxCPM1.5 / VoxCPM2 weights as a starting
point and fine-tunes them on your recordings (Hindi/Indic and English included). You can use it as a Python
package or as an HTTP server.

## Status (verified)

- Every tensor name and shape matches both real checkpoints: 467 + 299 (VoxCPM1.5) and 577 + 312 (VoxCPM2) (`tests/test_architecture.py`).
- On VoxCPM1.5 real weights we match the upstream `voxcpm` 2.0.3 package (`tools/parity_check.py`): LM hidden states
  are bit-identical, the VAE and DiT agree to about 1e-5, and a full 9-patch generation matches to 1.2e-5 and stops on the same step.
- End to end on an M2 Mac: we cloned a voice from a reference clip, and Whisper transcribed the output as exactly the requested text.
- Not yet run on real hardware: VoxCPM2 weights (4.6 GB, not downloaded here) and training on a T4. Training is covered by tests
  on a tiny model only (loss goes down, resume works, the merged export equals base + adapter).

## Install

```bash
uv venv --python 3.12 && uv pip install -e '.[server]'      # Mac / Linux
pip install -e '.[train]'                                     # Colab (adds 8-bit Adam)
vartalap download --variant v2  --out checkpoints/voxcpm2     # Hindi + English + 28 more languages, 2.3B
vartalap download --variant v15 --out checkpoints/voxcpm1.5   # smaller (0.8B), zh/en, fast on an 8 GB Mac
```

## Use it in your project

```python
from vartalap import VoiceEngine, GenerationSettings
from vartalap.audio import save_audio

engine = VoiceEngine.from_pretrained("checkpoints/voxcpm2", adapter="runs/me/adapter_step003000.safetensors")
voice = engine.clone("me.wav")                                   # reference-only cloning (v2)
voice = engine.clone("me.wav", prompt_text="exact words in me.wav")  # continuation cloning (v1.5 and v2, best fidelity)
voice.save("voices/me.pt")                                       # latents only; reload with Voice.load
wav = engine.speak("नमस्ते! आज मौसम अच्छा है. Let's go.", voice, GenerationSettings(steps=10, cfg=2.0))
save_audio("out.wav", wav, engine.sample_rate)                    # 48 kHz (v2) / 44.1 kHz (v1.5)
for chunk in engine.stream("Long text…", voice): ...              # 160 ms chunks as they are generated
```

HTTP: `vartalap serve --model checkpoints/voxcpm2`. It exposes `POST /voices` (multipart `audio`, optional `prompt_text`,
`adapter`), `POST /tts` (`{"text", "voice_id"}` returns a WAV), `POST /tts/stream` (raw PCM16, rate in `X-Sample-Rate`),
and `GET /health`.

## Train on your own data

1. **Dataset.** Use clips of 1–15 s with exact transcripts, as `manifest.jsonl` (`audio`, `text`, `speaker`, `consent`), an LJSpeech
   folder, or `.wav` + `.txt` pairs. 1–10 h of clean single-speaker audio is a good target for one voice. Only use voices you have permission to clone.
2. `vartalap prepare --input my_data --out data/prepared --model checkpoints/voxcpm2` resamples, trims, normalizes loudness and
   text, and rejects bad clips with a reason (see `rejected.jsonl`).
3. `vartalap precompute --prepared data/prepared --model checkpoints/voxcpm2` runs the frozen VAE once and stores the latents.
4. `vartalap train --config vartalap/train/configs/t4_v2_lora.yaml` runs LoRA in fp16 with gradient checkpointing. It writes resumable
   checkpoints to Drive, logs val loss, and saves preview WAVs. On Colab, open `notebooks/colab_finetune.ipynb` and run all cells.
5. `vartalap export --base checkpoints/voxcpm2 --adapter runs/…/adapter_stepXXXX.safetensors --out my_model` writes a merged
   model in VoxCPM's layout. You can also keep only the adapter file (a few tens of MB).

## Layout

| Path | What it is |
| --- | --- |
| `vartalap/modules/` | MiniCPM transformer (GQA, LongRoPE, KV cache), LocEnc, LocDiT, flow matching, AudioVAE v1/v2 |
| `vartalap/model.py` | The TTS model: sequence packing, training losses, autoregressive generation |
| `vartalap/engine.py` | `VoiceEngine` / `Voice` Python API |
| `vartalap/data/` | prepare → precompute → bucketed dataset |
| `vartalap/train/` | LoRA, trainer, T4/A100 configs |
| `vartalap/server/app.py` | FastAPI server |
| `vartalap/text/` | tokenizer wrapper, English/Hindi normalizer (numbers, ₹, %, Devanagari digits) |
| `tests/` | `pytest` (21 tests, no downloads needed); `tools/parity_check.py` compares against upstream on real weights |
| `REPORT.md`, `evidence/` | The reverse-engineering study the engine is based on |

`run_rea.sh` reran the REA analysis. The `rea/` clone it used has been removed, so it won't run until you clone
github.com/morluto/rea back into `rea/`. The evidence it produced is still in `evidence/`.
