"""Command line: ``vartalap <command> ...`` (or ``python -m vartalap.cli``).

    vartalap download   --variant v2 --out checkpoints/voxcpm2
    vartalap prepare    --input my_dataset/ --out data/prepared --model checkpoints/voxcpm2
    vartalap precompute --prepared data/prepared --model checkpoints/voxcpm2
    vartalap train      --config vartalap/train/configs/t4_v2_lora.yaml [--set max_steps=500 ...]
    vartalap speak      --model checkpoints/voxcpm2 --ref me.wav [--ref-text "..."] [--adapter a.safetensors] \
                        --text "नमस्ते" -o out.wav
    vartalap export     --base checkpoints/voxcpm2 --adapter runs/x/adapter_step003000.safetensors --out my_model
    vartalap serve      --model checkpoints/voxcpm2 --port 8000
"""

from __future__ import annotations

import argparse
import sys
import time

import yaml


def _download(a):
    from .weights import download_pretrained

    print(download_pretrained(a.variant, a.out))


def _prepare(a):
    from .config import ModelConfig
    from .data.prepare import PrepareSettings, prepare
    from .text.tokenizer import TextTokenizer

    sr = a.sample_rate or ModelConfig.from_file(a.model).vae.sample_rate
    s = PrepareSettings(sample_rate=sr, min_seconds=a.min_seconds, max_seconds=a.max_seconds)
    stats = prepare(a.input, a.out, TextTokenizer(a.model), s, default_speaker=a.speaker)
    print(yaml.safe_dump(stats, allow_unicode=True))
    if stats["speakers_without_consent_flag"]:
        print("NOTE: these speakers have no `consent: true` in the manifest. Only train on voices you have "
              "permission to clone:", ", ".join(stats["speakers_without_consent_flag"]), file=sys.stderr)


def _precompute(a):
    from .config import ModelConfig
    from .data.precompute import precompute
    from .modules.audiovae import AudioVAE
    from .text.tokenizer import TextTokenizer
    from .weights import _read_vae_state, resolve_device
    from pathlib import Path

    cfg = ModelConfig.from_file(a.model)
    vae = AudioVAE(cfg.vae)
    vae.load_state_dict(_read_vae_state(Path(a.model)))
    print(precompute(a.prepared, vae, TextTokenizer(a.model), cfg.patch_size, a.out, resolve_device(a.device)))


def _train(a):
    from .train.trainer import Trainer, TrainConfig

    overrides = {}
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        overrides[k] = yaml.safe_load(v)
    cfg = TrainConfig.from_yaml(a.config, overrides)
    print(Trainer(cfg, device=a.device).train())


def _speak(a):
    from .audio import save_audio
    from .engine import GenerationSettings, VoiceEngine

    eng = VoiceEngine.from_pretrained(a.model, device=a.device, adapter=a.adapter)
    voice = eng.clone(a.ref, prompt_text=a.ref_text) if a.ref else None
    t = time.time()
    wav = eng.speak(a.text, voice, GenerationSettings(steps=a.steps, cfg=a.cfg, seed=a.seed))
    dur = len(wav) / eng.sample_rate
    save_audio(a.output, wav, eng.sample_rate)
    print(f"wrote {a.output}: {dur:.2f}s audio in {time.time() - t:.1f}s (RTF {(time.time() - t) / max(dur, 1e-6):.2f})")


def _export(a):
    from .export import export_full_run, merge_adapter

    if a.adapter:
        print(merge_adapter(a.base, a.adapter, a.out))
    elif a.run:
        print(export_full_run(a.base, a.run, a.out))
    else:
        sys.exit("give --adapter (LoRA run) or --run (full fine-tune run)")


def _serve(a):
    import uvicorn

    from .engine import VoiceEngine
    from .server.app import create_app

    eng = VoiceEngine.from_pretrained(a.model, device=a.device)
    uvicorn.run(create_app(eng, a.voices_dir), host=a.host, port=a.port)


def main(argv=None):
    p = argparse.ArgumentParser("vartalap")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download", help="download pretrained VoxCPM weights")
    s.add_argument("--variant", choices=["v15", "v2"], default="v2")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_download)

    s = sub.add_parser("prepare", help="clean + validate a dataset into a manifest")
    s.add_argument("--input", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--model", required=True, help="checkpoint dir (for tokenizer + sample rate)")
    s.add_argument("--sample-rate", type=int, default=None)
    s.add_argument("--min-seconds", type=float, default=1.0)
    s.add_argument("--max-seconds", type=float, default=15.0)
    s.add_argument("--speaker", default="speaker0", help="speaker name when the dataset doesn't give one")
    s.set_defaults(fn=_prepare)

    s = sub.add_parser("precompute", help="encode prepared audio to VAE latents")
    s.add_argument("--prepared", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", default=None)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=_precompute)

    s = sub.add_parser("train", help="fine-tune (LoRA or full)")
    s.add_argument("--config", required=True)
    s.add_argument("--set", nargs="*", help="override config keys, e.g. max_steps=500 out_dir=runs/x")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=_train)

    s = sub.add_parser("speak", help="synthesize speech")
    s.add_argument("--model", required=True)
    s.add_argument("--text", required=True)
    s.add_argument("--ref", default=None, help="voice to clone (wav/flac)")
    s.add_argument("--ref-text", default=None, help="exact transcript of --ref (continuation cloning)")
    s.add_argument("--adapter", default=None)
    s.add_argument("--steps", type=int, default=10)
    s.add_argument("--cfg", type=float, default=2.0)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--device", default="auto")
    s.add_argument("-o", "--output", default="out.wav")
    s.set_defaults(fn=_speak)

    s = sub.add_parser("export", help="merge a LoRA adapter / full run into a checkpoint dir")
    s.add_argument("--base", required=True)
    s.add_argument("--adapter", default=None)
    s.add_argument("--run", default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_export)

    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--model", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--device", default="auto")
    s.add_argument("--voices-dir", default="voices")
    s.set_defaults(fn=_serve)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
