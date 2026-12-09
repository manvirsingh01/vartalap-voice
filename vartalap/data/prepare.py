"""Stage 1 of the data pipeline: read your dataset, clean it, validate it, write a manifest.

Accepted inputs (``--input``):
- a JSONL manifest: one object per line with ``audio`` (path, relative to the manifest is fine) and ``text``;
  optional ``speaker``, ``lang``, ``consent`` (true when the speaker agreed to have their voice cloned);
- an LJSpeech-style folder: ``metadata.csv`` with ``id|text`` or ``id|text|normalized_text`` and ``wavs/<id>.wav``;
- a folder of ``*.wav`` + same-name ``*.txt`` transcripts.

Output (``--out``): ``audio/<id>.flac`` (mono, model input rate, trimmed, loudness-normalised) and
``manifest.jsonl`` + ``rejected.jsonl`` (with reasons) + ``stats.json``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import soundfile as sf

from ..audio import load_audio, loudness_normalize, trim_silence
from ..text.normalize import normalize_text


@dataclass
class PrepareSettings:
    sample_rate: int = 16000  # VoxCPM2 VAE input rate (44100 for VoxCPM1.5)
    min_seconds: float = 1.0
    max_seconds: float = 15.0
    max_unk_ratio: float = 0.02  # reject text the tokenizer can't represent
    min_chars_per_second: float = 2.0  # catches transcripts that are much shorter than the audio
    max_chars_per_second: float = 40.0  # ...or much longer
    val_fraction: float = 0.02
    seed: int = 0


def _iter_items(src: Path) -> Iterator[dict]:
    if src.is_file() and src.suffix == ".jsonl":
        for line in src.read_text(encoding="utf-8").splitlines():
            if line.strip():
                it = json.loads(line)
                p = Path(it["audio"])
                it["audio"] = str(p if p.is_absolute() else src.parent / p)
                yield it
    elif (src / "metadata.csv").exists():
        with open(src / "metadata.csv", encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE):
                if len(row) < 2:
                    continue
                text = row[2] if len(row) > 2 and row[2].strip() else row[1]
                yield {"id": row[0], "audio": str(src / "wavs" / f"{row[0]}.wav"), "text": text}
    elif src.is_dir():
        for wav in sorted(src.rglob("*.wav")):
            txt = wav.with_suffix(".txt")
            if txt.exists():
                yield {"audio": str(wav), "text": txt.read_text(encoding="utf-8").strip(),
                       "speaker": wav.parent.name}
    else:
        raise FileNotFoundError(f"don't know how to read dataset at {src}")


def _uid(item: dict) -> str:
    if item.get("id"):
        return str(item["id"]).replace("/", "_")
    return hashlib.sha1(item["audio"].encode()).hexdigest()[:16]


def prepare(src: str | Path, out: str | Path, tokenizer=None, s: PrepareSettings | None = None,
            default_speaker: str = "speaker0") -> dict:
    s = s or PrepareSettings()
    src, out = Path(src), Path(out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    kept, rejected = [], []
    speakers_without_consent: set[str] = set()

    for item in _iter_items(src):
        uid = _uid(item)
        reason = None
        try:
            wav = load_audio(item["audio"], s.sample_rate)
        except Exception as e:  # unreadable/corrupt file
            rejected.append({**item, "reason": f"unreadable: {e}"})
            continue
        wav = trim_silence(wav, s.sample_rate)
        dur = len(wav) / s.sample_rate
        text = normalize_text(item.get("text", ""))
        if not text:
            reason = "empty transcript"
        elif dur < s.min_seconds:
            reason = f"too short ({dur:.2f}s)"
        elif dur > s.max_seconds:
            reason = f"too long ({dur:.2f}s); split it into sentences first"
        elif not (s.min_chars_per_second <= len(text) / dur <= s.max_chars_per_second):
            reason = f"text/audio length mismatch ({len(text) / dur:.1f} chars/s)"
        elif tokenizer is not None and tokenizer.unk_ratio(text) > s.max_unk_ratio:
            reason = "text contains characters the tokenizer does not know"
        if reason:
            rejected.append({**item, "reason": reason})
            continue
        speaker = str(item.get("speaker") or default_speaker)
        if not item.get("consent", False):
            speakers_without_consent.add(speaker)
        path = out / "audio" / f"{uid}.flac"
        sf.write(path, loudness_normalize(wav), s.sample_rate)
        kept.append({"id": uid, "audio": str(path.relative_to(out)), "text": text, "speaker": speaker,
                     "lang": item.get("lang"), "duration": round(dur, 3)})

    random.Random(s.seed).shuffle(kept)
    n_val = max(1, int(len(kept) * s.val_fraction)) if len(kept) > 20 else 0
    for i, it in enumerate(kept):
        it["split"] = "val" if i < n_val else "train"

    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for it in kept:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(out / "rejected.jsonl", "w", encoding="utf-8") as f:
        for it in rejected:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats = {
        "kept": len(kept), "rejected": len(rejected),
        "hours": round(sum(i["duration"] for i in kept) / 3600, 3),
        "speakers": sorted({i["speaker"] for i in kept}),
        "sample_rate": s.sample_rate,
        "speakers_without_consent_flag": sorted(speakers_without_consent),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats
