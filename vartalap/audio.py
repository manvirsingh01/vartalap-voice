"""Audio I/O helpers (soundfile + soxr; no ffmpeg needed for wav/flac/ogg)."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf
import soxr


def load_audio(src, sr: int) -> np.ndarray:
    """Load ``src`` (path, bytes or file object) as mono float32 at ``sr``."""
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    wav, file_sr = sf.read(src, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        wav = soxr.resample(wav, file_sr, sr, quality="HQ")
    return np.ascontiguousarray(wav, dtype=np.float32)


def save_audio(path, wav: np.ndarray, sr: int):
    sf.write(path, np.asarray(wav, dtype=np.float32), sr, subtype="PCM_16")


def to_wav_bytes(wav: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def trim_silence(wav: np.ndarray, sr: int, top_db: float = 40.0, keep_ms: float = 150.0) -> np.ndarray:
    """Trim leading/trailing audio quieter than ``top_db`` below the peak (frame RMS), keeping a small margin."""
    if wav.size == 0:
        return wav
    frame = max(1, int(0.02 * sr))
    n = len(wav) // frame
    if n == 0:
        return wav
    rms = np.sqrt((wav[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    thresh = rms.max() * 10 ** (-top_db / 20)
    voiced = np.nonzero(rms >= thresh)[0]
    if voiced.size == 0:
        return wav[:0]
    keep = int(keep_ms / 1000 * sr)
    start = max(0, voiced[0] * frame - keep)
    end = min(len(wav), (voiced[-1] + 1) * frame + keep)
    return wav[start:end]


def loudness_normalize(wav: np.ndarray, target_dbfs: float = -20.0, peak: float = 0.95) -> np.ndarray:
    rms = np.sqrt(np.mean(wav**2) + 1e-12)
    out = wav * (10 ** (target_dbfs / 20) / rms)
    m = np.abs(out).max()
    if m > peak:
        out = out * (peak / m)
    return out.astype(np.float32)
