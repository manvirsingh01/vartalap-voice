"""HTTP API.

    VARTALAP_MODEL=checkpoints/voxcpm2 uvicorn vartalap.server.app:app --port 8000
    # or: vartalap serve --model checkpoints/voxcpm2

Endpoints
    GET  /health
    POST /voices            multipart: audio=<file>, prompt_text=<transcript, optional>, adapter=<path, optional>
                            -> {"voice_id": ...}   (voice latents are saved under VARTALAP_VOICES_DIR)
    GET  /voices            -> list of voice ids
    DELETE /voices/{id}
    POST /tts               json: {"text", "voice_id"?, "steps"?, "cfg"?, "seed"?} -> audio/wav
    POST /tts/stream        same body -> chunked raw PCM16 mono (sample rate in X-Sample-Rate header)

One model is loaded per process and requests are serialised (the model keeps a KV cache per generation).
"""

from __future__ import annotations

import os
import re
import threading
import uuid
from pathlib import Path

import numpy as np

try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import Response, StreamingResponse
    from pydantic import BaseModel
except ImportError as e:  # pragma: no cover
    raise ImportError("server extras missing: pip install 'vartalap[server]'") from e

from ..audio import to_wav_bytes
from ..engine import GenerationSettings, Voice, VoiceEngine

_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class TTSRequest(BaseModel):
    text: str
    voice_id: str | None = None
    steps: int = 10
    cfg: float = 2.0
    seed: int | None = None
    max_seconds: float = 60.0


def create_app(engine: VoiceEngine | None = None, voices_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="Vartalap TTS")
    lock = threading.Lock()
    state: dict = {"engine": engine}
    vdir = Path(voices_dir or os.environ.get("VARTALAP_VOICES_DIR", "voices"))
    vdir.mkdir(parents=True, exist_ok=True)

    def get_engine() -> VoiceEngine:
        if state["engine"] is None:
            state["engine"] = VoiceEngine.from_pretrained(os.environ.get("VARTALAP_MODEL", "checkpoints/voxcpm2"),
                                                          device=os.environ.get("VARTALAP_DEVICE", "auto"))
        return state["engine"]

    def voice_path(vid: str) -> Path:
        if not _ID.match(vid):
            raise HTTPException(400, "invalid voice_id")
        return vdir / f"{vid}.pt"

    def load_voice(vid: str | None) -> Voice | None:
        if vid is None:
            return None
        p = voice_path(vid)
        if not p.exists():
            raise HTTPException(404, f"unknown voice_id {vid}")
        return Voice.load(p)

    def settings(req: TTSRequest, streaming: bool) -> GenerationSettings:
        if not req.text.strip():
            raise HTTPException(400, "text is empty")
        if len(req.text) > 5000:
            raise HTTPException(413, "text longer than 5000 characters")
        return GenerationSettings(steps=max(1, min(req.steps, 50)), cfg=req.cfg, seed=req.seed,
                                  max_seconds=min(req.max_seconds, 300.0), retry_badcase=not streaming)

    @app.get("/health")
    def health():
        eng = state["engine"]
        return {"ok": True, "loaded": eng is not None,
                "variant": eng.model.cfg.variant if eng else None,
                "sample_rate": eng.sample_rate if eng else None}

    @app.post("/voices")
    async def create_voice(audio: UploadFile = File(...), prompt_text: str | None = Form(None),
                           adapter: str | None = Form(None)):
        data = await audio.read()
        if len(data) > 50 * 1024 * 1024:
            raise HTTPException(413, "audio file larger than 50 MB")
        eng = get_engine()
        try:
            with lock:
                voice = eng.clone(data, prompt_text=prompt_text or None, adapter=adapter or None)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(400, f"could not read audio: {e}")
        vid = uuid.uuid4().hex[:12]
        voice.meta = {"filename": audio.filename}
        voice.save(voice_path(vid))
        return {"voice_id": vid}

    @app.get("/voices")
    def list_voices():
        return {"voices": sorted(p.stem for p in vdir.glob("*.pt"))}

    @app.delete("/voices/{vid}")
    def delete_voice(vid: str):
        p = voice_path(vid)
        if not p.exists():
            raise HTTPException(404, "unknown voice_id")
        p.unlink()
        return {"deleted": vid}

    @app.post("/tts")
    def tts(req: TTSRequest):
        s = settings(req, streaming=False)
        eng = get_engine()
        voice = load_voice(req.voice_id)
        with lock:
            wav = eng.speak(req.text, voice, s)
        return Response(to_wav_bytes(wav, eng.sample_rate), media_type="audio/wav")

    @app.post("/tts/stream")
    def tts_stream(req: TTSRequest):
        s = settings(req, streaming=True)
        eng = get_engine()
        voice = load_voice(req.voice_id)

        def gen():
            with lock:
                for chunk in eng.stream(req.text, voice, s):
                    yield (np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes()

        return StreamingResponse(gen(), media_type="audio/L16",
                                 headers={"X-Sample-Rate": str(eng.sample_rate), "X-Channels": "1"})

    return app


app = create_app() if os.environ.get("VARTALAP_MODEL") else None
