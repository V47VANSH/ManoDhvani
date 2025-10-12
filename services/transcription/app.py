"""ManoDhvani transcription service — Whisper behind an HTTP endpoint.

Deployable on its own: a Hugging Face Space (Docker SDK), a container, or
anything that runs FastAPI. Point the main API at it with:

    TRANSCRIPTION_BACKEND=manodhvani
    TRANSCRIPTION_URL=https://<you>-manodhvani-asr.hf.space

Self-contained on purpose. A Hugging Face Space is its own git repository, so
this cannot import from `manodhvani` — the small amount of duplication with the
main package is the price of the service being independently deployable.

    POST /v1/transcribe   multipart: audio=<file>, optional language=<iso>
                          -> {"text": ..., "language": ..., "duration": ...}
    GET  /health          -> {"status": "ok", "model": ..., "loaded": bool}
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
import whisper
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("manodhvani.transcription")

MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024
# Optional: when set, callers must present it as `Authorization: Bearer <...>`.
# A Space with no token is world-readable, which is fine for a demo and not for
# real call audio.
API_TOKEN = os.getenv("SERVICE_TOKEN") or None

_model = None
_lock = threading.Lock()


def get_model():
    """Load Whisper once, on first request rather than at import.

    Loading during startup would make the container fail its healthcheck while
    it downloads several hundred megabytes on a cold Space.
    """
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                logger.info("Loading Whisper %r on %s", MODEL_NAME, DEVICE)
                started = time.monotonic()
                _model = whisper.load_model(MODEL_NAME, device=DEVICE)
                logger.info("Loaded in %.1fs", time.monotonic() - started)
    return _model


def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
    """Reject the request unless SERVICE_TOKEN is presented as a bearer token.

    Declared as a Header parameter explicitly: FastAPI would otherwise read a
    plain `authorization` argument as a query string parameter, and the check
    would pass for every request that omitted it.
    """
    if API_TOKEN and authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("PRELOAD_MODEL", "").lower() in {"1", "true", "yes"}:
        get_model()
    yield


app = FastAPI(
    title="ManoDhvani transcription",
    version="1.0.0",
    summary="Whisper transcription with automatic language detection.",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE, "loaded": _model is not None}


@app.post("/v1/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language: str | None = Form(default=None),
    _: None = Depends(require_token),
) -> dict:
    """Transcribe an audio file, keeping the spoken language's script.

    `language` forces an ISO code; omitting it lets Whisper detect one, which
    is what the caller normally wants — forcing English on a Hindi call
    produces a transliteration rather than a translation.
    """
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=422, detail="Uploaded audio is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )

    suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        path = Path(tmp.name)

    try:
        started = time.monotonic()
        result = get_model().transcribe(
            str(path),
            language=language or None,
            fp16=(DEVICE == "cuda"),
            verbose=False,
        )
        elapsed = time.monotonic() - started
        logger.info("Transcribed %d bytes in %.1fs", len(data), elapsed)
        return {
            "text": str(result.get("text", "")).strip(),
            "language": result.get("language"),
            "duration": round(elapsed, 2),
        }
    except Exception as exc:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    # 7860 is the port a Hugging Face Space expects to be listening on.
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
