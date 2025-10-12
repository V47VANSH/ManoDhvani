"""ManoDhvani diarization service — pyannote behind an HTTP endpoint.

The slowest stage in the pipeline, and the one most worth moving onto its own
hardware: it is the only stage that really benefits from a GPU. Point the main
API at it with:

    DIARIZATION_BACKEND=manodhvani
    DIARIZATION_URL=https://<you>-manodhvani-diarization.hf.space

Needs HF_TOKEN in the environment, from an account that has accepted the terms
on both pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0. On a
Hugging Face Space, set it as a Secret rather than a Variable.

Self-contained on purpose: a Space is its own git repository and cannot import
from `manodhvani`.

    POST /v1/diarize   multipart: audio=<file>, optional min_duration=<seconds>
                       -> {"segments": [{"speaker", "start", "end"}], "speakers": n}
    GET  /health       -> {"status": "ok", "model": ..., "loaded": bool}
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

import numpy as np

# pyannote still reads the `np.NAN` alias that NumPy 2 removed.
if not hasattr(np, "NAN"):  # pragma: no cover - depends on the installed NumPy
    np.NAN = np.nan

import librosa
import soundfile as sf
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pyannote.audio import Pipeline

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("manodhvani.diarization")

MODEL_NAME = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
# The lowercase spelling is accepted because older checkouts wrote it that
# way in .env; dropping it would break them silently.
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("hf_token")  # noqa: SIM112
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAMPLE_RATE = 16000
MIN_SEGMENT_SECONDS = 0.2
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024
API_TOKEN = os.getenv("SERVICE_TOKEN") or None

_pipeline = None
_lock = threading.Lock()


def get_pipeline() -> Pipeline:
    """Load the pyannote pipeline once, on first request."""
    global _pipeline
    if _pipeline is None:
        with _lock:
            if _pipeline is None:
                if not HF_TOKEN:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "HF_TOKEN is not set. Create a token at "
                            "huggingface.co/settings/tokens and accept the terms on "
                            "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0."
                        ),
                    )
                logger.info("Loading %s on %s", MODEL_NAME, DEVICE)
                started = time.monotonic()
                pipeline = Pipeline.from_pretrained(MODEL_NAME, use_auth_token=HF_TOKEN)
                if pipeline is None:
                    # pyannote returns None rather than raising when the gated
                    # model's terms have not been accepted.
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            f"pyannote returned no pipeline for {MODEL_NAME}. The account "
                            "behind HF_TOKEN has probably not accepted the model's terms."
                        ),
                    )
                _pipeline = pipeline.to(DEVICE)
                logger.info("Loaded in %.1fs", time.monotonic() - started)
    return _pipeline


def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
    if API_TOKEN and authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("PRELOAD_MODEL", "").lower() in {"1", "true", "yes"}:
        get_pipeline()
    yield


app = FastAPI(
    title="ManoDhvani diarization",
    version="1.0.0",
    summary="Speaker diarization with pyannote.",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "loaded": _pipeline is not None,
        "token_configured": bool(HF_TOKEN),
    }


@app.post("/v1/diarize")
async def diarize(
    audio: UploadFile = File(...),
    min_duration: Annotated[float, Form()] = MIN_SEGMENT_SECONDS,
    _: None = Depends(require_token),
) -> dict:
    """Split audio into speaker turns."""
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=422, detail="Uploaded audio is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )

    pipeline = get_pipeline()

    suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        source = Path(tmp.name)

    resampled: Path | None = None
    try:
        # pyannote wants 16 kHz mono and raises on audio shorter than one
        # window rather than padding, so short clips are padded here.
        samples, _ = librosa.load(str(source), sr=SAMPLE_RATE, mono=True)
        if len(samples) < SAMPLE_RATE:
            samples = np.pad(samples, (0, SAMPLE_RATE - len(samples)))

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            resampled = Path(tmp.name)
        sf.write(str(resampled), samples, SAMPLE_RATE)

        started = time.monotonic()
        annotation = pipeline(str(resampled))
        elapsed = time.monotonic() - started

        segments = [
            {"speaker": speaker, "start": round(turn.start, 2), "end": round(turn.end, 2)}
            for turn, _, speaker in annotation.itertracks(yield_label=True)
            if turn.end - turn.start >= min_duration
        ]
        logger.info(
            "Diarized %d bytes into %d segments in %.1fs", len(data), len(segments), elapsed
        )
        return {
            "segments": segments,
            "speakers": len({s["speaker"] for s in segments}),
            "duration": round(elapsed, 2),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Diarization failed")
        raise HTTPException(status_code=500, detail=f"Diarization failed: {exc}") from exc
    finally:
        source.unlink(missing_ok=True)
        if resampled is not None:
            resampled.unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
