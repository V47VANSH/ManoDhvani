"""ManoDhvani emotion service — the two trained Keras models behind HTTP.

Hosts both of them, selected per request by `scope`:

    scope=call      ravdess_cremad_focal_bilstm.h5 — 6 classes, focal loss,
                    RAVDESS + CREMA-D. Reads a fixed 3-second window; used for
                    a whole recording.
    scope=segment   ravdess_final_model.h5 — 8 classes, RAVDESS. Takes the
                    whole waveform; used for one diarized speaker turn.

They were trained with different label sets ("fearful" vs "fear"), so both are
normalised to one vocabulary before the response leaves here — a caller should
not have to know which model answered.

Weights are not in this repository. Either mount them at MODELS_DIR, or set
HF_MODEL_REPO to a Hugging Face model repo to have them downloaded on startup.

    POST /v1/emotion?scope=call|segment   multipart: audio=<file>
                     -> {"label", "confidence", "probabilities", "model"}
    GET  /health     -> {"status", "models": {...}}
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Annotated, Literal

import librosa
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("manodhvani.emotion")

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
# Optional: a Hugging Face model repo holding the two .h5 files, so a Space can
# fetch its own weights instead of needing a mounted volume.
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO") or None
HF_TOKEN = os.getenv("HF_TOKEN") or None
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024
API_TOKEN = os.getenv("SERVICE_TOKEN") or None

CALL_MODEL = "ravdess_cremad_focal_bilstm.h5"
SEGMENT_MODEL = "ravdess_final_model.h5"

# Output order is fixed by each model's training-time label encoding; do not
# reorder without retraining.
SEGMENT_LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "calm")
CALL_LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")
ALIASES = {"fearful": "fear", "surprised": "surprise"}

SEGMENT_SAMPLE_RATE = 22050
SEGMENT_FRAMES, SEGMENT_MFCC = 130, 120
CALL_FRAMES = 173
# The focal-loss model was trained on 3-second excerpts starting 0.5 s in, to
# skip the leading silence in the RAVDESS clips. Feeding it a longer window
# shifts the feature distribution, so the crop is kept at inference too.
CALL_OFFSET, CALL_DURATION = 0.5, 3.0

_models: dict[str, object] = {}
_lock = threading.Lock()


def canonical(label: str) -> str:
    label = label.strip().lower()
    return ALIASES.get(label, label)


def model_path(filename: str) -> Path:
    local = MODELS_DIR / filename
    if local.exists():
        return local

    if HF_MODEL_REPO:
        from huggingface_hub import hf_hub_download

        logger.info("Fetching %s from %s", filename, HF_MODEL_REPO)
        return Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename=filename, token=HF_TOKEN))

    raise HTTPException(
        status_code=503,
        detail=(
            f"{filename} not found in {MODELS_DIR}. Mount the weights there, or set "
            "HF_MODEL_REPO to a Hugging Face repo that holds them."
        ),
    )


def load(filename: str):
    """Load a Keras model once per process."""
    if filename not in _models:
        with _lock:
            if filename not in _models:
                from tensorflow.keras.models import load_model

                path = model_path(filename)
                logger.info("Loading %s", path)
                started = time.monotonic()
                _models[filename] = load_model(path, compile=False)
                logger.info("Loaded in %.1fs", time.monotonic() - started)
    return _models[filename]


def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
    if API_TOKEN and authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")


def _pad_or_trim(features: np.ndarray, frames: int) -> np.ndarray:
    if features.shape[1] < frames:
        return np.pad(features, ((0, 0), (0, frames - features.shape[1])))
    return features[:, :frames]


def _summarise(probabilities: np.ndarray, labels) -> dict:
    probs = {canonical(label): float(p) for label, p in zip(labels, probabilities, strict=True)}
    top = max(probs, key=probs.__getitem__)
    return {"label": top, "confidence": probs[top], "probabilities": probs}


def predict_segment(path: Path) -> dict:
    """8-class RAVDESS model, over the whole waveform."""
    y, sr = librosa.load(str(path), sr=SEGMENT_SAMPLE_RATE)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=SEGMENT_MFCC)
    features = _pad_or_trim(mfccs, SEGMENT_FRAMES).T

    predictions = load(SEGMENT_MODEL).predict(features[np.newaxis, ...], verbose=0)
    return {**_summarise(predictions[0], SEGMENT_LABELS), "model": SEGMENT_MODEL}


def predict_call(path: Path) -> dict:
    """6-class focal-loss model, over a fixed 3-second window."""
    y, sr = librosa.load(
        str(path), sr=SEGMENT_SAMPLE_RATE, duration=CALL_DURATION, offset=CALL_OFFSET
    )

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    stacked = np.vstack(
        [
            mfcc,
            librosa.feature.delta(mfcc),
            librosa.feature.delta(mfcc, order=2),
            librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)[:40],
            librosa.feature.chroma_stft(y=y, sr=sr)[:40],
            np.mean(librosa.piptrack(y=y, sr=sr)[0], axis=0, keepdims=True)[:40],
        ]
    )
    features = _pad_or_trim(stacked, CALL_FRAMES).T

    predictions = load(CALL_MODEL).predict(features[np.newaxis, ...], verbose=0)
    return {**_summarise(predictions[0], CALL_LABELS), "model": CALL_MODEL}


app = FastAPI(
    title="ManoDhvani emotion",
    version="1.0.0",
    summary="Speech emotion recognition with the trained CNN+BiLSTM models.",
)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "models": {
            "call": {"file": CALL_MODEL, "loaded": CALL_MODEL in _models},
            "segment": {"file": SEGMENT_MODEL, "loaded": SEGMENT_MODEL in _models},
        },
        "models_dir": str(MODELS_DIR),
        "hf_model_repo": HF_MODEL_REPO,
    }


@app.post("/v1/emotion")
async def predict(
    audio: UploadFile = File(...),
    scope: Annotated[Literal["call", "segment"], Query()] = "call",
    _: None = Depends(require_token),
) -> dict:
    """Classify the emotion in an audio file.

    `scope` picks the model: `call` for a whole recording, `segment` for one
    diarized speaker turn.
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
        result = predict_call(path) if scope == "call" else predict_segment(path)
        logger.info(
            "Classified %d bytes as %r (scope=%s) in %.2fs",
            len(data),
            result["label"],
            scope,
            time.monotonic() - started,
        )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Emotion classification failed")
        raise HTTPException(status_code=500, detail=f"Classification failed: {exc}") from exc
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
