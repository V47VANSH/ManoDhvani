"""Speaker diarization with pyannote.

Returns `(speaker, start, end)` segments. This is by a wide margin the slowest
stage in the pipeline, so the pipeline object is cached for the life of the
process — reloading it per call was costing several seconds and a few hundred
megabytes of churn on every upload.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from pathlib import Path

import numpy as np

# pyannote still reads the `np.NAN` alias that NumPy 2 removed.
if not hasattr(np, "NAN"):  # pragma: no cover - depends on the installed NumPy
    np.NAN = np.nan

import librosa
import soundfile as sf
import torch
from pyannote.audio import Pipeline

from manodhvani.config import settings
from manodhvani.utils.audio import TARGET_SAMPLE_RATE

logger = logging.getLogger(__name__)

# pyannote's segmentation window; anything shorter cannot produce a usable
# embedding and is dropped rather than padded into a phantom turn.
MIN_SEGMENT_SECONDS = 0.2

_pipeline = None
_pipeline_lock = threading.Lock()


class DiarizationError(RuntimeError):
    """The pyannote pipeline could not be loaded or could not run."""


def get_pipeline() -> Pipeline:
    """Load and cache the pyannote pipeline, moving it to CUDA when available."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                token = settings.require_hf_token()
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                logger.info("Loading %s on %s", settings.diarization_model, device)
                try:
                    pipeline = Pipeline.from_pretrained(
                        settings.diarization_model, use_auth_token=token
                    )
                except Exception as exc:
                    raise DiarizationError(
                        f"Could not load {settings.diarization_model}. Accept the terms on "
                        "both pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0 "
                        f"with the account that owns HF_TOKEN.\n{exc}"
                    ) from exc
                if pipeline is None:
                    raise DiarizationError(
                        f"pyannote returned no pipeline for {settings.diarization_model}. "
                        "This normally means the gated-model terms have not been accepted."
                    )
                _pipeline = pipeline.to(device)
    return _pipeline


def run_diarization(
    audio_path: str,
    min_duration: float = MIN_SEGMENT_SECONDS,
    output_path: str | Path | None = None,
) -> list[dict]:
    """Split audio into speaker turns.

    Args:
        audio_path: any file ffmpeg can read.
        min_duration: drop turns shorter than this, in seconds.
        output_path: optionally also write the segments there as JSON. Previous
            versions always wrote ./diarization_output.json, which put a file in
            whatever directory the server happened to start in.

    Returns:
        ``[{"speaker": "SPEAKER_00", "start": 0.0, "end": 4.2}, ...]``
    """
    pipeline = get_pipeline()

    # pyannote wants 16 kHz mono, and it raises on audio shorter than one
    # window rather than padding, so short clips are padded here.
    audio, _ = librosa.load(audio_path, sr=TARGET_SAMPLE_RATE, mono=True)
    if len(audio) < TARGET_SAMPLE_RATE:
        audio = np.pad(audio, (0, TARGET_SAMPLE_RATE - len(audio)))

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        resampled_path = tmp.name
    try:
        sf.write(resampled_path, audio, TARGET_SAMPLE_RATE)
        logger.info("Diarizing %s", audio_path)
        annotation = pipeline(resampled_path)
    except Exception as exc:
        raise DiarizationError(f"Diarization failed for {audio_path}: {exc}") from exc
    finally:
        Path(resampled_path).unlink(missing_ok=True)

    segments = [
        {"speaker": speaker, "start": round(turn.start, 2), "end": round(turn.end, 2)}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
        if turn.end - turn.start >= min_duration
    ]

    if output_path is not None:
        import json

        Path(output_path).write_text(json.dumps(segments, indent=2), encoding="utf-8")

    logger.info(
        "Found %d segments across %d speakers", len(segments), len({s["speaker"] for s in segments})
    )
    return segments
