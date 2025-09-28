"""Whisper transcription, run locally.

Language is auto-detected rather than forced to English, so Hindi and Punjabi
calls come back in their own script. Nothing leaves the machine.
"""

from __future__ import annotations

import logging
import threading

import librosa
import numpy as np
import torch
import whisper

from manodhvani.config import settings
from manodhvani.utils.audio import TARGET_SAMPLE_RATE, to_mono

logger = logging.getLogger(__name__)

# Below this a segment is shorter than a single mel frame; Whisper would pad it
# to 30 s and hallucinate a sentence out of silence.
MIN_SAMPLES = TARGET_SAMPLE_RATE // 10

_model = None
_model_lock = threading.Lock()


def get_whisper_model():
    """Load the Whisper model once, on first use.

    Loading at import time would cost a few hundred MB and several seconds in
    every process that touches this module, including Streamlit reruns. The
    lock matters because the API runs pipeline stages in a thread pool, so two
    uploads can race here on a cold start.
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info("Loading Whisper '%s' on %s", settings.whisper_model, device)
                _model = whisper.load_model(settings.whisper_model, device=device)
    return _model


def load_audio(audio_path: str) -> tuple[np.ndarray | None, int | None]:
    """Read any ffmpeg-readable file into (samples, rate), or (None, None)."""
    try:
        return librosa.load(audio_path, sr=None)
    except Exception:
        logger.exception("Could not load audio file %s", audio_path)
        return None, None


def transcribe_array(y: np.ndarray | None, sr: int | None, language: str | None = None) -> str:
    """Transcribe a waveform.

    Args:
        y: audio samples.
        sr: sample rate of ``y``.
        language: ISO code to force, or None to let Whisper detect it.

    Returns:
        The transcript, or "" when there is not enough audio to transcribe.
    """
    if y is None or sr is None or len(y) == 0:
        return ""

    audio = to_mono(np.asarray(y, dtype=np.float32))

    if sr != TARGET_SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)

    if len(audio) < MIN_SAMPLES:
        return ""

    result = get_whisper_model().transcribe(
        audio,
        language=language,
        fp16=torch.cuda.is_available(),
    )
    return result["text"].strip()


def transcribe_file(audio_path: str, *, translate: bool = False) -> str:
    """Transcribe a file directly, keeping the spoken language's script.

    Whisper reads a path itself, so this avoids a librosa round trip. Pass
    ``translate=True`` to get English out of a non-English call.
    """
    result = get_whisper_model().transcribe(
        audio_path,
        task="translate" if translate else "transcribe",
        fp16=torch.cuda.is_available(),
        verbose=False,
    )
    return result["text"].strip()
