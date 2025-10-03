"""Emotion classification with a distress heuristic.

Wraps the 8-class RAVDESS model with one extra rule, because a flat, shocked
voice on an emergency call reads as "neutral" to a model trained on acted
speech. When the model says neutral but the transcript or the background audio
says otherwise, the label is upgraded to fear.

The heuristic is deliberately one-directional and only fires on neutral: it
exists to stop a distressed caller being filed as calm, not to talk the model
out of a confident reading.
"""

from __future__ import annotations

import logging
from typing import Any

import librosa
import numpy as np

from manodhvani.pipeline import emotion as emotion_model

logger = logging.getLogger(__name__)

# Windowed prediction: a 2 s window every 1 s, averaged. A single prediction
# over a whole call is dominated by whichever emotion ran longest.
WINDOW_SECONDS = 2.0
HOP_SECONDS = 1.0

DISTRESS_KEYWORDS = ("help", "hurry", "emergency", "fire", "accident", "police")
DISTRESS_SOUNDS = {"Siren", "Gunshot, gunfire", "Scream"}
DISTRESS_SOUND_THRESHOLD = 0.20
DISTRESS_FLOOR = 0.55


def _preprocess(y: np.ndarray) -> np.ndarray:
    """Trim leading/trailing silence and peak-normalise."""
    y, _ = librosa.effects.trim(y, top_db=25)
    peak = np.max(np.abs(y)) if y.size else 0.0
    return 0.98 * y / peak if peak > 0 else y


def _average_probabilities(y: np.ndarray, sr: int) -> dict[str, float]:
    window, hop = int(WINDOW_SECONDS * sr), int(HOP_SECONDS * sr)
    predictions = [
        emotion_model.predict_from_array(y[start : start + window], sr).probabilities
        for start in range(0, max(len(y) - window + 1, 0), hop)
    ]
    if not predictions:  # shorter than one window
        predictions = [emotion_model.predict_from_array(y, sr).probabilities]

    labels = predictions[0].keys()
    return {label: float(np.mean([p[label] for p in predictions])) for label in labels}


def classify_emotion(
    audio_bytes: bytes,
    *,
    filename: str | None = None,
    context_dict: dict[str, Any] | None = None,
) -> tuple[str, float, dict[str, float]]:
    """Classify audio and apply the distress heuristic.

    Args:
        audio_bytes: raw audio in any format ffmpeg reads.
        filename: unused; kept so existing callers keep working.
        context_dict: optional ``{"full_transcript": str, "background": [...]}``
            used to upgrade a neutral reading.

    Returns:
        ``(label, confidence, probabilities)``, all labels lower case.
    """
    import io

    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None)
    y = _preprocess(y)

    probabilities = _average_probabilities(y, sr)
    label = max(probabilities, key=probabilities.__getitem__)
    confidence = probabilities[label]

    if label == "neutral" and context_dict and _is_distressed(context_dict):
        logger.info("Distress signals present; upgrading neutral to fear")
        label, confidence = "fear", max(confidence, DISTRESS_FLOOR)

    return label, confidence, probabilities


def _is_distressed(context: dict[str, Any]) -> bool:
    transcript = (context.get("full_transcript") or "").lower()
    if any(keyword in transcript for keyword in DISTRESS_KEYWORDS):
        return True

    for event in context.get("background") or []:
        if (
            event.get("label") in DISTRESS_SOUNDS
            and event.get("confidence", 0) > DISTRESS_SOUND_THRESHOLD
        ):
            return True
    return False
