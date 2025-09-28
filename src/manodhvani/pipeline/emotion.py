"""Speech emotion recognition with the two trained Keras models.

There are two sets of weights, from two rounds of training:

``ravdess_final_model.h5``
    CNN+BiLSTM over 130x120 MFCCs, 8 classes, trained on RAVDESS. Takes a
    waveform, so it is what the per-segment pass uses.

``ravdess_cremad_focal_bilstm.h5``
    The later model: 6 classes, focal loss, RAVDESS + CREMA-D. Takes a file
    path and reads a fixed 3-second window, so it is used for the whole-call
    summary rather than per segment.

The two were trained with different label sets ("fearful" vs "fear") and the
old code capitalised one and not the other, so a probability dict from one
could not be indexed with a label from the other. Both are normalised to
`CANONICAL_EMOTIONS` here.

Both models are loaded lazily and cached. The previous version called
``load_model()`` inside the prediction function, which re-read the weights from
disk for every five-second sub-chunk of every call.
"""

from __future__ import annotations

import logging
import threading
from typing import NamedTuple

import librosa
import numpy as np

from manodhvani.config import settings

logger = logging.getLogger(__name__)

# One vocabulary across both models, lower case.
CANONICAL_EMOTIONS = (
    "angry",
    "calm",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

_ALIASES = {"fearful": "fear", "surprised": "surprise"}

# Output order is fixed by each model's training-time label encoding; do not
# reorder without retraining.
RAVDESS_LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "calm")
CREMAD_LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")

RAVDESS_SAMPLE_RATE = 22050
RAVDESS_FRAMES = 130
RAVDESS_MFCC = 120

CREMAD_FRAMES = 173
# The focal-loss model was trained on 3-second excerpts starting 0.5 s in, to
# skip the leading silence in the RAVDESS clips. Feeding it a longer window
# shifts the feature distribution, so the crop is kept at inference too.
CREMAD_OFFSET = 0.5
CREMAD_DURATION = 3.0

_models: dict[str, object] = {}
_lock = threading.Lock()


class EmotionPrediction(NamedTuple):
    """Unpacks as the ``(label, confidence, probabilities)`` triple."""

    label: str
    confidence: float
    probabilities: dict[str, float]


def canonical(label: str) -> str:
    label = label.strip().lower()
    return _ALIASES.get(label, label)


def _load(filename: str):
    """Load a Keras model once per process."""
    if filename not in _models:
        with _lock:
            if filename not in _models:
                # Imported here so that `import manodhvani.pipeline.emotion`
                # does not pull TensorFlow into processes that never predict.
                from tensorflow.keras.models import load_model

                path = settings.model_path(filename)
                logger.info("Loading emotion model %s", path)
                _models[filename] = load_model(path, compile=False)
    return _models[filename]


def _summarise(probabilities: np.ndarray, labels) -> EmotionPrediction:
    probs = {canonical(label): float(p) for label, p in zip(labels, probabilities, strict=True)}
    top = max(probs, key=probs.__getitem__)
    return EmotionPrediction(top, probs[top], probs)


def _pad_or_trim(features: np.ndarray, frames: int) -> np.ndarray:
    if features.shape[1] < frames:
        return np.pad(features, ((0, 0), (0, frames - features.shape[1])))
    return features[:, :frames]


def predict_from_array(y: np.ndarray, sr: int) -> EmotionPrediction:
    """Classify a waveform with the 8-class RAVDESS model."""
    if sr != RAVDESS_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=RAVDESS_SAMPLE_RATE)
        sr = RAVDESS_SAMPLE_RATE

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=RAVDESS_MFCC)
    features = _pad_or_trim(mfccs, RAVDESS_FRAMES).T

    predictions = _load("ravdess_final_model.h5").predict(features[np.newaxis, ...], verbose=0)
    return _summarise(predictions[0], RAVDESS_LABELS)


def predict_from_file(audio_path: str) -> EmotionPrediction:
    """Classify a whole call with the 6-class RAVDESS + CREMA-D model."""
    y, sr = librosa.load(
        audio_path, sr=RAVDESS_SAMPLE_RATE, duration=CREMAD_DURATION, offset=CREMAD_OFFSET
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
    features = _pad_or_trim(stacked, CREMAD_FRAMES).T

    predictions = _load("ravdess_cremad_focal_bilstm.h5").predict(
        features[np.newaxis, ...], verbose=0
    )
    return _summarise(predictions[0], CREMAD_LABELS)


def unknown() -> EmotionPrediction:
    """The value to report when the model is unavailable.

    Returned instead of a plausible-looking guess so that a missing weights
    file shows up in the report as "unknown" rather than as a confident
    "neutral" that a dispatcher might act on.
    """
    return EmotionPrediction("unknown", 0.0, {})
