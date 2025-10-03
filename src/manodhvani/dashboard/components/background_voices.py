"""Background sound detection with YAMNet.

Picks out sirens, gunshots, screams and alarms behind the speech. The detector
is built on first use rather than at import — constructing it downloads the
model from TF Hub, which used to happen as a side effect of importing the
dashboard and made an offline start hang and then fail.
"""

from __future__ import annotations

import csv
import io
import logging
import threading
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from manodhvani.config import settings

logger = logging.getLogger(__name__)

CLASS_MAP_PATH = Path(__file__).parent / "yamnet_class_map.csv"
YAMNET_CLASS_COUNT = 521
# YAMNet scores a 0.96 s window every 0.48 s; it reports the frame length as
# 0.975 s in its own docs, which is what the start times below assume.
WINDOW_SECONDS = 0.975
CONFIDENCE_THRESHOLD = 0.3

EMERGENCY_KEYWORDS = (
    "siren",
    "gunshot",
    "explosion",
    "scream",
    "glass",
    "car horn",
    "bark",
    "crowd",
    "baby cry",
    "fire alarm",
    "crash",
    "shout",
    "alarm",
    "emergency",
)

_detector = None
_lock = threading.Lock()


class BackgroundSoundDetector:
    def __init__(self) -> None:
        import tensorflow_hub as hub

        logger.info("Loading YAMNet from %s", settings.yamnet_handle)
        self.model = hub.load(settings.yamnet_handle)
        self.class_names = self._load_class_names()

    @staticmethod
    def _load_class_names() -> list[str]:
        with open(CLASS_MAP_PATH, encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)  # header: index,mid,display_name
            names = [row[2] for row in reader]

        if len(names) != YAMNET_CLASS_COUNT:
            raise ValueError(
                f"{CLASS_MAP_PATH} has {len(names)} classes, expected {YAMNET_CLASS_COUNT}. "
                "It must match the YAMNet build in YAMNET_HANDLE."
            )
        return names

    def detect(self, audio_bytes: bytes) -> list[dict[str, Any]]:
        audio, _ = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
        scores, _, _ = self.model(audio)

        events = []
        for index, window in enumerate(scores.numpy()):
            best = int(np.argmax(window))
            confidence = float(window[best])
            label = self.class_names[best]
            if confidence <= CONFIDENCE_THRESHOLD:
                continue
            if not any(keyword in label.lower() for keyword in EMERGENCY_KEYWORDS):
                continue
            events.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "start_time": round(index * WINDOW_SECONDS, 3),
                    "duration": WINDOW_SECONDS,
                }
            )
        return events


def get_detector() -> BackgroundSoundDetector:
    global _detector
    if _detector is None:
        with _lock:
            if _detector is None:
                _detector = BackgroundSoundDetector()
    return _detector


def detect_background_sounds(audio_bytes: bytes) -> list[dict[str, Any]]:
    """Emergency-relevant background sounds, or [] if YAMNet is unavailable."""
    try:
        return get_detector().detect(audio_bytes)
    except Exception:
        logger.exception("Background sound detection unavailable")
        return []
