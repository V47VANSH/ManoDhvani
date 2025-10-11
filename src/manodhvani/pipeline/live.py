"""The live pipeline: one chunk of an in-progress call at a time.

Where `batch` diarizes and renders plots, this does the two things that are
worth doing while someone is still on the line — transcribe, and read the
caller's emotional state — and returns fast enough to be run per chunk.

Like the batch pipeline it goes through `manodhvani.providers`, so the same
models serve both paths wherever they happen to be deployed. Note that a remote
backend adds a network round trip per chunk, which matters more here than in
the batch path: keep the service close, or leave these stages local.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from manodhvani import providers
from manodhvani.providers.base import AudioRef, EmotionPrediction
from manodhvani.storage.schema import utcnow

logger = logging.getLogger(__name__)

# Below this a chunk is almost certainly silence or a truncated container, and
# Whisper will invent a sentence for it.
MIN_CHUNK_BYTES = 1000


@dataclass
class ChunkAnalysis:
    """One analysed chunk of a live call."""

    transcript: str
    emotion: str
    confidence: float
    emotion_probs: dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=utcnow)
    call_sid: str | None = None

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data


def analyse_chunk(audio_path: str, call_sid: str | None = None) -> ChunkAnalysis | None:
    """Transcribe and classify one chunk, or None if there is nothing in it.

    Returns None rather than raising: a live call produces a chunk every few
    seconds and one bad chunk should not close the socket.
    """
    if not os.path.exists(audio_path):
        logger.warning("Chunk file does not exist: %s", audio_path)
        return None

    size = os.path.getsize(audio_path)
    if size < MIN_CHUNK_BYTES:
        logger.debug("Skipping %d-byte chunk", size)
        return None

    audio = AudioRef.from_path(audio_path)

    try:
        transcript = providers.get_transcriber().transcribe(audio).text
    except Exception:
        logger.exception("Could not transcribe live chunk")
        return None

    if not transcript.strip():
        return None

    try:
        prediction = providers.get_emotion_recogniser(whole_call=True).predict(audio)
    except Exception:
        # The transcript is the more useful half; keep it and be explicit that
        # the emotion is unknown rather than reporting a default as a reading.
        logger.exception("Emotion classification failed for live chunk")
        prediction = EmotionPrediction.unknown()

    return ChunkAnalysis(
        transcript=transcript,
        emotion=prediction.label,
        confidence=prediction.confidence,
        emotion_probs=prediction.probabilities,
        call_sid=call_sid,
    )
