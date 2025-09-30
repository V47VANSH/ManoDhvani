"""The shape of a stored call report.

The batch and live pipelines used to write two different documents into the
same collection — one with a single ``confidence`` float, one with a nested
``audio_data`` list — under keys that included ``"Major emotion"`` (with a
space) and ``"summery"``. Reading a report therefore needed a defensive
``.get()`` for every field, and ``/api/call-reports/urgent`` matched the literal
string ``"urgent"``, which is not in the urgency vocabulary the LLM is asked
for.

There is now one document shape, defined here. ``normalise_report`` upgrades
documents written by the old code on read, so existing collections keep working
without a migration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from manodhvani.pipeline.classification import DEFAULT_URGENCY, URGENCIES

STATUS_PENDING = "pending"
STATUS_ATTENDED = "attended"

# Anything at or above this warrants jumping the queue.
URGENT_LEVELS = frozenset({"critical", "high"})


def utcnow() -> datetime:
    """Timezone-aware UTC now.

    Stored as a real datetime rather than a formatted string so Mongo can sort
    on it; the old code wrote "%Y-%m-%d %H:%M:%S" and then re-parsed it in
    Python to sort.
    """
    return datetime.now(timezone.utc)


@dataclass
class Segment:
    """One diarized speaker turn."""

    speaker: str
    start: float
    end: float
    transcript: str = ""
    emotion: str = "unknown"
    confidence: float = 0.0


@dataclass
class Report:
    call_sid: str
    name: str
    timestamp: datetime = field(default_factory=utcnow)
    from_no: str | None = None

    transcript: str = ""
    segments: list[Segment] = field(default_factory=list)

    emotion: str = "unknown"
    emotion_confidence: float = 0.0
    emotion_probs: dict[str, float] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    category: str = "unclassified"
    urgency: str = DEFAULT_URGENCY
    summary: str = ""
    details: dict[str, str] = field(default_factory=dict)

    status: str = STATUS_PENDING
    attended_by: str | None = None

    # Stages that degraded rather than aborting. Present so a partial analysis
    # is visibly partial instead of looking like a confident empty result.
    warnings: list[str] = field(default_factory=list)

    audio: Any = None
    waveform: Any = None
    spectrogram: Any = None

    def to_document(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def is_urgent(self) -> bool:
        return self.urgency in URGENT_LEVELS


def urgency_rank(urgency: str) -> int:
    """Sort key: 0 is most urgent, unknown values sort last."""
    try:
        return URGENCIES.index(urgency)
    except ValueError:
        return len(URGENCIES)


def normalise_report(doc: dict[str, Any]) -> dict[str, Any]:
    """Read a document written by any version of the pipeline.

    Old keys are mapped onto the current ones so the API has a single shape to
    serialise, whatever wrote the document.
    """
    doc = dict(doc)
    doc.pop("_id", None)

    if "emotion" not in doc and "Major emotion" in doc:
        doc["emotion"] = doc.pop("Major emotion")
    if "emotion_confidence" not in doc and "confidence" in doc:
        doc["emotion_confidence"] = doc.pop("confidence")
    if "summary" not in doc and "summery" in doc:
        doc["summary"] = doc.pop("summery")

    if "segments" not in doc:
        doc["segments"] = _segments_from_audio_data(doc.pop("audio_data", None))

    doc.setdefault("emotion", "unknown")
    doc.setdefault("emotion_confidence", 0.0)
    doc.setdefault("emotion_probs", {})
    doc.setdefault("events", [])
    doc.setdefault("details", {})
    doc.setdefault("category", "unclassified")
    doc.setdefault("urgency", DEFAULT_URGENCY)
    doc.setdefault("summary", "")
    doc.setdefault("status", STATUS_PENDING)
    doc.setdefault("attended_by", None)
    doc.setdefault("transcript", "")
    doc.setdefault("warnings", [])
    return doc


def _segments_from_audio_data(audio_data: Any) -> list[dict[str, Any]]:
    """Convert the legacy ``audio_data`` structure into segments.

    The old shape was ``[{speaker: [transcript, [{emotion: confidence}, ...]]}]``
    with no timestamps, and because the emotion list was never reset between
    segments every entry carried a running total of all previous segments'
    predictions. Only the last (i.e. this segment's own) entry is trustworthy,
    so that is what is kept.
    """
    if not isinstance(audio_data, list):
        return []

    segments: list[dict[str, Any]] = []
    for chunk in audio_data:
        if not isinstance(chunk, dict):
            continue
        for speaker, value in chunk.items():
            transcript, confidences = "", []
            if isinstance(value, (list, tuple)) and len(value) == 2:
                transcript, confidences = value

            emotion, confidence = "unknown", 0.0
            if isinstance(confidences, list) and confidences:
                last = confidences[-1]
                if isinstance(last, dict) and last:
                    emotion = next(iter(last))
                    confidence = float(last[emotion])

            segments.append(
                {
                    "speaker": speaker,
                    "start": 0.0,
                    "end": 0.0,
                    "transcript": transcript if isinstance(transcript, str) else "",
                    "emotion": str(emotion).lower(),
                    "confidence": confidence,
                }
            )
    return segments
