"""Turn stored documents into JSON the dashboard can read."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from bson import ObjectId

from manodhvani.storage import repository


def sanitize(value: Any) -> Any:
    """Recursively replace BSON types with JSON-serialisable equivalents."""
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    return value


def summary(doc: dict[str, Any]) -> dict[str, Any]:
    """The fields a queue listing needs. Deliberately excludes media."""
    return sanitize(
        {
            "call_sid": doc.get("call_sid"),
            "name": doc.get("name"),
            "from_no": doc.get("from_no"),
            "timestamp": doc.get("timestamp"),
            "category": doc.get("category"),
            "urgency": doc.get("urgency"),
            "summary": doc.get("summary"),
            "emotion": doc.get("emotion"),
            "status": doc.get("status"),
            "attended_by": doc.get("attended_by"),
        }
    )


def full(doc: dict[str, Any], *, include_media: bool = True) -> dict[str, Any]:
    """The whole report, with GridFS ids resolved to base64 payloads.

    Media is fetched only for this endpoint; the list endpoints would otherwise
    return every call's audio on every dashboard refresh.
    """
    payload = sanitize(
        {k: v for k, v in doc.items() if k not in {"audio", "waveform", "spectrogram"}}
    )
    payload["media"] = (
        {
            "audio": repository.fetch_media_b64(doc.get("audio")),
            "waveform": repository.fetch_media_b64(doc.get("waveform")),
            "spectrogram": repository.fetch_media_b64(doc.get("spectrogram")),
        }
        if include_media
        else {}
    )
    return payload
