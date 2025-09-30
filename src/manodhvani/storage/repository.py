"""MongoDB access for reports and their media.

The connection is opened on first use rather than at import. Connecting at
import time meant every test, every `--help`, and every worker that only needed
one pipeline stage had to have a reachable MongoDB, and an unreachable one
turned into an import error a long way from its cause.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import threading
from typing import Any, BinaryIO

import gridfs
from bson import ObjectId
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from manodhvani.config import redact, settings
from manodhvani.storage.schema import (
    STATUS_PENDING,
    URGENT_LEVELS,
    Report,
    normalise_report,
    urgency_rank,
)

logger = logging.getLogger(__name__)

_client: MongoClient | None = None
_lock = threading.Lock()


def get_client() -> MongoClient:
    global _client
    if _client is None:
        with _lock:
            if _client is None:
                logger.info("Connecting to MongoDB at %s", redact(settings.mongo_uri))
                _client = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=5000)
    return _client


def get_database() -> Database:
    return get_client()[settings.mongo_db]


def get_collection() -> Collection:
    return get_database()[settings.mongo_collection]


def get_gridfs() -> gridfs.GridFS:
    return gridfs.GridFS(get_database())


def ensure_indexes() -> None:
    """Create the indexes the report queries rely on.

    Called once at API startup. Every list endpoint sorts by timestamp and
    filters on status or urgency; without these a queue of any size is a
    collection scan per dashboard refresh.
    """
    collection = get_collection()
    collection.create_index([("call_sid", ASCENDING)], unique=True, name="call_sid_unique")
    collection.create_index([("timestamp", DESCENDING)], name="timestamp_desc")
    collection.create_index(
        [("status", ASCENDING), ("timestamp", DESCENDING)], name="status_timestamp"
    )
    collection.create_index(
        [("urgency", ASCENDING), ("timestamp", DESCENDING)], name="urgency_timestamp"
    )
    logger.info("MongoDB indexes ensured on %s", settings.mongo_collection)


def ping() -> bool:
    """True when the server answers, for the health endpoint."""
    try:
        get_client().admin.command("ping")
        return True
    except Exception:
        logger.warning("MongoDB ping failed", exc_info=True)
        return False


# --- media ----------------------------------------------------------------


def save_media(data: bytes | BinaryIO, filename: str, content_type: str) -> ObjectId:
    return get_gridfs().put(data, filename=filename, content_type=content_type)


def fetch_media_b64(file_id: Any) -> str | None:
    """Read a GridFS file and return it base64-encoded, or None.

    The previous version also wrote every file it read into ./fetched_files,
    so opening a report in the dashboard left a copy of the call audio on the
    API server's disk each time.
    """
    if not file_id:
        return None
    try:
        return base64.b64encode(get_gridfs().get(file_id).read()).decode("ascii")
    except gridfs.NoFile:
        logger.warning("GridFS id %s is referenced by a report but missing", file_id)
        return None


def delete_media(file_id: Any) -> None:
    if file_id:
        with contextlib.suppress(gridfs.NoFile):
            get_gridfs().delete(file_id)


# --- reports --------------------------------------------------------------


def save_report(report: Report) -> dict[str, Any]:
    """Insert or replace the report for this call_sid."""
    document = report.to_document()
    get_collection().replace_one({"call_sid": report.call_sid}, document, upsert=True)
    logger.info("Stored report %s (%s/%s)", report.call_sid, report.category, report.urgency)
    return document


def get_report(call_sid: str) -> dict[str, Any] | None:
    doc = get_collection().find_one({"call_sid": call_sid})
    return normalise_report(doc) if doc else None


def list_reports(
    *, status: str | None = None, urgent_only: bool = False, limit: int = 0
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {}
    if status:
        query["status"] = status
    if urgent_only:
        # Matches the urgency vocabulary the LLM is actually asked for, rather
        # than the literal string "urgent", which it never returns.
        query["urgency"] = {"$in": list(URGENT_LEVELS)}

    cursor = get_collection().find(query).sort("timestamp", DESCENDING)
    if limit:
        cursor = cursor.limit(limit)
    return [normalise_report(doc) for doc in cursor]


def list_reports_triaged(limit: int = 0) -> list[dict[str, Any]]:
    """Reports in the order a dispatcher should work them.

    Unattended first, then by urgency, then newest first. Sorting in Python
    because the urgency order is semantic (critical > high > moderate), not
    lexicographic.
    """
    reports = list_reports()
    reports.sort(
        key=lambda r: (
            r.get("status") != STATUS_PENDING,
            urgency_rank(r.get("urgency", "")),
            _sort_timestamp(r),
        )
    )
    return reports[:limit] if limit else reports


def _sort_timestamp(report: dict[str, Any]) -> float:
    """Negative epoch seconds, so newer sorts first. Missing dates sort last."""
    from datetime import datetime

    value = report.get("timestamp")
    if isinstance(value, datetime):
        return -value.timestamp()
    if isinstance(value, str):
        try:
            return -datetime.fromisoformat(value).timestamp()
        except ValueError:
            pass
    return 0.0


def mark_attended(call_sid: str, attended_by: str) -> dict[str, Any] | None:
    from manodhvani.storage.schema import STATUS_ATTENDED

    result = get_collection().find_one_and_update(
        {"call_sid": call_sid},
        {"$set": {"status": STATUS_ATTENDED, "attended_by": attended_by}},
        return_document=True,
    )
    return normalise_report(result) if result else None


def reset_for_tests() -> None:
    """Drop the cached client so a test can point at a different server."""
    global _client
    with _lock:
        if _client is not None:
            _client.close()
        _client = None
