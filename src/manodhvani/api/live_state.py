"""In-memory state for calls that are still in progress, and the fan-out to the
dashboard.

Deliberately process-local: a call only exists here between Twilio's first
media frame and the stream stopping, and the finished report goes to MongoDB.
Running more than one API replica would need this moved to Redis — noted in the
README rather than pretended otherwise.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Any

from fastapi import WebSocket

from manodhvani.storage.schema import utcnow

logger = logging.getLogger(__name__)

STATUS_ACTIVE = "active"
STATUS_ENDED = "ended"

_calls: dict[str, dict[str, Any]] = {}
_subscribers: set[WebSocket] = set()
_lock = asyncio.Lock()


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def start_call(call_sid: str, **fields: Any) -> dict[str, Any]:
    _calls[call_sid] = {
        "call_sid": call_sid,
        "status": STATUS_ACTIVE,
        "start_time": utcnow(),
        "transcript": "",
        "emotion": None,
        "confidence": None,
        "chunk_count": 0,
        **fields,
    }
    return _calls[call_sid]


def update_call(call_sid: str, **fields: Any) -> dict[str, Any] | None:
    call = _calls.get(call_sid)
    if call is None:
        return None
    call.update(fields)
    return call


def end_call(call_sid: str) -> dict[str, Any] | None:
    return update_call(call_sid, status=STATUS_ENDED, end_time=utcnow())


def get_call(call_sid: str) -> dict[str, Any] | None:
    call = _calls.get(call_sid)
    return _jsonable(call) if call else None


def list_calls(*, active_only: bool = False) -> list[dict[str, Any]]:
    return [
        _jsonable(call)
        for call in _calls.values()
        if not active_only or call.get("status") == STATUS_ACTIVE
    ]


def forget_call(call_sid: str) -> None:
    _calls.pop(call_sid, None)


async def subscribe(websocket: WebSocket) -> None:
    async with _lock:
        _subscribers.add(websocket)


async def unsubscribe(websocket: WebSocket) -> None:
    async with _lock:
        _subscribers.discard(websocket)


async def broadcast(message_type: str, data: Any) -> None:
    """Push an update to every connected dashboard, dropping dead sockets."""
    async with _lock:
        targets = list(_subscribers)
    if not targets:
        return

    payload = json.dumps({"type": message_type, "data": _jsonable(data)})
    dead = []
    for websocket in targets:
        try:
            await websocket.send_text(payload)
        except Exception:
            # A disconnected client is routine, not an error worth a traceback.
            dead.append(websocket)

    if dead:
        async with _lock:
            for websocket in dead:
                _subscribers.discard(websocket)
        logger.debug("Dropped %d closed dashboard connections", len(dead))


def reset() -> None:
    """Clear all state. For tests."""
    _calls.clear()
    _subscribers.clear()
