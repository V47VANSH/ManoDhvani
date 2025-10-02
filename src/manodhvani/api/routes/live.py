"""Live audio: browser microphone in, dashboard updates out."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from manodhvani.api import live_state
from manodhvani.pipeline.live import analyse_chunk
from manodhvani.utils.audio import webm_to_wav

logger = logging.getLogger(__name__)

router = APIRouter(tags=["live"])

# How long a dashboard socket may sit idle before we ping it, in seconds.
KEEPALIVE_SECONDS = 30.0


@router.get("/api/live-calls")
async def list_live_calls() -> dict:
    return {"calls": live_state.list_calls()}


@router.get("/api/live-calls/{call_sid}")
async def get_live_call(call_sid: str) -> dict:
    call = live_state.get_call(call_sid)
    if call is None:
        raise HTTPException(status_code=404, detail=f"No live call {call_sid!r}")
    return {"call": call}


@router.websocket("/ws/live-recording")
async def live_recording(websocket: WebSocket) -> None:
    """Transcribe and classify a browser microphone stream, chunk by chunk.

    The browser's MediaRecorder emits a WebM stream where only the first chunk
    carries the container header, so every later chunk has to be prefixed with
    it to decode standalone. Whisper then re-transcribes the growing audio each
    time, and the client is sent the full transcript rather than a delta — the
    old code sliced the previous transcript off by character count, which
    corrupted the text whenever Whisper revised an earlier word.
    """
    await websocket.accept()
    header: bytes | None = None
    chunk_index = 0

    try:
        while True:
            message = json.loads(await websocket.receive_text())
            if message.get("type") != "audio_chunk":
                continue

            chunk = base64.b64decode(message["data"])
            if header is None:
                header = chunk
                payload = chunk
            else:
                payload = header + chunk

            try:
                result = await asyncio.to_thread(_analyse_webm, payload)
            except Exception:
                logger.exception("Could not analyse live chunk %d", chunk_index + 1)
                continue

            if result is None:
                continue

            chunk_index += 1
            await websocket.send_text(json.dumps({"chunk": chunk_index, **result.to_json()}))
    except WebSocketDisconnect:
        logger.info("Live recording client disconnected after %d chunks", chunk_index)
    except Exception:
        logger.exception("Live recording socket failed")


def _analyse_webm(payload: bytes):
    """Decode a WebM payload to WAV on disk and run the live pipeline over it."""
    wav = webm_to_wav(payload)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(wav)
        path = Path(tmp.name)
    try:
        return analyse_chunk(str(path))
    finally:
        path.unlink(missing_ok=True)


@router.websocket("/ws/live-calls")
async def dashboard_feed(websocket: WebSocket) -> None:
    """Push in-progress call updates to the dashboard."""
    await websocket.accept()
    await live_state.subscribe(websocket)
    logger.info("Dashboard subscribed to live calls")

    try:
        active = live_state.list_calls(active_only=True)
        await websocket.send_text(json.dumps({"type": "active_calls", "data": active}))

        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=KEEPALIVE_SECONDS)
            except asyncio.TimeoutError:
                # Nothing from the client; prove the socket is still open so a
                # dead connection is detected here rather than on next publish.
                await websocket.send_text(json.dumps({"type": "ping"}))
    except WebSocketDisconnect:
        logger.info("Dashboard disconnected from live calls")
    except Exception:
        logger.exception("Dashboard feed failed")
    finally:
        await live_state.unsubscribe(websocket)
