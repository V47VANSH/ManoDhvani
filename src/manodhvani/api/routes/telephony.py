"""Twilio: answer an incoming call and analyse its media stream live.

Optional. Without TWILIO_* credentials and PUBLIC_BASE_URL these routes stay
registered but refuse, so the rest of the API runs without a Twilio account.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from twilio.twiml.voice_response import Start, VoiceResponse

from manodhvani.api import live_state
from manodhvani.config import ConfigError, settings
from manodhvani.pipeline.live import analyse_chunk
from manodhvani.utils.audio import mulaw_to_wav

logger = logging.getLogger(__name__)

router = APIRouter(tags=["telephony"])

# Twilio sends 20 ms mulaw frames, so 50 frames is a second of audio. Analysis
# takes a few seconds on CPU, so a shorter window would queue up behind itself.
FRAMES_PER_WINDOW = 500
WINDOW_SECONDS = 10.0

GREETING = "Emergency services connected. Please describe your situation clearly."
# Twilio hangs up as soon as the TwiML ends, which would close the stream we
# just started. Pausing holds the line open while the caller talks.
MAX_CALL_SECONDS = 600


@router.post("/webhook/voice")
async def incoming_call(request: Request) -> Response:
    """Answer an incoming call with TwiML that forks its audio to our socket."""
    form = await request.form()
    call_sid = form.get("CallSid")
    if not call_sid:
        raise HTTPException(status_code=400, detail="Twilio webhook is missing CallSid")

    try:
        stream_url = settings.media_stream_url(call_sid)
    except ConfigError as exc:
        # Answering with TwiML that points at localhost would connect the call
        # and then silently drop its audio, which is worse than refusing.
        logger.error("Refusing call %s: %s", call_sid, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    from_number, to_number = form.get("From"), form.get("To")
    logger.info("Incoming call %s from %s to %s", call_sid, from_number, to_number)
    live_state.start_call(call_sid, from_number=from_number, to_number=to_number)

    response = VoiceResponse()
    response.say(GREETING, voice="alice")
    # <Start><Stream> forks the audio and lets the call continue.
    # <Connect><Stream> would hand the call over to the socket and end it as
    # soon as we disconnect.
    start = Start()
    start.stream(url=stream_url)
    response.append(start)
    response.pause(length=MAX_CALL_SECONDS)

    await live_state.broadcast("call_started", live_state.get_call(call_sid))
    return Response(content=str(response), media_type="application/xml")


@router.websocket("/websocket/call/{call_sid}")
async def media_stream(websocket: WebSocket, call_sid: str) -> None:
    """Consume a Twilio Media Stream and analyse it in rolling windows."""
    await websocket.accept()
    logger.info("Media stream connected for %s", call_sid)

    if live_state.get_call(call_sid) is None:
        # Twilio can reconnect a stream after a webhook restart.
        live_state.start_call(call_sid)

    frames: list[bytes] = []
    window_started = datetime.now(timezone.utc)
    transcript_parts: list[str] = []
    chunk_count = 0

    try:
        while True:
            event = json.loads(await websocket.receive_text())
            kind = event.get("event")

            if kind == "media":
                frames.append(base64.b64decode(event["media"]["payload"]))
                elapsed = (datetime.now(timezone.utc) - window_started).total_seconds()
                if len(frames) < FRAMES_PER_WINDOW and elapsed < WINDOW_SECONDS:
                    continue

                chunk_count += 1
                await _process_window(call_sid, b"".join(frames), transcript_parts, chunk_count)
                frames, window_started = [], datetime.now(timezone.utc)

            elif kind == "start":
                logger.info("Media stream started for %s", call_sid)

            elif kind == "stop":
                logger.info("Media stream stopped for %s", call_sid)
                if frames:
                    # Analyse the tail rather than discarding it; the last few
                    # seconds of an emergency call are rarely the least useful.
                    chunk_count += 1
                    await _process_window(call_sid, b"".join(frames), transcript_parts, chunk_count)
                break
    except WebSocketDisconnect:
        logger.info("Media stream disconnected for %s", call_sid)
    except Exception:
        logger.exception("Media stream failed for %s", call_sid)
    finally:
        live_state.end_call(call_sid)
        await live_state.broadcast("call_ended", live_state.get_call(call_sid))


async def _process_window(
    call_sid: str, raw: bytes, transcript_parts: list[str], chunk_count: int
) -> None:
    try:
        result = await asyncio.to_thread(_analyse_mulaw, raw)
    except Exception:
        logger.exception("Could not analyse media window for %s", call_sid)
        return

    if result is None:
        return

    transcript_parts.append(result.transcript)
    transcript = " ".join(transcript_parts).strip()

    live_state.update_call(
        call_sid,
        transcript=transcript,
        emotion=result.emotion,
        confidence=result.confidence,
        emotion_probs=result.emotion_probs,
        last_update=result.timestamp,
        chunk_count=chunk_count,
    )
    await live_state.broadcast("call_update", live_state.get_call(call_sid))
    logger.info(
        "Call %s chunk %d: %s (%.2f)",
        call_sid,
        chunk_count,
        result.emotion,
        result.confidence,
    )


def _analyse_mulaw(raw: bytes):
    wav = mulaw_to_wav(raw)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(wav)
        path = Path(tmp.name)
    try:
        return analyse_chunk(str(path))
    finally:
        path.unlink(missing_ok=True)
