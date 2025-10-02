"""Upload a recording and get the report back."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from manodhvani.api import serialization
from manodhvani.config import settings
from manodhvani.pipeline.batch import analyse_recording
from manodhvani.storage.schema import utcnow

logger = logging.getLogger(__name__)

router = APIRouter(tags=["uploads"])

# Anything ffmpeg reads works; this list is what the dashboard offers and what
# the error message names, so it stays in step with the frontend's accept list.
ALLOWED_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".webm", ".mp4"}


@router.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)) -> dict:
    """Run the full pipeline over an uploaded recording and store the report.

    Synchronous by design: the caller gets the finished report in the response.
    The analysis itself runs in a worker thread, so the several minutes it takes
    on CPU do not block the event loop or the live-call WebSockets. See the
    README for why this is not a job queue yet.
    """
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio format {suffix!r}. Expected one of: "
            + ", ".join(sorted(ALLOWED_SUFFIXES)),
        )

    temp_path = await asyncio.to_thread(_save_upload, file, suffix)
    try:
        call_sid = f"upload-{Path(file.filename).stem}-{utcnow():%Y%m%dT%H%M%S}"
        logger.info("Analysing upload %s as %s", file.filename, call_sid)

        report = await asyncio.to_thread(analyse_recording, str(temp_path), call_sid)
        return serialization.full(report.to_document(), include_media=True)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Pipeline failed for upload %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
    finally:
        temp_path.unlink(missing_ok=True)


def _save_upload(file: UploadFile, suffix: str) -> Path:
    """Stream the upload to a temp file, refusing anything oversized.

    Streamed in chunks rather than read into memory, and capped, because the
    whole file is held open through a multi-minute analysis.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        path = Path(tmp.name)
        size = 0
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > settings.max_upload_bytes:
                tmp.close()
                path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit",
                )
            tmp.write(chunk)

    if size == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="Uploaded file is empty")
    return path
