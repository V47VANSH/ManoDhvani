"""Dashboard transcription.

A thin wrapper over `manodhvani.pipeline.transcription` so the dashboard and
the API share one loaded Whisper model per process instead of each holding
their own copy.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from manodhvani.pipeline.transcription import transcribe_file

logger = logging.getLogger(__name__)


def transcribe_audio_file(audio_path: str, *, translate: bool = False) -> str:
    """Transcribe a file, keeping the spoken language's script.

    Returns a bracketed error string rather than raising, because the dashboard
    renders this straight into the transcript pane.
    """
    try:
        return transcribe_file(audio_path, translate=translate)
    except Exception as exc:
        logger.exception("Transcription failed for %s", audio_path)
        return f"[transcription failed: {exc}]"


def transcribe_audio_bytes(
    audio_bytes: bytes, *, suffix: str = ".wav", translate: bool = False
) -> str:
    """Transcribe raw bytes, e.g. straight from a Streamlit uploader."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        path = Path(tmp.name)
    try:
        return transcribe_audio_file(str(path), translate=translate)
    finally:
        path.unlink(missing_ok=True)
