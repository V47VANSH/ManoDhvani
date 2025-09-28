"""Audio slicing and format conversion helpers."""

from __future__ import annotations

import io

import librosa
import numpy as np
from pydub import AudioSegment

from manodhvani.utils.ffmpeg import run_ffmpeg

# Whisper, pyannote and YAMNet all want 16 kHz mono; keeping one constant means
# a stage never silently resamples against a different assumption.
TARGET_SAMPLE_RATE = 16000


def slice_audio_ffmpeg(
    input_path: str, output_path: str, start_time: float, end_time: float
) -> None:
    """Write the [start_time, end_time) window of input_path to output_path.

    Re-encodes rather than stream-copying: `-acodec copy` can only cut on a
    keyframe, so a diarized segment boundary would drift by up to a frame and
    the slice could come back empty for short turns.
    """
    run_ffmpeg(
        [
            "-y",
            "-ss",
            str(start_time),
            "-t",
            str(max(end_time - start_time, 0.0)),
            "-i",
            input_path,
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "1",
            output_path,
        ]
    )


def segment_to_array(segment: AudioSegment, sample_rate: int = TARGET_SAMPLE_RATE):
    """Convert a pydub segment to the (samples, rate) pair librosa produces."""
    segment = segment.set_channels(1).set_frame_rate(sample_rate)
    buffer = io.BytesIO()
    segment.export(buffer, format="wav")
    buffer.seek(0)
    return librosa.load(buffer, sr=None)


def to_mono(y: np.ndarray) -> np.ndarray:
    """Mix a possibly-multichannel waveform down to one dimension."""
    if y.ndim <= 1:
        return y
    # librosa hands back (channels, samples); soundfile hands back the
    # transpose. Average over whichever axis is the short one.
    axis = 0 if y.shape[0] < y.shape[1] else 1
    return y.mean(axis=axis)


def webm_to_wav(data: bytes) -> bytes:
    """Decode a browser MediaRecorder chunk to 16 kHz mono WAV."""
    return run_ffmpeg(
        [
            "-f",
            "webm",
            "-i",
            "pipe:0",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "wav",
            "pipe:1",
        ],
        stdin_bytes=data,
    )


def mulaw_to_wav(data: bytes, source_rate: int = 8000) -> bytes:
    """Decode a Twilio Media Stream payload to 16 kHz mono WAV."""
    return run_ffmpeg(
        [
            "-f",
            "mulaw",
            "-ar",
            str(source_rate),
            "-i",
            "pipe:0",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "wav",
            "pipe:1",
        ],
        stdin_bytes=data,
    )
