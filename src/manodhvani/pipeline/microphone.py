"""Record from a local microphone and analyse it in rolling windows.

A development aid for trying the live pipeline without Twilio or a browser:

    uv run --extra mic python -m manodhvani.pipeline.microphone

PyAudio needs PortAudio system libraries, which are awkward to install in slim
containers, so it is an optional extra and imported inside the function. It
used to be imported at module scope by a module the API imported, which meant a
machine without PortAudio could not start the API at all.
"""

from __future__ import annotations

import logging
import tempfile
import wave
from pathlib import Path

from manodhvani.pipeline.live import ChunkAnalysis, analyse_chunk
from manodhvani.utils.audio import TARGET_SAMPLE_RATE

logger = logging.getLogger(__name__)

FRAMES_PER_BUFFER = 4096
CHANNELS = 1
WINDOW_SECONDS = 5


def record_and_analyse(window_seconds: int = WINDOW_SECONDS) -> list[ChunkAnalysis]:
    """Analyse rolling windows from the default input device until Ctrl-C."""
    import pyaudio

    audio = pyaudio.PyAudio()
    stream = audio.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=TARGET_SAMPLE_RATE,
        input=True,
        frames_per_buffer=FRAMES_PER_BUFFER,
    )
    sample_width = audio.get_sample_size(pyaudio.paInt16)
    buffers_per_window = int(TARGET_SAMPLE_RATE / FRAMES_PER_BUFFER * window_seconds)

    results: list[ChunkAnalysis] = []
    print(f"Listening in {window_seconds}s windows. Ctrl-C to stop.")
    try:
        while True:
            frames = [
                stream.read(FRAMES_PER_BUFFER, exception_on_overflow=False)
                for _ in range(buffers_per_window)
            ]
            result = _analyse_frames(b"".join(frames), sample_width)
            if result is not None:
                results.append(result)
                print(f"  {result.emotion:>8} ({result.confidence:.2f})  {result.transcript}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        # Ordered so the device is released even if analysis raised. The old
        # version returned from inside this block, which swallowed exceptions
        # and then re-read a temp file it had already deleted.
        stream.stop_stream()
        stream.close()
        audio.terminate()

    return results


def _analyse_frames(raw: bytes, sample_width: int) -> ChunkAnalysis | None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        path = tmp.name
    try:
        with wave.open(path, "wb") as wav:
            wav.setnchannels(CHANNELS)
            wav.setsampwidth(sample_width)
            wav.setframerate(TARGET_SAMPLE_RATE)
            wav.writeframes(raw)
        return analyse_chunk(path)
    finally:
        Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    record_and_analyse()
