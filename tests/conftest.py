"""Shared fixtures.

The pipeline stages are heavy (Whisper, pyannote, two Keras models, an LLM) and
the default test run must not need any of them, MongoDB, or a network. Anything
that does is marked `integration` and deselected by default.
"""

from __future__ import annotations

import io
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def pytest_collection_modifyitems(config, items):
    """Skip integration tests unless they are asked for by name or marker."""
    if config.getoption("-m"):
        return
    skip = pytest.mark.skip(reason="needs MongoDB/Ollama/model weights; run with -m integration")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def override_settings():
    """Temporarily change values on the frozen `settings` singleton.

    `Settings` is frozen so nothing can reconfigure the app at runtime, which
    also means monkeypatch.setattr cannot touch it. Every module holds the same
    singleton, so writing through `object.__setattr__` and restoring afterwards
    is both sufficient and contained.
    """
    from manodhvani.config import settings

    originals: dict[str, object] = {}

    def apply(**changes):
        for name, value in changes.items():
            originals.setdefault(name, getattr(settings, name))
            object.__setattr__(settings, name, value)
        return settings

    yield apply

    for name, value in originals.items():
        object.__setattr__(settings, name, value)


@pytest.fixture
def sine_wav_bytes() -> bytes:
    """A one-second 440 Hz tone as 16 kHz mono WAV."""
    rate, seconds = 16000, 1.0
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


@pytest.fixture
def sine_wav_file(tmp_path: Path, sine_wav_bytes: bytes) -> Path:
    path = tmp_path / "tone.wav"
    path.write_bytes(sine_wav_bytes)
    return path


@pytest.fixture
def legacy_report() -> dict:
    """A document in the shape the pre-0.3 batch worker wrote.

    Keeps the back-compat path in `normalise_report` honest.
    """
    return {
        "_id": "68f0a1b2c3d4e5f600000001",
        "call_sid": "UploadedAudio-call.wav-2025-07-19 22:14:03",
        "timestamp": "2025-07-19 22:14:03",
        "name": "UploadedAudio-call.wav",
        "transcript": "there has been an accident on the highway",
        "Major emotion": "Fear",
        "confidence": 0.81,
        "emotion_probs": {"Fear": 0.81, "Sad": 0.09},
        "audio_data": [
            {"SPEAKER_00": ["there has been an accident", [{"Fear": 0.7}]]},
            {"SPEAKER_01": ["someone is not breathing", [{"Fear": 0.7}, {"Sad": 0.4}]]},
        ],
        "events": ["No emergency events detected"],
        "category": "accident",
        "urgency": "critical",
        "summery": "Highway collision with an unresponsive victim.",
        "status": "pending",
        "attended_by": None,
    }


@pytest.fixture
def stage():
    """Build a StageConfig, for pointing a stage at a fake backend."""
    from manodhvani.config import StageConfig

    def make(
        name: str,
        backend: str,
        url: str | None = None,
        *,
        token: str | None = None,
        max_attempts: int = 3,
    ) -> StageConfig:
        return StageConfig(
            name=name, backend=backend, url=url, token=token, max_attempts=max_attempts
        )

    return make


@pytest.fixture
def no_sleep(monkeypatch):
    """Remove the retry backoff so a retry test runs in milliseconds."""
    monkeypatch.setattr("manodhvani.providers.http.time.sleep", lambda _seconds: None)
