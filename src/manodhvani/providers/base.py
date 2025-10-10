"""What every model stage looks like, regardless of where it runs.

Each ML stage — transcription, diarization, emotion, classification — is a
protocol here with two implementations: one that loads the model in-process
(`providers.local`) and one that calls an HTTP service (`providers.remote`).
The pipeline only ever sees the protocol, so moving a model onto a Hugging Face
Space or swapping it for a vendor API is a configuration change.

The unit of exchange is `AudioRef`. The local backends want a numpy array or a
path; the remote ones want encoded bytes in a request body. AudioRef holds
whichever form it was given and converts lazily, so running everything locally
costs no encoding and running everything remotely costs no redundant decode.
"""

from __future__ import annotations

import io
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

# Everything crossing a stage boundary is 16 kHz mono, so a service never has to
# guess what it was handed.
TARGET_SAMPLE_RATE = 16000


class ProviderError(RuntimeError):
    """A stage could not produce a result.

    Raised by both backends so the pipeline's per-stage error handling does not
    need to know whether the failure was a missing weights file or a 502.
    """


class SpeakerTurn(NamedTuple):
    speaker: str
    start: float
    end: float

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> SpeakerTurn:
        return cls(str(data["speaker"]), float(data["start"]), float(data["end"]))

    def to_json(self) -> dict[str, Any]:
        return {"speaker": self.speaker, "start": self.start, "end": self.end}


class Transcript(NamedTuple):
    text: str
    language: str | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Transcript:
        return cls(str(data.get("text", "")).strip(), data.get("language"))


class EmotionPrediction(NamedTuple):
    """Unpacks as the ``(label, confidence, probabilities)`` triple."""

    label: str
    confidence: float
    probabilities: dict[str, float]

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> EmotionPrediction:
        return cls(
            str(data.get("label", "unknown")),
            float(data.get("confidence", 0.0)),
            {str(k): float(v) for k, v in (data.get("probabilities") or {}).items()},
        )

    @classmethod
    def unknown(cls) -> EmotionPrediction:
        """What to report when the model is unavailable.

        Deliberately not a plausible-looking guess: a missing model should show
        up in the report as "unknown" rather than as a confident "neutral" a
        dispatcher might act on.
        """
        return cls("unknown", 0.0, {})


@dataclass
class AudioRef:
    """A piece of audio, in whichever form it currently exists.

    Construct from whatever you have; ask for whatever you need. Conversions
    are memoised, so passing one AudioRef to several stages decodes once.
    """

    _path: Path | None = None
    _data: bytes | None = None
    _array: tuple[np.ndarray, int] | None = None
    _owns_path: bool = field(default=False, repr=False)

    @classmethod
    def from_path(cls, path: str | Path) -> AudioRef:
        return cls(_path=Path(path))

    @classmethod
    def from_bytes(cls, data: bytes) -> AudioRef:
        return cls(_data=data)

    @classmethod
    def from_array(cls, y: np.ndarray, sr: int) -> AudioRef:
        return cls(_array=(y, sr))

    # --- accessors --------------------------------------------------------

    def array(self) -> tuple[np.ndarray, int]:
        """Samples and sample rate, decoding if necessary."""
        if self._array is None:
            import librosa

            if self._path is not None:
                self._array = librosa.load(str(self._path), sr=None)
            elif self._data is not None:
                self._array = librosa.load(io.BytesIO(self._data), sr=None)
            else:  # pragma: no cover - guarded by the constructors
                raise ProviderError("AudioRef holds no audio")
        return self._array

    def to_bytes(self) -> bytes:
        """WAV bytes, encoding if necessary.

        Encoded at 16 kHz mono because that is what every stage wants and it is
        roughly a third the size of the 44.1 kHz stereo a phone might hand us —
        which matters when the next hop is someone else's network.
        """
        if self._data is None:
            if self._path is not None:
                self._data = self._path.read_bytes()
            else:
                y, sr = self.array()
                self._data = encode_wav(y, sr)
        return self._data

    @contextmanager
    def as_path(self, suffix: str = ".wav") -> Iterator[Path]:
        """A real file on disk, for libraries that only accept a path."""
        if self._path is not None:
            yield self._path
            return

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(self.to_bytes())
            path = Path(tmp.name)
        try:
            yield path
        finally:
            path.unlink(missing_ok=True)

    def is_empty(self) -> bool:
        if self._array is not None:
            return len(self._array[0]) == 0
        if self._data is not None:
            return len(self._data) == 0
        return self._path is None or not self._path.exists()


def encode_wav(y: np.ndarray, sr: int, target_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Encode a float waveform as 16-bit mono PCM WAV."""
    import librosa

    audio = np.asarray(y, dtype=np.float32)
    if audio.ndim > 1:
        axis = 0 if audio.shape[0] < audio.shape[1] else 1
        audio = audio.mean(axis=axis)

    if sr != target_rate:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_rate)

    # Clip before scaling: a normalised-but-hot waveform would otherwise wrap
    # around int16 and come back as loud noise.
    samples = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(target_rate)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


# --- stage protocols ------------------------------------------------------


@runtime_checkable
class Transcriber(Protocol):
    def transcribe(self, audio: AudioRef, *, language: str | None = None) -> Transcript: ...


@runtime_checkable
class Diarizer(Protocol):
    def diarize(self, audio: AudioRef) -> list[SpeakerTurn]: ...


@runtime_checkable
class EmotionRecogniser(Protocol):
    def predict(self, audio: AudioRef) -> EmotionPrediction: ...


@runtime_checkable
class Classifier(Protocol):
    def classify(self, text: str) -> dict[str, Any]: ...


@runtime_checkable
class Probe(Protocol):
    """Optional: lets /health/ready report on a backend without invoking it."""

    def describe(self) -> dict[str, Any]: ...
