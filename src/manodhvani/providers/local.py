"""In-process backends: the models run inside the API.

Thin adapters over `manodhvani.pipeline.*`, which still holds the actual model
code. Imports are deferred into the methods so that selecting a remote backend
for a stage means its heavy dependency is never imported — a deployment that
offloads transcription and diarization to Spaces does not need torch or
pyannote resident, which is most of the image.
"""

from __future__ import annotations

import logging
from typing import Any

from manodhvani.providers.base import (
    AudioRef,
    EmotionPrediction,
    ProviderError,
    SpeakerTurn,
    Transcript,
)

logger = logging.getLogger(__name__)


class LocalTranscriber:
    name = "local"

    def transcribe(self, audio: AudioRef, *, language: str | None = None) -> Transcript:
        from manodhvani.pipeline import transcription

        if audio.is_empty():
            return Transcript("")
        y, sr = audio.array()
        return Transcript(transcription.transcribe_array(y, sr, language=language))

    def describe(self) -> dict[str, Any]:
        from manodhvani.config import settings

        return {"backend": "local", "model": settings.whisper_model}


class LocalDiarizer:
    name = "local"

    def diarize(self, audio: AudioRef) -> list[SpeakerTurn]:
        from manodhvani.pipeline import diarization

        with audio.as_path() as path:
            turns = diarization.run_diarization(str(path))
        return [SpeakerTurn(t["speaker"], t["start"], t["end"]) for t in turns]

    def describe(self) -> dict[str, Any]:
        from manodhvani.config import settings

        return {"backend": "local", "model": settings.diarization_model}


class LocalEmotionRecogniser:
    name = "local"

    def __init__(self, *, whole_call: bool = True) -> None:
        # The two trained models take different inputs: the 6-class focal-loss
        # model reads a fixed 3-second window from a file and is used for the
        # whole call, the 8-class one takes a waveform and is used per segment.
        self.whole_call = whole_call

    def predict(self, audio: AudioRef) -> EmotionPrediction:
        from manodhvani.pipeline import emotion

        if audio.is_empty():
            return EmotionPrediction.unknown()

        if self.whole_call:
            with audio.as_path() as path:
                result = emotion.predict_from_file(str(path))
        else:
            y, sr = audio.array()
            result = emotion.predict_from_array(y, sr)
        return EmotionPrediction(result.label, result.confidence, result.probabilities)

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "local",
            "model": (
                "ravdess_cremad_focal_bilstm.h5" if self.whole_call else "ravdess_final_model.h5"
            ),
        }


class LocalClassifier:
    """Gemma via a local Ollama server.

    Named "local" because it is the built-in path, though Ollama is itself
    reached over HTTP — OLLAMA_HOST can already point at another machine.
    """

    name = "ollama"

    def classify(self, text: str) -> dict[str, Any]:
        from manodhvani.pipeline import classification

        return classification.classify_emergency(text)

    def describe(self) -> dict[str, Any]:
        from manodhvani.config import settings

        return {"backend": "ollama", "model": settings.ollama_model, "host": settings.ollama_host}


def _unavailable(stage: str, reason: str) -> ProviderError:
    return ProviderError(f"{stage} is unavailable: {reason}")
