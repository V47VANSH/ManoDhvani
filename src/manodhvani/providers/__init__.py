"""Backend selection: which implementation of each stage this process uses.

The pipeline asks for a stage and gets whatever `<STAGE>_BACKEND` names. Nothing
above this module knows whether a model is in-process or behind an API.

    TRANSCRIPTION_BACKEND=local                      # the default: in-process
    TRANSCRIPTION_BACKEND=manodhvani                 # one of services/
    TRANSCRIPTION_URL=https://you-asr.hf.space
    TRANSCRIPTION_TOKEN=hf_...

Backends are built once and cached, because a local one owns a loaded model and
a remote one owns a connection pool. `reset()` drops them, for tests and for the
rare case of reconfiguring in place.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from manodhvani.config import ConfigError, StageConfig, settings
from manodhvani.providers.base import (
    AudioRef,
    Classifier,
    Diarizer,
    EmotionPrediction,
    EmotionRecogniser,
    ProviderError,
    SpeakerTurn,
    Transcriber,
    Transcript,
)
from manodhvani.providers.http import RemoteEndpoint

__all__ = [
    "AudioRef",
    "Classifier",
    "Diarizer",
    "EmotionPrediction",
    "EmotionRecogniser",
    "ProviderError",
    "SpeakerTurn",
    "Transcriber",
    "Transcript",
    "describe_backends",
    "get_classifier",
    "get_diarizer",
    "get_emotion_recogniser",
    "get_transcriber",
    "reset",
]

logger = logging.getLogger(__name__)

LOCAL = "local"

_cache: dict[str, Any] = {}
_lock = threading.Lock()


def _endpoint(stage: StageConfig) -> RemoteEndpoint:
    if not stage.url:
        raise ConfigError(
            f"{stage.name.upper()}_BACKEND is {stage.backend!r} but "
            f"{stage.name.upper()}_URL is not set. Point it at the deployed service, "
            f"e.g. https://your-space.hf.space"
        )
    return RemoteEndpoint(
        url=stage.url,
        token=stage.token,
        timeout=stage.timeout,
        max_attempts=stage.max_attempts,
    )


def _build(key: str, factory) -> Any:
    if key not in _cache:
        with _lock:
            if key not in _cache:
                _cache[key] = factory()
    return _cache[key]


def get_transcriber() -> Transcriber:
    def build() -> Transcriber:
        stage = settings.transcription
        if stage.backend == LOCAL:
            from manodhvani.providers.local import LocalTranscriber

            return LocalTranscriber()
        if stage.backend == "manodhvani":
            from manodhvani.providers.remote import RemoteTranscriber

            return RemoteTranscriber(_endpoint(stage))
        if stage.backend == "hf-inference":
            from manodhvani.providers.remote import HfInferenceTranscriber

            return HfInferenceTranscriber(_endpoint(stage))
        raise ConfigError(
            f"Unknown TRANSCRIPTION_BACKEND {stage.backend!r}. "
            "Expected one of: local, manodhvani, hf-inference"
        )

    return _build("transcription", build)


def get_diarizer() -> Diarizer:
    def build() -> Diarizer:
        stage = settings.diarization
        if stage.backend == LOCAL:
            from manodhvani.providers.local import LocalDiarizer

            return LocalDiarizer()
        if stage.backend == "manodhvani":
            from manodhvani.providers.remote import RemoteDiarizer

            return RemoteDiarizer(_endpoint(stage))
        raise ConfigError(
            f"Unknown DIARIZATION_BACKEND {stage.backend!r}. Expected one of: local, manodhvani"
        )

    return _build("diarization", build)


def get_emotion_recogniser(*, whole_call: bool = True) -> EmotionRecogniser:
    """The emotion model.

    ``whole_call`` picks between the two trained models: the 6-class focal-loss
    one for a whole recording, the 8-class one for a single speaker turn. They
    are cached separately because a local backend holds a different loaded
    model for each.
    """
    scope = "call" if whole_call else "segment"

    def build() -> EmotionRecogniser:
        stage = settings.emotion
        if stage.backend == LOCAL:
            from manodhvani.providers.local import LocalEmotionRecogniser

            return LocalEmotionRecogniser(whole_call=whole_call)
        if stage.backend == "manodhvani":
            from manodhvani.providers.remote import RemoteEmotionRecogniser

            return RemoteEmotionRecogniser(_endpoint(stage), whole_call=whole_call)
        if stage.backend == "hf-inference":
            from manodhvani.providers.remote import HfInferenceEmotionRecogniser

            return HfInferenceEmotionRecogniser(_endpoint(stage))
        raise ConfigError(
            f"Unknown EMOTION_BACKEND {stage.backend!r}. "
            "Expected one of: local, manodhvani, hf-inference"
        )

    return _build(f"emotion:{scope}", build)


def get_classifier() -> Classifier:
    def build() -> Classifier:
        stage = settings.classification
        if stage.backend in {LOCAL, "ollama"}:
            from manodhvani.providers.local import LocalClassifier

            return LocalClassifier()
        if stage.backend == "manodhvani":
            from manodhvani.providers.remote import RemoteClassifier

            return RemoteClassifier(_endpoint(stage))
        if stage.backend == "openai":
            from manodhvani.providers.remote import OpenAiClassifier

            return OpenAiClassifier(_endpoint(stage), settings.classification_model)
        raise ConfigError(
            f"Unknown CLASSIFICATION_BACKEND {stage.backend!r}. "
            "Expected one of: ollama, manodhvani, openai"
        )

    return _build("classification", build)


def describe_backends() -> dict[str, Any]:
    """What each stage is configured to use, for /health/ready.

    Built from configuration rather than by instantiating the backends, so
    asking does not load a model or open a connection.
    """
    described: dict[str, Any] = {}
    for stage in (
        settings.transcription,
        settings.diarization,
        settings.emotion,
        settings.classification,
    ):
        entry: dict[str, Any] = {"backend": stage.backend}
        if stage.backend not in {LOCAL, "ollama"}:
            entry["url"] = stage.url or "unset"
            entry["authenticated"] = bool(stage.token)
        described[stage.name] = entry
    return described


def reset() -> None:
    """Drop every cached backend, closing any HTTP clients."""
    with _lock:
        for backend in _cache.values():
            client = getattr(backend, "client", None)
            if client is not None and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:  # pragma: no cover - teardown best effort
                    logger.debug("Closing a provider client failed", exc_info=True)
        _cache.clear()
