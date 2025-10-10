"""HTTP backends: the models run somewhere else.

Three shapes of remote service are supported, because "put the model behind an
API" means different things depending on where it went:

`manodhvani`
    One of the services under `services/`, deployed as a Hugging Face Space, a
    container, or anything else that can run FastAPI. The contract is ours and
    is documented in services/README.md.

`hf-inference`
    Hugging Face's hosted Inference API / Inference Endpoints, which have their
    own request and response shapes per task. Only tasks with a standard
    pipeline are supported this way — ASR and audio classification.

`openai`
    Any OpenAI-compatible chat-completions endpoint, for the classification
    stage: vLLM, TGI, OpenRouter, Together, or a hosted vendor.

Every backend raises ProviderError on failure, so the pipeline's per-stage
handling is identical whether the model is in-process or three networks away.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from manodhvani.providers.base import (
    AudioRef,
    EmotionPrediction,
    ProviderError,
    SpeakerTurn,
    Transcript,
)
from manodhvani.providers.http import RemoteClient, RemoteEndpoint

logger = logging.getLogger(__name__)


# --- our own service contract ---------------------------------------------


class RemoteTranscriber:
    name = "manodhvani"

    def __init__(self, endpoint: RemoteEndpoint) -> None:
        self.client = RemoteClient(endpoint, stage="transcription")

    def transcribe(self, audio: AudioRef, *, language: str | None = None) -> Transcript:
        if audio.is_empty():
            return Transcript("")
        body = self.client.post_audio("/v1/transcribe", audio.to_bytes())
        return Transcript.from_json(body)

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "url": self.client.endpoint.url}


class RemoteDiarizer:
    name = "manodhvani"

    def __init__(self, endpoint: RemoteEndpoint) -> None:
        self.client = RemoteClient(endpoint, stage="diarization")

    def diarize(self, audio: AudioRef) -> list[SpeakerTurn]:
        if audio.is_empty():
            return []
        body = self.client.post_audio("/v1/diarize", audio.to_bytes())
        segments = body.get("segments")
        if not isinstance(segments, list):
            raise ProviderError("diarization: response has no 'segments' array")
        return [SpeakerTurn.from_json(s) for s in segments]

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "url": self.client.endpoint.url}


class RemoteEmotionRecogniser:
    name = "manodhvani"

    def __init__(self, endpoint: RemoteEndpoint, *, whole_call: bool = True) -> None:
        self.client = RemoteClient(endpoint, stage="emotion")
        self.whole_call = whole_call

    def predict(self, audio: AudioRef) -> EmotionPrediction:
        if audio.is_empty():
            return EmotionPrediction.unknown()
        # The service hosts both trained models; `scope` picks which one, so a
        # single deployment serves the whole-call and per-segment passes.
        body = self.client.post_audio(
            f"/v1/emotion?scope={'call' if self.whole_call else 'segment'}",
            audio.to_bytes(),
        )
        return EmotionPrediction.from_json(body)

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "url": self.client.endpoint.url}


class RemoteClassifier:
    name = "manodhvani"

    def __init__(self, endpoint: RemoteEndpoint) -> None:
        self.client = RemoteClient(endpoint, stage="classification")

    def classify(self, text: str) -> dict[str, Any]:
        from manodhvani.pipeline.classification import fallback, normalise

        if not text.strip():
            return fallback("empty transcript")
        try:
            return normalise(self.client.post_json("/v1/classify", {"text": text}))
        except ProviderError as exc:
            logger.warning("Remote classification failed: %s", exc)
            return fallback(str(exc))

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "url": self.client.endpoint.url}


# --- Hugging Face hosted inference ----------------------------------------


class HfInferenceTranscriber:
    """Hugging Face `automatic-speech-recognition`.

    The audio goes in the raw request body rather than as multipart, and the
    response is `{"text": ...}` with no language field.
    """

    name = "hf-inference"

    def __init__(self, endpoint: RemoteEndpoint) -> None:
        self.client = RemoteClient(endpoint, stage="transcription")

    def transcribe(self, audio: AudioRef, *, language: str | None = None) -> Transcript:
        if audio.is_empty():
            return Transcript("")
        if language:
            # The hosted pipeline has no per-request language parameter; the
            # model's own detection is used and the hint is ignored.
            logger.debug("hf-inference ignores the language hint %r", language)
        body = self.client._request(
            "POST", "", content=audio.to_bytes(), headers={"Content-Type": "audio/wav"}
        )
        return Transcript(str(body.get("text", "")).strip())

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "url": self.client.endpoint.url}


class HfInferenceEmotionRecogniser:
    """Hugging Face `audio-classification`.

    Returns a ranked list of `{label, score}` rather than an object, so it is
    reshaped into the probability dict the rest of the pipeline expects.
    """

    name = "hf-inference"

    def __init__(self, endpoint: RemoteEndpoint) -> None:
        self.client = RemoteClient(endpoint, stage="emotion")

    def predict(self, audio: AudioRef) -> EmotionPrediction:
        if audio.is_empty():
            return EmotionPrediction.unknown()

        import httpx

        url = self.client.endpoint.endpoint("")
        try:
            response = self.client._client.post(
                url, content=audio.to_bytes(), headers={"Content-Type": "audio/wav"}
            )
            response.raise_for_status()
            ranked = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"emotion: {url}: {exc}") from exc

        if not isinstance(ranked, list) or not ranked:
            raise ProviderError("emotion: expected a non-empty list of predictions")

        from manodhvani.pipeline.emotion import canonical

        probabilities = {
            canonical(str(item["label"])): float(item["score"])
            for item in ranked
            if isinstance(item, dict) and "label" in item and "score" in item
        }
        if not probabilities:
            raise ProviderError("emotion: no usable predictions in the response")

        top = max(probabilities, key=probabilities.__getitem__)
        return EmotionPrediction(top, probabilities[top], probabilities)

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "url": self.client.endpoint.url}


# --- OpenAI-compatible chat completions ------------------------------------


class OpenAiClassifier:
    """Classification through any OpenAI-compatible chat-completions endpoint.

    Reuses the prompt and the validation from the local path — only the
    transport differs, and the vocabulary checks matter more here, not less,
    since the model on the other end is whatever the operator configured.
    """

    name = "openai"

    def __init__(self, endpoint: RemoteEndpoint, model: str) -> None:
        self.client = RemoteClient(endpoint, stage="classification")
        self.model = model

    def classify(self, text: str) -> dict[str, Any]:
        from manodhvani.pipeline.classification import (
            TEMPLATE,
            extract_json,
            fallback,
            normalise,
            preprocess_text,
        )

        if not text.strip():
            return fallback("empty transcript")

        prompt = TEMPLATE.replace("{{", "{").replace("}}", "}").format(text=preprocess_text(text))
        try:
            body = self.client.post_json(
                "/chat/completions",
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 500,
                    # Honoured by vLLM and the hosted vendors; ignored elsewhere,
                    # which is why extract_json still runs on the result.
                    "response_format": {"type": "json_object"},
                },
            )
        except ProviderError as exc:
            logger.warning("OpenAI-compatible classification failed: %s", exc)
            return fallback(str(exc))

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            return fallback(f"unexpected response shape: {exc}")

        parsed = extract_json(content if isinstance(content, str) else json.dumps(content))
        if parsed is None:
            return fallback("no JSON object in the model's response")
        return normalise(parsed)

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "url": self.client.endpoint.url, "model": self.model}
