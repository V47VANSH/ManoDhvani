"""Backend selection, the audio exchange format, and the remote client.

No model is loaded and no network is touched: local backends are only checked
for being selected, and remote ones are driven against a mock transport.
"""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from manodhvani import providers
from manodhvani.config import ConfigError
from manodhvani.providers.base import (
    AudioRef,
    EmotionPrediction,
    ProviderError,
    SpeakerTurn,
    Transcript,
    encode_wav,
)
from manodhvani.providers.http import RemoteClient, RemoteEndpoint


@pytest.fixture(autouse=True)
def clean_providers():
    providers.reset()
    yield
    providers.reset()


class TestAudioRef:
    def test_from_array_round_trips_through_wav(self):
        y = np.sin(np.linspace(0, 20, 16000)).astype(np.float32)
        ref = AudioRef.from_array(y, 16000)

        data = ref.to_bytes()
        assert data.startswith(b"RIFF")

        decoded, rate = AudioRef.from_bytes(data).array()
        assert rate == 16000
        assert len(decoded) == pytest.approx(len(y), rel=0.01)

    def test_from_path_reads_bytes(self, sine_wav_file):
        assert AudioRef.from_path(sine_wav_file).to_bytes().startswith(b"RIFF")

    def test_from_path_decodes_to_an_array(self, sine_wav_file):
        y, sr = AudioRef.from_path(sine_wav_file).array()
        assert sr == 16000
        assert len(y) > 0

    def test_as_path_yields_the_original_file_without_copying(self, sine_wav_file):
        ref = AudioRef.from_path(sine_wav_file)
        with ref.as_path() as path:
            assert path == sine_wav_file
        # A caller-owned file must survive the context manager.
        assert sine_wav_file.exists()

    def test_as_path_materialises_bytes_and_cleans_up(self, sine_wav_bytes):
        ref = AudioRef.from_bytes(sine_wav_bytes)
        with ref.as_path() as path:
            assert path.exists()
            written = path
        assert not written.exists()

    def test_conversions_are_memoised(self):
        ref = AudioRef.from_array(np.zeros(16000, dtype=np.float32), 16000)
        assert ref.to_bytes() is ref.to_bytes()

    def test_is_empty(self):
        assert AudioRef.from_array(np.array([], dtype=np.float32), 16000).is_empty()
        assert AudioRef.from_bytes(b"").is_empty()
        assert not AudioRef.from_array(np.zeros(100, dtype=np.float32), 16000).is_empty()


class TestEncodeWav:
    def test_downmixes_and_resamples(self):
        stereo = np.zeros((2, 44100), dtype=np.float32)
        data = encode_wav(stereo, 44100)

        decoded, rate = AudioRef.from_bytes(data).array()
        assert rate == 16000
        assert decoded.ndim == 1

    def test_clips_rather_than_wrapping(self):
        """A hot waveform must not wrap around int16 into loud noise."""
        hot = np.full(16000, 4.0, dtype=np.float32)
        decoded, _ = AudioRef.from_bytes(encode_wav(hot, 16000)).array()
        assert decoded.max() <= 1.0
        assert decoded.min() >= -1.0


class TestBackendSelection:
    def test_defaults_are_all_local(self):
        assert type(providers.get_transcriber()).__name__ == "LocalTranscriber"
        assert type(providers.get_diarizer()).__name__ == "LocalDiarizer"
        assert type(providers.get_classifier()).__name__ == "LocalClassifier"

    def test_backends_are_cached(self):
        assert providers.get_transcriber() is providers.get_transcriber()

    def test_emotion_scopes_are_cached_separately(self, override_settings):
        """The two scopes use different trained models, so they are not one object."""
        call = providers.get_emotion_recogniser(whole_call=True)
        segment = providers.get_emotion_recogniser(whole_call=False)

        assert call is not segment
        assert call is providers.get_emotion_recogniser(whole_call=True)

    def test_remote_backend_is_selected_by_config(self, override_settings, stage):
        override_settings(transcription=stage("transcription", "manodhvani", "https://asr.example"))
        assert type(providers.get_transcriber()).__name__ == "RemoteTranscriber"

    def test_hf_inference_backend_is_selected(self, override_settings, stage):
        override_settings(emotion=stage("emotion", "hf-inference", "https://api-inference.example"))
        assert type(providers.get_emotion_recogniser()).__name__ == "HfInferenceEmotionRecogniser"

    def test_openai_classifier_is_selected(self, override_settings, stage):
        override_settings(
            classification=stage("classification", "openai", "https://api.example/v1")
        )
        assert type(providers.get_classifier()).__name__ == "OpenAiClassifier"

    def test_remote_backend_without_a_url_is_a_config_error(self, override_settings, stage):
        override_settings(transcription=stage("transcription", "manodhvani", None))
        with pytest.raises(ConfigError, match="TRANSCRIPTION_URL"):
            providers.get_transcriber()

    def test_unknown_backend_names_the_valid_ones(self, override_settings, stage):
        override_settings(diarization=stage("diarization", "magic", "https://x.example"))
        with pytest.raises(ConfigError, match="local, manodhvani"):
            providers.get_diarizer()

    def test_describe_does_not_instantiate_anything(self, override_settings, stage):
        override_settings(
            diarization=stage("diarization", "manodhvani", "https://diar.example", token="t")
        )
        described = providers.describe_backends()

        assert described["diarization"] == {
            "backend": "manodhvani",
            "url": "https://diar.example",
            "authenticated": True,
        }
        assert described["transcription"] == {"backend": "local"}


class TestRemoteClient:
    def test_returns_the_json_body(self):
        client = _client(lambda request: httpx.Response(200, json={"text": "hello"}))
        assert client.post_json("/v1/x", {})["text"] == "hello"

    def test_retries_a_503_then_succeeds(self, no_sleep):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] < 3:
                return httpx.Response(503, text="Space is starting")
            return httpx.Response(200, json={"text": "awake"})

        client = _client(handler)
        assert client.post_json("/v1/x", {})["text"] == "awake"
        assert calls["n"] == 3

    def test_gives_up_after_max_attempts(self, no_sleep):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(503)

        client = _client(handler, max_attempts=2)
        with pytest.raises(ProviderError, match="unreachable after 2 attempts"):
            client.post_json("/v1/x", {})
        assert calls["n"] == 2

    def test_does_not_retry_a_422(self, no_sleep):
        """A 4xx means we sent something wrong; resending sends it again."""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(422, json={"detail": "Uploaded audio is empty"})

        client = _client(handler)
        with pytest.raises(ProviderError, match="Uploaded audio is empty"):
            client.post_json("/v1/x", {})
        assert calls["n"] == 1

    def test_surfaces_the_services_own_message(self, no_sleep):
        client = _client(lambda r: httpx.Response(401, json={"detail": "Invalid bearer token"}))
        with pytest.raises(ProviderError, match="Invalid bearer token"):
            client.post_json("/v1/x", {})

    def test_non_json_body_is_an_error(self, no_sleep):
        client = _client(lambda r: httpx.Response(200, text="<html>gateway</html>"))
        with pytest.raises(ProviderError, match="non-JSON"):
            client.post_json("/v1/x", {})

    def test_a_json_array_is_rejected(self, no_sleep):
        client = _client(lambda r: httpx.Response(200, json=[1, 2]))
        with pytest.raises(ProviderError, match="expected an object"):
            client.post_json("/v1/x", {})

    def test_bearer_token_is_sent(self):
        seen = {}

        def handler(request):
            seen["auth"] = request.headers.get("authorization")
            return httpx.Response(200, json={})

        _client(handler, token="hf_abc").post_json("/v1/x", {})
        assert seen["auth"] == "Bearer hf_abc"

    def test_connection_errors_are_retried_then_reported(self, no_sleep):
        def handler(request):
            raise httpx.ConnectError("no route to host")

        with pytest.raises(ProviderError, match="unreachable"):
            _client(handler, max_attempts=2).post_json("/v1/x", {})


class TestRemoteBackends:
    def test_transcriber_parses_the_response(self, sine_wav_bytes):
        from manodhvani.providers.remote import RemoteTranscriber

        backend = RemoteTranscriber(RemoteEndpoint(url="https://asr.example"))
        backend.client = _client(
            lambda r: httpx.Response(200, json={"text": " help me ", "language": "en"})
        )

        result = backend.transcribe(AudioRef.from_bytes(sine_wav_bytes))
        assert result == Transcript("help me", "en")

    def test_transcriber_short_circuits_empty_audio(self):
        from manodhvani.providers.remote import RemoteTranscriber

        backend = RemoteTranscriber(RemoteEndpoint(url="https://asr.example"))
        backend.client = _client(_never_called)
        assert backend.transcribe(AudioRef.from_bytes(b"")).text == ""

    def test_diarizer_parses_segments(self, sine_wav_bytes):
        from manodhvani.providers.remote import RemoteDiarizer

        backend = RemoteDiarizer(RemoteEndpoint(url="https://diar.example"))
        backend.client = _client(
            lambda r: httpx.Response(
                200,
                json={"segments": [{"speaker": "SPEAKER_00", "start": 0.0, "end": 4.2}]},
            )
        )

        turns = backend.diarize(AudioRef.from_bytes(sine_wav_bytes))
        assert turns == [SpeakerTurn("SPEAKER_00", 0.0, 4.2)]

    def test_diarizer_rejects_a_response_without_segments(self, sine_wav_bytes):
        from manodhvani.providers.remote import RemoteDiarizer

        backend = RemoteDiarizer(RemoteEndpoint(url="https://diar.example"))
        backend.client = _client(lambda r: httpx.Response(200, json={"speakers": 2}))

        with pytest.raises(ProviderError, match="no 'segments'"):
            backend.diarize(AudioRef.from_bytes(sine_wav_bytes))

    def test_emotion_sends_the_scope(self, sine_wav_bytes):
        from manodhvani.providers.remote import RemoteEmotionRecogniser

        seen = {}

        def handler(request):
            seen["url"] = str(request.url)
            return httpx.Response(
                200, json={"label": "fear", "confidence": 0.8, "probabilities": {"fear": 0.8}}
            )

        backend = RemoteEmotionRecogniser(
            RemoteEndpoint(url="https://emo.example"), whole_call=False
        )
        backend.client = _client(handler)

        result = backend.predict(AudioRef.from_bytes(sine_wav_bytes))
        assert result == EmotionPrediction("fear", 0.8, {"fear": 0.8})
        assert "scope=segment" in seen["url"]

    def test_hf_inference_reshapes_a_ranked_list(self, sine_wav_bytes):
        from manodhvani.providers.remote import HfInferenceEmotionRecogniser

        backend = HfInferenceEmotionRecogniser(RemoteEndpoint(url="https://hf.example"))
        backend.client = _client(
            lambda r: httpx.Response(
                200, json=[{"label": "fearful", "score": 0.7}, {"label": "sad", "score": 0.2}]
            )
        )

        result = backend.predict(AudioRef.from_bytes(sine_wav_bytes))
        # "fearful" is normalised to the pipeline's vocabulary.
        assert result.label == "fear"
        assert result.confidence == pytest.approx(0.7)
        assert set(result.probabilities) == {"fear", "sad"}

    def test_classifier_validates_like_the_local_one(self):
        from manodhvani.providers.remote import RemoteClassifier

        backend = RemoteClassifier(RemoteEndpoint(url="https://llm.example"))
        backend.client = _client(
            lambda r: httpx.Response(
                200, json={"category": "alien_invasion", "urgency": "VERY BAD"}
            )
        )

        result = backend.classify("something odd")
        assert result["category"] == "other"
        assert result["urgency"] == "moderate"

    def test_classifier_failure_is_reported_not_guessed(self, no_sleep):
        from manodhvani.providers.remote import RemoteClassifier

        backend = RemoteClassifier(RemoteEndpoint(url="https://llm.example", max_attempts=1))
        backend.client = _client(lambda r: httpx.Response(503), max_attempts=1)

        result = backend.classify("help")
        assert result["category"] == "unclassified"
        assert "error" in result


# --- helpers --------------------------------------------------------------


def _never_called(request):  # pragma: no cover - asserts it is not reached
    raise AssertionError("the remote service should not have been called")


def _client(handler, *, token: str | None = None, max_attempts: int = 3) -> RemoteClient:
    endpoint = RemoteEndpoint(url="https://service.example", token=token, max_attempts=max_attempts)
    client = RemoteClient(endpoint, stage="test")
    client._client = httpx.Client(
        transport=httpx.MockTransport(handler), headers=endpoint.headers()
    )
    return client
