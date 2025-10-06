"""API behaviour, with storage and the pipeline stubbed.

`mongomock` stands in for MongoDB so the routing, serialisation and error
handling are covered without a server. The pipeline itself is replaced wholesale
— what is being tested here is the HTTP contract the Next.js dashboard depends
on, not the models.
"""

from __future__ import annotations

import mongomock
import pytest
from fastapi.testclient import TestClient

from manodhvani.storage import repository
from manodhvani.storage.schema import STATUS_ATTENDED, STATUS_PENDING, Report, Segment


@pytest.fixture
def collection(monkeypatch):
    """An in-memory stand-in for the reports collection."""
    client = mongomock.MongoClient()
    coll = client["test_db"]["call_reports"]
    monkeypatch.setattr(repository, "get_collection", lambda: coll)
    monkeypatch.setattr(repository, "ensure_indexes", lambda: None)
    monkeypatch.setattr(repository, "ping", lambda: True)
    monkeypatch.setattr(repository, "fetch_media_b64", lambda _id: None)
    return coll


@pytest.fixture
def client(collection):
    from manodhvani.api.app import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


def _report(call_sid: str, **overrides) -> dict:
    report = Report(call_sid=call_sid, name=call_sid, **overrides)
    return report.to_document()


class TestHealth:
    def test_health_is_always_ok(self, client):
        body = client.get("/health").json()
        assert body["status"] == "healthy"
        assert "version" in body

    def test_ready_reports_dependencies(self, client):
        body = client.get("/health/ready").json()
        assert body["status"] == "ready"
        assert body["checks"]["mongodb"] == "ok"

    def test_ready_is_degraded_when_mongo_is_down(self, client, monkeypatch):
        monkeypatch.setattr(repository, "ping", lambda: False)
        body = client.get("/health/ready").json()

        assert body["status"] == "degraded"
        assert body["checks"]["mongodb"] == "unreachable"


class TestReportListing:
    def test_empty_collection(self, client):
        assert client.get("/api/call-reports").json() == {"reports": []}

    def test_lists_summaries_without_media(self, client, collection):
        collection.insert_one(_report("call-1", urgency="high", category="fire"))
        reports = client.get("/api/call-reports").json()["reports"]

        assert len(reports) == 1
        assert reports[0]["call_sid"] == "call-1"
        assert "media" not in reports[0]
        assert "segments" not in reports[0]

    def test_urgent_matches_the_real_vocabulary(self, client, collection):
        """The old endpoint filtered on the literal string "urgent".

        No classifier output ever equals that, so it always returned nothing.
        """
        collection.insert_many(
            [
                _report("critical-call", urgency="critical"),
                _report("high-call", urgency="high"),
                _report("low-call", urgency="low"),
                _report("legacy-call", urgency="urgent"),
            ]
        )
        sids = {r["call_sid"] for r in client.get("/api/call-reports/urgent").json()["reports"]}
        assert sids == {"critical-call", "high-call"}

    def test_pending_excludes_attended(self, client, collection):
        collection.insert_many(
            [
                _report("open", status=STATUS_PENDING),
                _report("done", status=STATUS_ATTENDED, attended_by="dispatcher-1"),
            ]
        )
        reports = client.get("/api/call-reports/pending").json()["reports"]
        assert [r["call_sid"] for r in reports] == ["open"]

    def test_sorted_puts_pending_and_urgent_first(self, client, collection):
        collection.insert_many(
            [
                _report("attended-critical", urgency="critical", status=STATUS_ATTENDED),
                _report("pending-low", urgency="low"),
                _report("pending-critical", urgency="critical"),
                _report("pending-moderate", urgency="moderate"),
            ]
        )
        order = [r["call_sid"] for r in client.get("/api/call-reports/sorted").json()["reports"]]

        assert order[0] == "pending-critical"
        assert order.index("pending-moderate") < order.index("pending-low")
        assert order[-1] == "attended-critical"

    def test_limit_is_honoured(self, client, collection):
        collection.insert_many([_report(f"call-{i}") for i in range(5)])
        assert len(client.get("/api/call-reports?limit=2").json()["reports"]) == 2

    def test_literal_paths_are_not_captured_as_call_sids(self, client, collection):
        """`/urgent` must reach its own handler, not `/{call_sid}`."""
        collection.insert_one(_report("urgent", urgency="low"))
        body = client.get("/api/call-reports/urgent").json()
        assert "reports" in body


class TestSingleReport:
    def test_full_report_includes_segments(self, client, collection):
        report = Report(call_sid="call-1", name="call-1")
        report.segments = [
            Segment(speaker="SPEAKER_00", start=0.0, end=2.5, transcript="help", emotion="fear")
        ]
        collection.insert_one(report.to_document())

        body = client.get("/api/call-reports/call-1/full").json()
        assert body["segments"][0]["speaker"] == "SPEAKER_00"
        assert body["segments"][0]["emotion"] == "fear"
        assert "media" in body

    def test_full_report_can_skip_media(self, client, collection):
        collection.insert_one(_report("call-1"))
        body = client.get("/api/call-reports/call-1/full?include_media=false").json()
        assert body["media"] == {}

    def test_missing_report_is_404(self, client):
        response = client.get("/api/call-reports/nope/full")
        assert response.status_code == 404
        assert "nope" in response.json()["detail"]

    def test_legacy_document_is_readable(self, client, collection, legacy_report):
        collection.insert_one(dict(legacy_report, _id=None))
        body = client.get(f"/api/call-reports/{legacy_report['call_sid']}/full").json()

        assert body["emotion"] == "Fear"
        assert body["summary"].startswith("Highway collision")
        assert len(body["segments"]) == 2


class TestAttend:
    def test_claiming_a_call_moves_it_out_of_pending(self, client, collection):
        collection.insert_one(_report("call-1"))

        body = client.post("/api/call-reports/call-1/attend?attended_by=dispatcher-7").json()
        assert body["status"] == STATUS_ATTENDED
        assert body["attended_by"] == "dispatcher-7"
        assert client.get("/api/call-reports/pending").json()["reports"] == []

    def test_attending_a_missing_call_is_404(self, client):
        assert client.post("/api/call-reports/nope/attend?attended_by=x").status_code == 404

    def test_attended_by_is_required(self, client, collection):
        collection.insert_one(_report("call-1"))
        assert client.post("/api/call-reports/call-1/attend").status_code == 422


class TestUpload:
    def test_rejects_an_unsupported_extension(self, client):
        response = client.post(
            "/upload-audio", files={"file": ("notes.txt", b"hello", "text/plain")}
        )
        assert response.status_code == 415
        assert ".wav" in response.json()["detail"]

    def test_rejects_an_empty_file(self, client):
        response = client.post("/upload-audio", files={"file": ("call.wav", b"", "audio/wav")})
        assert response.status_code == 422

    def test_rejects_a_file_over_the_limit(self, client, override_settings):
        override_settings(max_upload_bytes=10)
        response = client.post(
            "/upload-audio", files={"file": ("call.wav", b"x" * 5000, "audio/wav")}
        )
        assert response.status_code == 413

    def test_runs_the_pipeline_and_returns_the_report(self, client, monkeypatch, sine_wav_bytes):
        captured = {}

        def fake_pipeline(path, call_sid, from_no=None, **kwargs):
            captured["call_sid"] = call_sid
            report = Report(call_sid=call_sid, name="call.wav", transcript="help me")
            report.category, report.urgency = "fire", "critical"
            return report

        monkeypatch.setattr("manodhvani.api.routes.uploads.analyse_recording", fake_pipeline)

        body = client.post(
            "/upload-audio", files={"file": ("call.wav", sine_wav_bytes, "audio/wav")}
        ).json()

        assert body["transcript"] == "help me"
        assert body["urgency"] == "critical"
        assert captured["call_sid"].startswith("upload-call-")

    def test_undecodable_audio_is_422_not_500(self, client, monkeypatch):
        def fake_pipeline(*args, **kwargs):
            raise ValueError("Could not decode audio file: call.wav")

        monkeypatch.setattr("manodhvani.api.routes.uploads.analyse_recording", fake_pipeline)
        response = client.post(
            "/upload-audio", files={"file": ("call.wav", b"not audio", "audio/wav")}
        )
        assert response.status_code == 422

    def test_pipeline_failure_is_500(self, client, monkeypatch, sine_wav_bytes):
        def fake_pipeline(*args, **kwargs):
            raise RuntimeError("CUDA out of memory")

        monkeypatch.setattr("manodhvani.api.routes.uploads.analyse_recording", fake_pipeline)
        response = client.post(
            "/upload-audio", files={"file": ("call.wav", sine_wav_bytes, "audio/wav")}
        )
        assert response.status_code == 500
        assert "CUDA out of memory" in response.json()["detail"]


class TestLiveCalls:
    def test_no_calls_initially(self, client):
        from manodhvani.api import live_state

        live_state.reset()
        assert client.get("/api/live-calls").json() == {"calls": []}

    def test_missing_live_call_is_404(self, client):
        assert client.get("/api/live-calls/nope").status_code == 404

    def test_active_call_is_listed(self, client):
        from manodhvani.api import live_state

        live_state.reset()
        live_state.start_call("CA123", from_number="+15550100")
        try:
            calls = client.get("/api/live-calls").json()["calls"]
            assert calls[0]["call_sid"] == "CA123"
            # datetimes must already be strings by the time they reach JSON
            assert isinstance(calls[0]["start_time"], str)
        finally:
            live_state.reset()


class TestTelephony:
    def test_webhook_refuses_without_a_public_url(self, client, override_settings):
        """Answering with TwiML pointing at localhost connects a silent call."""
        override_settings(public_base_url=None)
        response = client.post("/webhook/voice", data={"CallSid": "CA1", "From": "+1"})

        assert response.status_code == 503
        assert "PUBLIC_BASE_URL" in response.json()["detail"]

    def test_webhook_requires_a_call_sid(self, client):
        assert client.post("/webhook/voice", data={"From": "+1"}).status_code == 400

    def test_webhook_returns_twiml_with_the_stream_url(self, client, override_settings):
        from manodhvani.api import live_state

        override_settings(public_base_url="https://example.ngrok.app")
        live_state.reset()
        try:
            response = client.post("/webhook/voice", data={"CallSid": "CA9", "From": "+15550100"})

            assert response.status_code == 200
            assert response.headers["content-type"].startswith("application/xml")
            assert "wss://example.ngrok.app/websocket/call/CA9" in response.text
            # <Start> forks the audio; <Connect> would end the call with the socket.
            assert "<Start>" in response.text
            assert "<Pause" in response.text
        finally:
            live_state.reset()


class TestCors:
    def test_configured_origin_is_allowed(self, client):
        response = client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
