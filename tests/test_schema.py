"""The report shape, and reading documents written by older versions."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from manodhvani.storage.schema import (
    STATUS_PENDING,
    Report,
    Segment,
    normalise_report,
    urgency_rank,
    utcnow,
)


def test_report_defaults_are_not_shared():
    """Mutable defaults must be per-instance.

    The bug this guards against is the one that made every diarized segment
    report every other segment's emotions: one list, shared by reference.
    """
    first, second = Report(call_sid="a", name="a"), Report(call_sid="b", name="b")
    first.segments.append(Segment(speaker="SPEAKER_00", start=0, end=1))
    first.warnings.append("boom")

    assert second.segments == []
    assert second.warnings == []


def test_report_starts_pending_and_unattended():
    report = Report(call_sid="a", name="a")
    assert report.status == STATUS_PENDING
    assert report.attended_by is None
    assert report.emotion == "unknown"


@pytest.mark.parametrize(
    ("urgency", "expected"),
    [("critical", True), ("high", True), ("moderate", False), ("low", False)],
)
def test_is_urgent(urgency, expected):
    assert Report(call_sid="a", name="a", urgency=urgency).is_urgent is expected


def test_urgency_rank_orders_most_severe_first():
    ranks = [urgency_rank(u) for u in ("critical", "high", "moderate", "low", "non_emergency")]
    assert ranks == sorted(ranks)


def test_urgency_rank_sorts_unknown_values_last():
    assert urgency_rank("banana") > urgency_rank("non_emergency")


def test_utcnow_is_timezone_aware():
    now = utcnow()
    assert now.tzinfo is not None
    assert now.utcoffset() == timezone.utc.utcoffset(datetime.now())


class TestNormaliseLegacyReports:
    def test_renames_old_keys(self, legacy_report):
        doc = normalise_report(legacy_report)

        assert doc["emotion"] == "Fear"
        assert doc["emotion_confidence"] == 0.81
        assert doc["summary"] == "Highway collision with an unresponsive victim."
        assert "Major emotion" not in doc
        assert "summery" not in doc

    def test_drops_the_mongo_id(self, legacy_report):
        assert "_id" not in normalise_report(legacy_report)

    def test_converts_audio_data_to_segments(self, legacy_report):
        segments = normalise_report(legacy_report)["segments"]

        assert [s["speaker"] for s in segments] == ["SPEAKER_00", "SPEAKER_01"]
        assert segments[0]["transcript"] == "there has been an accident"

    def test_takes_only_the_last_emotion_of_an_accumulated_list(self, legacy_report):
        """The old writer appended to one list across the whole call.

        Every entry but the last therefore belongs to an earlier segment, so
        only the last is this segment's own prediction.
        """
        segments = normalise_report(legacy_report)["segments"]

        assert segments[1]["emotion"] == "sad"
        assert segments[1]["confidence"] == 0.4

    def test_fills_in_fields_the_old_schema_lacked(self, legacy_report):
        doc = normalise_report(legacy_report)

        assert doc["warnings"] == []
        assert doc["details"] == {}

    def test_does_not_mutate_its_argument(self, legacy_report):
        normalise_report(legacy_report)
        assert "Major emotion" in legacy_report

    def test_handles_a_current_document_unchanged(self):
        report = Report(call_sid="x", name="x", emotion="fear", summary="s")
        doc = normalise_report(report.to_document())

        assert doc["emotion"] == "fear"
        assert doc["summary"] == "s"

    @pytest.mark.parametrize("audio_data", [None, [], "nonsense", [None], [{}]])
    def test_survives_malformed_audio_data(self, audio_data):
        doc = normalise_report({"call_sid": "x", "audio_data": audio_data})
        assert doc["segments"] == []
