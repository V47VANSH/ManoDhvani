"""Parsing and validating what the LLM returns.

A local 4B model wraps JSON in prose, fences it, or drifts off the requested
vocabulary often enough that the extraction and validation here is the part
that decides whether a report is usable. No Ollama server is involved.
"""

from __future__ import annotations

import pytest

from manodhvani.pipeline import classification
from manodhvani.pipeline.classification import (
    CATEGORIES,
    DEFAULT_CATEGORY,
    DEFAULT_URGENCY,
    URGENCIES,
    classify_emergency,
    extract_json,
    preprocess_text,
)

VALID = """{"category": "fire", "urgency": "critical", "summary": "Building alight.",
"details": {"location": "Sector 45A", "caller_name": "Rohit",
"injured_count": "2", "extra": ""}}"""


class TestExtractJson:
    def test_plain_object(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_object_in_a_markdown_fence(self):
        response = 'Here you go:\n```json\n{"category": "fire"}\n```\nHope that helps!'
        assert extract_json(response) == {"category": "fire"}

    def test_object_with_prose_around_it(self):
        assert extract_json('Sure. {"category": "theft"} Let me know.') == {"category": "theft"}

    def test_nested_object(self):
        parsed = extract_json('{"a": {"b": 2}}')
        assert parsed == {"a": {"b": 2}}

    @pytest.mark.parametrize("response", ["", "no json here", "{not json}", "[1, 2, 3]"])
    def test_returns_none_when_there_is_no_object(self, response):
        assert extract_json(response) is None


class TestPreprocessText:
    def test_short_text_is_untouched(self):
        text = "Fire in my building, please help!"
        assert preprocess_text(text) == text

    def test_long_text_is_trimmed(self):
        text = " ".join(["word"] * 500)
        assert len(preprocess_text(text).split()) <= 200

    def test_long_text_keeps_the_emergency_sentences(self):
        filler = " ".join(["padding"] * 300)
        text = f"{filler}. There is a fire on the third floor. {filler}"
        assert "fire" in preprocess_text(text)


class TestClassifyEmergency:
    def test_parses_a_well_formed_response(self, monkeypatch):
        _stub_llm(monkeypatch, VALID)
        result = classify_emergency("Fire in Sector 45A, two people trapped")

        assert result["category"] == "fire"
        assert result["urgency"] == "critical"
        assert result["summary"] == "Building alight."
        assert result["details"]["location"] == "Sector 45A"
        assert "error" not in result

    def test_rejects_a_category_outside_the_vocabulary(self, monkeypatch):
        _stub_llm(monkeypatch, '{"category": "alien_invasion", "urgency": "high"}')
        assert classify_emergency("something odd")["category"] == DEFAULT_CATEGORY

    def test_rejects_an_urgency_outside_the_vocabulary(self, monkeypatch):
        _stub_llm(monkeypatch, '{"category": "fire", "urgency": "VERY BAD"}')
        assert classify_emergency("fire")["urgency"] == DEFAULT_URGENCY

    def test_accepts_details_flattened_onto_the_top_level(self, monkeypatch):
        _stub_llm(
            monkeypatch,
            '{"category": "theft", "urgency": "low", "location": "Model Town"}',
        )
        assert classify_emergency("theft")["details"]["location"] == "Model Town"

    def test_unreachable_ollama_is_reported_not_guessed(self, monkeypatch):
        """A failure must not look like a real classification.

        `unclassified` is not in CATEGORIES precisely so a dispatcher can tell
        the difference between "the model said other" and "no model ran".
        """
        _stub_llm(monkeypatch, exc=ConnectionError("connection refused"))
        result = classify_emergency("help")

        assert result["category"] == "unclassified"
        assert result["category"] not in CATEGORIES
        assert "connection refused" in result["error"]

    def test_unparseable_response_is_reported(self, monkeypatch):
        _stub_llm(monkeypatch, "I'm sorry, I can't help with that.")
        result = classify_emergency("help")

        assert result["category"] == "unclassified"
        assert "no JSON object" in result["error"]

    @pytest.mark.parametrize("text", ["", "   ", "\n"])
    def test_empty_transcript_short_circuits(self, monkeypatch, text):
        _stub_llm(monkeypatch, exc=AssertionError("the LLM should not be called"))
        assert classify_emergency(text)["error"] == "empty transcript"

    def test_result_always_has_the_same_keys(self, monkeypatch):
        _stub_llm(monkeypatch, VALID)
        good = classify_emergency("fire")
        _stub_llm(monkeypatch, exc=ConnectionError("down"))
        bad = classify_emergency("fire")

        assert set(good) <= set(bad) | {"error"}
        assert set(good["details"]) == set(bad["details"])

    def test_returned_urgency_is_always_sortable(self, monkeypatch):
        _stub_llm(monkeypatch, '{"category": "fire", "urgency": "nonsense"}')
        assert classify_emergency("fire")["urgency"] in URGENCIES


def _stub_llm(monkeypatch, response: str | None = None, exc: Exception | None = None):
    """Replace the LangChain chain with something that does not need a server."""

    class Chain:
        def invoke(self, _inputs):
            if exc is not None:
                raise exc
            return response

    monkeypatch.setattr(classification, "_get_chain", Chain)
