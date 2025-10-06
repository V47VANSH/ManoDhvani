"""The keyword lexicon and the non-LLM urgency heuristic."""

from __future__ import annotations

import pytest

from manodhvani.nlp.analysis import (
    LEVEL_HIGH,
    LEVEL_LOW,
    LEVEL_MEDIUM,
    LEVEL_NONE,
    calculate_urgency,
    matched_keywords,
)
from manodhvani.nlp.keywords import HIGH_URGENCY, LOW_URGENCY, MEDIUM_URGENCY


class TestLexicon:
    def test_tiers_are_disjoint(self):
        """A term cannot mean two severities at once."""
        assert not HIGH_URGENCY & MEDIUM_URGENCY
        assert not MEDIUM_URGENCY & LOW_URGENCY
        assert not HIGH_URGENCY & LOW_URGENCY

    def test_tiers_are_populated(self):
        assert len(HIGH_URGENCY) > 50
        assert len(MEDIUM_URGENCY) > 50
        assert len(LOW_URGENCY) > 50

    def test_every_term_is_lower_case(self):
        for term in HIGH_URGENCY | MEDIUM_URGENCY | LOW_URGENCY:
            assert term == term.lower(), term

    def test_no_empty_terms(self):
        assert all(term.strip() for term in HIGH_URGENCY | MEDIUM_URGENCY | LOW_URGENCY)

    def test_both_languages_are_present(self):
        assert "not breathing" in HIGH_URGENCY
        assert "आग" in HIGH_URGENCY


class TestCalculateUrgency:
    @pytest.mark.parametrize("text", ["", "   "])
    def test_empty_text_scores_zero(self, text):
        assert calculate_urgency(text) == (0.0, LEVEL_NONE)

    def test_text_with_no_keywords_scores_zero(self):
        score, level = calculate_urgency("the weather is quite pleasant today")
        assert (score, level) == (0.0, LEVEL_NONE)

    def test_high_urgency_term_scores_full(self):
        score, level = calculate_urgency("he is not breathing, send an ambulance")
        assert level == LEVEL_HIGH
        assert score == 100.0

    def test_hindi_term_is_recognised(self):
        _, level = calculate_urgency("घर में आग लगी है")
        assert level == LEVEL_HIGH

    def test_medium_term_scores_below_high(self):
        medium, _ = calculate_urgency("he has a fever")
        high, _ = calculate_urgency("he is not breathing")
        assert 0 < medium < high

    def test_low_term_scores_lowest(self):
        low, level = calculate_urgency("just a noise complaint about a dog barking")
        assert level == LEVEL_LOW
        assert 0 < low < 100

    def test_one_high_term_outranks_many_low_terms(self):
        """The old scoring made a pile of low-tier matches look severe.

        It added 3 to the denominator per match whatever the tier, so the ratio
        depended on how many words matched rather than how bad they were.
        """
        many_low = "noise complaint, stray animal, garbage collection, dog barking, dust"
        one_high = "cardiac arrest"

        assert calculate_urgency(one_high)[0] > calculate_urgency(many_low)[0]

    def test_matching_is_case_insensitive(self):
        assert calculate_urgency("NOT BREATHING")[1] == LEVEL_HIGH

    def test_score_is_bounded(self):
        text = " ".join(list(HIGH_URGENCY)[:20])
        score, _ = calculate_urgency(text)
        assert 0.0 <= score <= 100.0

    def test_mixed_tiers_report_the_most_severe(self):
        _, level = calculate_urgency("he has a fever and he is not breathing")
        assert level == LEVEL_HIGH


class TestNegation:
    """Terms match as substrings, so negations have to be handled explicitly."""

    @pytest.mark.parametrize(
        "text",
        [
            "this is not urgent",
            "there is no emergency",
            "we are not in danger",
        ],
    )
    def test_negated_high_term_does_not_score_high(self, text):
        _, level = calculate_urgency(text)
        assert level != LEVEL_HIGH, text

    def test_negation_only_reaches_back_a_couple_of_words(self):
        """A negator earlier in the sentence must not cancel a later term."""
        _, level = calculate_urgency("I am not sure what happened but he is not breathing")
        assert level == LEVEL_HIGH

    def test_hindi_negation_is_recognised(self):
        _, level = calculate_urgency("koi emergency nahi hai")
        assert level != LEVEL_HIGH

    def test_a_plain_term_still_matches(self):
        _, level = calculate_urgency("this is urgent")
        assert level == LEVEL_HIGH

    def test_second_unnegated_occurrence_still_counts(self):
        """One negated mention must not mask a real one later on."""
        _, level = calculate_urgency("not urgent at first, but now it is urgent")
        assert level == LEVEL_HIGH


class TestMatchedKeywords:
    def test_reports_every_tier(self):
        matches = matched_keywords("there is a fire and he has a fever")
        assert "fire" in matches[LEVEL_HIGH]
        assert "fever" in matches[LEVEL_MEDIUM]

    def test_empty_when_nothing_matches(self):
        matches = matched_keywords("hello there")
        assert all(not terms for terms in matches.values())
