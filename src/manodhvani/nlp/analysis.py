"""Keyword-based urgency scoring.

A deterministic fallback for when Ollama is unreachable, and a sanity check on
what the LLM returns. It is a lexicon lookup, not a classifier: it sees "not
breathing" in a sentence, not what the sentence means.

Terms are matched as substrings, which is what makes this cheap and what makes
it wrong in three specific ways. All three are handled here rather than in the
lexicon, because they are properties of substring matching, not of the terms:

*Scoring.* The original added 3 to the denominator for every matched term
regardless of tier while adding 1, 2 or 3 to the numerator, so the result
depended on how many terms matched rather than how severe they were — five
low-urgency phrases outscored one "cardiac arrest". Scoring is now the most
severe tier matched and nothing else.

*Negation.* "not urgent" contains "urgent"; "no emergency" contains
"emergency". Both scored as high urgency. A match adjacent to a negator is now
ignored. Hindi negates after the verb ("emergency nahi hai"), so the window
looks both ways, with the post-position set limited to the Hindi negators —
English "not" after a term usually belongs to the next clause.

*Specificity.* "noise complaint" (low) contains "complaint" (medium), so the
more specific phrase lost to the vaguer one. A match wholly inside a longer
match is now dropped, whichever tier it came from.

None of this is parsing. It catches the adjacent cases, which are the ones that
turn up in transcripts, and nothing subtler.
"""

from __future__ import annotations

import re

from manodhvani.nlp.keywords import (
    HIGH_URGENCY,
    LOW_URGENCY,
    MEDIUM_URGENCY,
    NEGATORS,
    POST_NEGATORS,
)

HIGH_WEIGHT, MEDIUM_WEIGHT, LOW_WEIGHT = 3, 2, 1

LEVEL_HIGH = "high"
LEVEL_MEDIUM = "medium"
LEVEL_LOW = "low"
LEVEL_NONE = "none"

# How many words either side of a match to search for a negator.
NEGATION_WINDOW = 2

_TIERS = ((LEVEL_HIGH, HIGH_URGENCY), (LEVEL_MEDIUM, MEDIUM_URGENCY), (LEVEL_LOW, LOW_URGENCY))
_WEIGHTS = {LEVEL_HIGH: HIGH_WEIGHT, LEVEL_MEDIUM: MEDIUM_WEIGHT, LEVEL_LOW: LOW_WEIGHT}

_WORD = re.compile(r"[\w']+", re.UNICODE)


def _is_negated(text: str, start: int, end: int) -> bool:
    """True when the match at [start, end) sits next to a negator."""
    before = _WORD.findall(text[:start])[-NEGATION_WINDOW:]
    if any(word in NEGATORS for word in before):
        return True

    after = _WORD.findall(text[end:])[:NEGATION_WINDOW]
    return any(word in POST_NEGATORS for word in after)


def _find_matches(text: str) -> list[tuple[int, int, str, str]]:
    """Every non-negated occurrence, as (start, end, term, tier)."""
    matches: list[tuple[int, int, str, str]] = []
    for tier, terms in _TIERS:
        for term in terms:
            start = text.find(term)
            while start != -1:
                end = start + len(term)
                if not _is_negated(text, start, end):
                    matches.append((start, end, term, tier))
                start = text.find(term, start + 1)
    return matches


def _drop_subsumed(
    matches: list[tuple[int, int, str, str]],
) -> list[tuple[int, int, str, str]]:
    """Remove matches wholly contained in a longer one.

    The longer phrase is the more specific reading of the same span, so it is
    the one that should decide the tier.
    """
    return [
        match
        for match in matches
        if not any(
            other_start <= match[0]
            and match[1] <= other_end
            and (other_end - other_start) > (match[1] - match[0])
            for other_start, other_end, _, _ in matches
        )
    ]


def matched_keywords(text: str) -> dict[str, list[str]]:
    """Which lexicon terms apply, by tier, after negation and specificity."""
    matches = _drop_subsumed(_find_matches(text.lower()))

    result: dict[str, list[str]] = {LEVEL_HIGH: [], LEVEL_MEDIUM: [], LEVEL_LOW: []}
    for _, _, term, tier in matches:
        if term not in result[tier]:
            result[tier].append(term)
    return result


def calculate_urgency(text: str) -> tuple[float, str]:
    """Score a transcript from 0-100 and give it a level.

    The score is the weight of the most severe tier matched, scaled to 100, so
    a single "not breathing" outranks a dozen "noise complaint" matches.
    """
    if not text or not text.strip():
        return 0.0, LEVEL_NONE

    matches = matched_keywords(text)
    for level in (LEVEL_HIGH, LEVEL_MEDIUM, LEVEL_LOW):
        if matches[level]:
            return round(_WEIGHTS[level] / HIGH_WEIGHT * 100, 2), level

    return 0.0, LEVEL_NONE
