"""Ask a local LLM for the incident category, urgency and a one-line summary.

Gemma 3 via Ollama, prompted for strict JSON. Small local models wrap JSON in
prose or markdown fences often enough that the response goes through a few
extraction attempts before being given up on, and every field is validated
against a closed vocabulary afterwards — an urgency the dashboard cannot sort
on is worse than a default.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

from manodhvani.config import settings

logger = logging.getLogger(__name__)

CATEGORIES = (
    "fire",
    "domestic_violence",
    "cyber_fraud",
    "medical_emergency",
    "accident",
    "theft",
    "street_violence",
    "other",
)

# Ordered most severe first; the dashboard sorts on this.
URGENCIES = ("critical", "high", "moderate", "low", "non_emergency")

DEFAULT_CATEGORY = "other"
DEFAULT_URGENCY = "moderate"

# Long calls are trimmed to keep the prompt inside num_ctx.
MAX_PROMPT_WORDS = 200

EMERGENCY_KEYWORDS = frozenset(
    {
        "aag",
        "fire",
        "jal",
        "dhuan",
        "smoke",
        "maar",
        "peet",
        "violence",
        "abuse",
        "domestic",
        "accident",
        "crash",
        "gadi",
        "takkar",
        "pain",
        "dard",
        "medical",
        "hospital",
        "doctor",
        "fraud",
        "scam",
        "paisa",
        "money",
        "cyber",
    }
)

TEMPLATE = """You are an intelligent emergency-call analyzer.

You will receive a message in Hindi, Punjabi, English, or a mix of them. Extract structured information and return ONLY valid JSON in this exact format:

{{
  "category": "<fire | domestic_violence | cyber_fraud | medical_emergency | accident | theft | street_violence | other>",
  "urgency": "<critical | high | moderate | low | non_emergency>",
  "summary": "<a single-line summary of the emergency, <= 120 characters>",
  "details": {{
    "location": "<any place, address, area, landmark, or city mentioned - else empty string>",
    "caller_name": "<name of caller or victim, if available - else empty string>",
    "injured_count": "<number of injured or affected people if stated - else empty string>",
    "extra": "<any other useful fact in <=100 characters - else empty string>"
  }}
}}

IMPORTANT:
- Return ONLY the JSON object, no other text
- Use empty strings "" for missing information, not null
- Do not add explanations or comments

Text to analyze: {text}"""

_chain = None


def _get_chain():
    """Build the prompt/model chain once.

    OllamaLLM does not open a connection until it is invoked, so this is cheap,
    but it does read settings — deferring it keeps importing this module free of
    configuration errors.
    """
    global _chain
    if _chain is None:
        _chain = ChatPromptTemplate.from_template(TEMPLATE) | OllamaLLM(
            model=settings.ollama_model,
            base_url=settings.ollama_host,
            temperature=0.1,  # near-deterministic; this is extraction, not writing
            num_predict=500,
            num_ctx=4096,
        )
    return _chain


def preprocess_text(text: str, max_words: int = MAX_PROMPT_WORDS) -> str:
    """Trim a long transcript to the sentences most likely to carry the incident."""
    words = text.split()
    if len(words) <= max_words:
        return text

    relevant = [
        sentence.strip()
        for sentence in text.split(".")
        if any(keyword in sentence.lower() for keyword in EMERGENCY_KEYWORDS)
    ]
    return ". ".join(relevant[:3]) if relevant else " ".join(words[:max_words])


def extract_json(response: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of an LLM response, or None."""
    candidates = [response]

    # A fenced or prose-wrapped object: take the outermost braces.
    first, last = response.find("{"), response.rfind("}")
    if first != -1 and last > first:
        candidates.append(response[first : last + 1])

    # Failing that, the first brace-balanced run one level deep.
    match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", response, re.DOTALL)
    if match:
        candidates.append(match.group())

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _clean(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def normalise(parsed: dict[str, Any]) -> dict[str, Any]:
    """Coerce a parsed response into the report's fields.

    Public because every classification backend shares it — a remote model is
    no more trustworthy about the category vocabulary than a local one, so the
    same validation runs whichever produced the JSON.
    """
    category = _clean(parsed.get("category")).lower()
    urgency = _clean(parsed.get("urgency")).lower()

    if category not in CATEGORIES:
        logger.warning("LLM returned unknown category %r; using %r", category, DEFAULT_CATEGORY)
        category = DEFAULT_CATEGORY
    if urgency not in URGENCIES:
        logger.warning("LLM returned unknown urgency %r; using %r", urgency, DEFAULT_URGENCY)
        urgency = DEFAULT_URGENCY

    details = parsed.get("details")
    if not isinstance(details, dict):
        # Some responses flatten the details onto the top level.
        details = parsed

    return {
        "category": category,
        "urgency": urgency,
        "summary": _clean(parsed.get("summary")),
        "details": {
            "location": _clean(details.get("location")),
            "caller_name": _clean(details.get("caller_name")),
            "injured_count": _clean(details.get("injured_count")),
            "extra": _clean(details.get("extra")),
        },
    }


def fallback(reason: str) -> dict[str, Any]:
    """What to store when the LLM is unreachable or unparseable.

    Shared with the remote backends for the same reason as normalise().

    Category is "unclassified" rather than a guess: a report that silently
    claims to be `other`/`moderate` is indistinguishable from one the model
    actually looked at, and this is a triage queue.
    """
    return {
        "category": "unclassified",
        "urgency": DEFAULT_URGENCY,
        "summary": "",
        "details": {"location": "", "caller_name": "", "injured_count": "", "extra": ""},
        "error": reason,
    }


def classify_emergency(text: str) -> dict[str, Any]:
    """Classify a transcript into category, urgency, summary and details.

    Never raises: a classification failure degrades the report rather than
    losing the call, and the reason is recorded under ``error``.
    """
    if not text or not text.strip():
        return fallback("empty transcript")

    try:
        response = _get_chain().invoke({"text": preprocess_text(text)}).strip()
    except Exception as exc:
        logger.exception("Ollama request failed")
        return fallback(f"{type(exc).__name__}: {exc}")

    parsed = extract_json(response)
    if parsed is None:
        logger.error("No JSON object in LLM response: %r", response[:300])
        return fallback("no JSON object in LLM response")

    return normalise(parsed)
