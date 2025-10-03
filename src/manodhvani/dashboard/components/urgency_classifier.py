"""
components/urgency_classifier.py
────────────────────────────────
A single helper that feeds **full call context** to an Ollama LLM
(e.g. llama2:7b) and extracts three values:

    • category        (fire, accident, theft, …)
    • urgency_level   (critical, high, moderate, low, non_emergency)
    • confidence (%)  model-reported certainty 0-100

The call-context you must pass in is a dictionary:

{
    "full_transcript": str,
    "speaker_segments": [
        { "speaker": str, "start": float, "end": float,
          "text": str, "emotion": str, "confidence": float }
    ],
    "background": [
        { "label": str, "confidence": float }
    ]
}

Dependencies  (add to requirements.txt if missing)
──────────────────────────────────────────────────
langchain-core
langchain-ollama   (pip install langchain-ollama)
ollama             (the local server must be running)
"""

from __future__ import annotations

import json
import logging
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

from manodhvani.config import settings

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
#  Prompt template
# ──────────────────────────────────────────────────────────────
_PROMPT_TMPL = """
You are an intelligent emergency-call analyzer.

You receive a JSON object that contains:
• "full_transcript"  - entire call transcript
• "speaker_segments" - list of {{speaker,start,end,text,emotion,confidence}}
• "background"       - list of {{label,confidence}}

Analyse all these signals and return ONLY valid JSON (no markdown):

{{
  "category": "<fire | burglary | domestic_violence | cyber_fraud | medical_emergency | accident | theft | street_violence | kidnap | other>",
  "urgency_level": "<critical | high | moderate | low | non_emergency>",
  "confidence": <0-100 float>
}}

---------------
CALL CONTEXT:
```json
{context}
```
"""

_chain = None


def _get_chain():
    """Build the prompt/model chain on first use.

    Model name and host come from OLLAMA_MODEL / OLLAMA_HOST (see .env.example).
    """
    global _chain
    if _chain is None:
        _chain = ChatPromptTemplate.from_template(_PROMPT_TMPL.strip()) | OllamaLLM(
            model=settings.ollama_model,
            base_url=settings.ollama_host,
            temperature=0.1,
            num_predict=300,
            num_ctx=4096,
        )
    return _chain


# ──────────────────────────────────────────────────────────────
#  Public helper
# ──────────────────────────────────────────────────────────────
def classify_urgency(context_dict: dict) -> tuple[str, str, float]:
    """
    Parameters
    ----------
    context_dict : dict
        {
            "full_transcript": str,
            "speaker_segments": [...],
            "background": [...]
        }

    Returns
    -------
    category        : str   e.g. "fire"
    urgency_level   : str   e.g. "critical"
    confidence      : float 0-100 (clamped)
    """
    # 1) Call LLM. An unreachable Ollama is reported as a neutral default
    # rather than crashing the dashboard mid-analysis.
    try:
        raw = (
            _get_chain()
            .invoke({"context": json.dumps(context_dict, ensure_ascii=False, default=str)})
            .strip()
        )
    except Exception:
        logger.exception("Ollama request failed")
        return "other", "moderate", 0.0

    # 2) Extract JSON subsequence
    json_str = None
    if raw.startswith("{"):
        json_str = raw
    else:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            json_str = m.group()

    if not json_str:
        # fallback
        return "other", "moderate", 50.0

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        return "other", "moderate", 50.0

    # 3) Normalise / validate
    cat = str(data.get("category", "other")).lower().strip()
    lvl = str(data.get("urgency_level", "moderate")).lower().strip()
    conf = float(data.get("confidence", 50.0))

    valid_cat = {
        "fire",
        "burglary",
        "domestic_violence",
        "cyber_fraud",
        "medical_emergency",
        "accident",
        "theft",
        "street_violence",
        "other",
    }
    valid_lvl = {"critical", "high", "moderate", "low", "non_emergency"}

    if cat not in valid_cat:
        cat = "other"
    if lvl not in valid_lvl:
        lvl = "moderate"
    conf = max(0.0, min(conf, 100.0))  # clamp 0-100

    return cat, lvl, conf


# ──────────────────────────────────────────────────────────────
#  Quick CLI test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo_context = {
        "full_transcript": "Emergency. Don't open the door. I have an emergency. There is an intruder in my house and you need to come right now. Your address?",
        "speaker_segments": [
            {
                "speaker": "SPEAKER_00",
                "start": 0.5,
                "end": 1.1,
                "text": "emergency",
                "emotion": "Sad",
                "confidence": 0.24,
            },
            {
                "speaker": "SPEAKER_01",
                "start": 1.6,
                "end": 6.1,
                "text": "Don't open the door. I have an emergency. There is an intruder in my house and you need to come right now.",
                "emotion": "Fear",
                "confidence": 0.35,
            },
            {
                "speaker": "SPEAKER_00",
                "start": 6.1,
                "end": 6.5,
                "text": "your address",
                "emotion": "Neutral",
                "confidence": 0.19,
            },
        ],
        "background": [],
    }
    print("Testing urgency classification …")
    print(classify_urgency(demo_context))
