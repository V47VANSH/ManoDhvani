"""
emergency_classifier.py
───────────────────────
LLM‑based emergency‑call parser that fuses:
  • transcript text (Hindi / Punjabi / English mix)
  • speaker‑wise emotion segments      – from PyAnnote + emotion model
  • background audio events            – from YAMNet

Returns a strict JSON object with category, urgency, summary, and details.

Dependencies:
  pip install langchain-core langchain-ollama ollama python-dotenv
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
from ollama import Client
import json
import re
from typing import List, Dict, Any

# Initialize Ollama client for direct API calls
ollama = Client()

# ────────────────────────────────────────────────────────────────────────────
# LLM PROMPT
# ────────────────────────────────────────────────────────────────────────────

template = """You are an intelligent emergency-call analyzer.

You will receive a message in Hindi, Punjabi, English, or a mix of them. Extract structured information and return ONLY valid JSON in this exact format:

{{
  "category": "<fire | domestic_violence | cyber_fraud | medical_emergency | accident | theft | street_violence | other>",
  "urgency": "<critical | high | moderate | low | non_emergency>",
  "summary": "<a single-line summary of the emergency, ≤ 120 characters>",
  "details": {{
    "location": "<any place, address, area, landmark, or city mentioned – else empty string>",
    "caller_name": "<name of caller or victim, if available – else empty string>",
    "injured_count": "<number of injured or affected people if stated – else empty string>",
    "extra": "<any other useful fact in ≤100 characters – else empty string>"
  }}
}}

IMPORTANT: 
- Return ONLY the JSON object, no other text
- Use empty strings "" for missing information, not null
- Do not add explanations or comments

Text to analyze: {{text}}"""


prompt = ChatPromptTemplate.from_template(template)

# ────────────────────────────────────────────────────────────────────────────
# LLM SETUP
# ────────────────────────────────────────────────────────────────────────────

model = OllamaLLM(
    model="gemma3:4b",
    temperature=0.1,
    num_predict=600,
    num_ctx=4096,
)
chain = prompt | model

# ────────────────────────────────────────────────────────────────────────────
# TEXT PRE‑PROCESSOR  (kept from earlier for very long calls)
# ────────────────────────────────────────────────────────────────────────────

EMERGENCY_KEYWORDS = {
    'aag', 'fire', 'jal', 'dhuan', 'smoke',
    'maar', 'peet', 'violence', 'abuse', 'domestic',
    'accident', 'crash', 'gadi', 'takkar',
    'pain', 'dard', 'medical', 'hospital', 'doctor',
    'fraud', 'scam', 'paisa', 'money', 'cyber'
}

def preprocess_transcript(text: str, max_tokens: int = 200) -> str:
    """Trim very long transcripts to keep the most relevant parts."""
    words = text.lower().split()
    if len(words) <= max_tokens:
        return text

    sentences = text.split('.')
    relevant = [
        s.strip() for s in sentences
        if any(k in s.lower() for k in EMERGENCY_KEYWORDS)
    ]
    return '. '.join(relevant[:3]) if relevant else ' '.join(words[:max_tokens])

# ────────────────────────────────────────────────────────────────────────────
# CLASSIFIER
# ────────────────────────────────────────────────────────────────────────────

EMERGENCY_PRIORITIES = {
    "Critical": 5,
    "High": 4,
    "Medium": 3,
    "Low": 2,
    "Non-emergency": 1
}

# Background event severity mapping
BACKGROUND_SEVERITY = {
    "Gunshot, gunfire": "Critical",
    "Explosion": "Critical",
    "Screaming": "High",
    "Glass shatter": "High",
    "Siren": "High",
    "Fire alarm": "High",
    "Emergency vehicle": "High",
    "Police car (siren)": "High",
    "Crying, sobbing": "Medium",
    "Yell": "Medium",
    "Alarm": "Medium",
    "Whistle": "Low",
    "Buzzer": "Low",
    "Burst, pop": "Low",
    "Bang": "Low"
}

EMERGENCY_CONTEXT = """You are an emergency call analyzer AI that processes multi-speaker conversations, emotional states, and background sounds.

Based on:
1. Speaker transcripts and their emotional states
2. Background emergency sounds
3. Call urgency indicators

Provide a strict JSON response with these fields:
{
    "category": "<REQUIRED: fire|medical|accident|crime|domestic_violence|other>",
    "urgency": "<REQUIRED: Critical|High|Medium|Low|Non-emergency>",
    "summary": "<REQUIRED: Brief situation overview in 1-2 sentences>",
    "details": "<REQUIRED: Key points including location, people involved, and critical background events>"
}

Urgency Levels:
- Critical: Immediate life threat, weapons, severe injuries
- High: Potential danger, serious injuries, escalating situation
- Medium: Stable but serious, minor injuries, property damage
- Low: No immediate danger, minor issues
- Non-emergency: Information requests, past events

Keep responses focused, factual, and prioritize life-saving details."""

def analyze_background_events(events: List[str]) -> Dict[str, Any]:
    """Analyzes detected background events for severity"""
    if not events:
        return {"severity": "Low", "critical_events": []}
    
    highest_severity = "Low"
    critical_events = []
    
    for event in events:
        event_type = event.split(" detected at")[0]
        if event_type in BACKGROUND_SEVERITY:
            severity = BACKGROUND_SEVERITY[event_type]
            if EMERGENCY_PRIORITIES[severity] > EMERGENCY_PRIORITIES[highest_severity]:
                highest_severity = severity
            critical_events.append(event)
    
    return {
        "severity": highest_severity,
        "critical_events": critical_events
    }

def analyze_emotional_severity(emotions_data: List[Dict]) -> str:
    """Analyzes emotional data for urgency indicators"""
    high_stress_emotions = {"Fear", "Distress", "Angry"}
    max_stress_level = 0
    
    for emotion_dict in emotions_data:
        for emotion, confidence in emotion_dict.items():
            if emotion in high_stress_emotions and confidence > max_stress_level:
                max_stress_level = confidence
    
    if max_stress_level > 0.8:
        return "Critical"
    elif max_stress_level > 0.6:
        return "High"
    elif max_stress_level > 0.4:
        return "Medium"
    return "Low"

def construct_analysis_prompt(audio_data: List[Dict], events: List[str]) -> str:
    """Constructs detailed analysis prompt from all data sources"""
    
    background_analysis = analyze_background_events(events)
    
    prompt = "Emergency Call Analysis Request:\n\n"
    
    # Add speaker conversation data with timeline
    prompt += "CONVERSATION TIMELINE:\n"
    for segment in audio_data:
        for speaker, data in segment.items():
            transcript, emotions = data
            emotional_severity = analyze_emotional_severity(emotions)
            
            prompt += f"\nSpeaker {speaker}:\n"
            prompt += f"- Statement: {transcript}\n"
            prompt += f"- Emotional State: {emotions}\n"
            prompt += f"- Stress Level: {emotional_severity}\n"
    
    # Add background event analysis
    prompt += "\nBACKGROUND EVENTS:\n"
    prompt += f"- Severity Level: {background_analysis['severity']}\n"
    if background_analysis['critical_events']:
        prompt += "- Critical Events Detected:\n"
        for event in background_analysis['critical_events']:
            prompt += f"  * {event}\n"
    
    prompt += "\nProvide comprehensive emergency analysis in the specified JSON format."
    
    return prompt

def classify_emergency(audio_data: List[Dict], events: List[str] = None) -> Dict[str, Any]:
    """
    Classifies emergency based on audio data and background events
    
    Args:
        audio_data: List of dicts with speaker transcripts and emotions
        events: List of detected background emergency sounds
    
    Returns:
        dict: Contains category, urgency, summary, and details
    """
    try:
        prompt = construct_analysis_prompt(audio_data, events or [])
        
        response = ollama.generate(
            model='gemma3:4b',
            prompt=EMERGENCY_CONTEXT + "\n" + prompt,
            format='json'
        )
        
        result = json.loads(response.text)
        
        # Validate required fields
        required_fields = ['category', 'urgency', 'summary', 'details']
        for field in required_fields:
            if field not in result:
                raise ValueError(f"Missing required field: {field}")
        
        # Validate urgency level
        valid_urgencies = ['Critical', 'High', 'Medium', 'Low', 'Non-emergency']
        if result['urgency'] not in valid_urgencies:
            raise ValueError(f"Invalid urgency level: {result['urgency']}")
        
        return result
        
    except Exception as e:
        return {
            "category": "unknown",
            "urgency": "Medium",
            "summary": f"Error analyzing emergency: {str(e)}",
            "details": "Analysis system failure - manual review required"
        }

# Add comprehensive test cases
def run_tests():
    """Run test cases for emergency classification"""
    
    test_cases = [
        {
            "name": "Medical Emergency - Critical",
            "audio_data": [
                {
                    "SPEAKER_00": [
                        "Help! My father is having a heart attack! He's not breathing!", 
                        [{"Fear": 0.9}, {"Distress": 0.95}]
                    ]
                }
            ],
            "events": ["Crying, sobbing detected at 0:02"],
            "expected_category": "medical",
            "expected_urgency": "Critical"
        },
        {
            "name": "Domestic Violence - High",
            "audio_data": [
                {
                    "SPEAKER_00": [
                        "Please help, my husband is threatening me with a knife!", 
                        [{"Fear": 0.85}, {"Distress": 0.9}]
                    ]
                }
            ],
            "events": ["Glass shatter detected at 0:03", "Screaming detected at 0:05"],
            "expected_category": "domestic_violence",
            "expected_urgency": "High"
        },
        {
            "name": "Minor Accident - Medium",
            "audio_data": [
                {
                    "SPEAKER_00": [
                        "There's been a small car accident. No one is hurt but we need police.", 
                        [{"Neutral": 0.7}, {"Concern": 0.3}]
                    ]
                }
            ],
            "events": [],
            "expected_category": "accident",
            "expected_urgency": "Medium"
        },
        {
            "name": "Non-emergency Report",
            "audio_data": [
                {
                    "SPEAKER_00": [
                        "I want to report a stolen bicycle from yesterday.", 
                        [{"Neutral": 0.8}, {"Sad": 0.2}]
                    ]
                }
            ],
            "events": [],
            "expected_category": "other",
            "expected_urgency": "Low"
        }
    ]

    print("\nRunning Emergency Classification Tests\n" + "="*40)
    
    for test in test_cases:
        print(f"\nTest: {test['name']}")
        result = classify_emergency(test['audio_data'], test['events'])
        
        # Check category and urgency
        category_match = result['category'].lower() == test['expected_category']
        urgency_match = result['urgency'] == test['expected_urgency']
        
        print(f"Category Match: {'✓' if category_match else '✗'}")
        print(f"Urgency Match: {'✓' if urgency_match else '✗'}")
        print(f"Summary: {result['summary']}")
        print(f"Details: {result['details'][:100]}...")

if __name__ == "__main__":
    run_tests()

# ────────────────────────────────────────────────────────────────────────────
# TODO: integrate with your real pipelines
# ────────────────────────────────────────────────────────────────────────────
# • run_diarization()  → convert its output + your emotion classifier
# • detect_emergency_audio() → audio_events list
# • Then feed both into classify_emergency()