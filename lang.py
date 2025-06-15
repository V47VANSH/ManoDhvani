# from __future__ import annotations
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

EMERGENCY_CONTEXT = """You are an advanced emergency call analysis AI specializing in multi-modal emergency assessment. Analyze the provided emergency call data using multiple information streams:

AVAILABLE DATA STREAMS:
1. Speaker Diarization: Identifies different speakers and their turn-taking patterns
2. Speech Transcription: What each speaker said
3. Emotional Analysis: Emotional states of speakers with confidence scores
4. Background Sound Detection: Emergency-relevant sounds in the environment
5. Temporal Progression: How the situation evolves over time

ANALYSIS CRITERIA:

1. SPEAKER DYNAMICS:
- Number of speakers involved
- Speech patterns (overlapping, interruptions)
- Speaker roles (caller, victim, witness)
- Communication clarity and coherence

2. EMOTIONAL INDICATORS:
- Dominant emotions per speaker
- Emotional intensity and variations
- Group emotional dynamics
- Stress level indicators

3. BACKGROUND CONTEXT:
- Emergency-related sounds
- Environmental hazards
- Situational indicators
- Ambient noise significance

4. URGENCY FACTORS:
Critical (Immediate Response Required):
- Life-threatening situations
- Detected gunshots/explosions
- Multiple speakers in distress
- Severe emotional distress + dangerous background sounds

High (Rapid Response Needed):
- Potential for escalation
- Emergency vehicle sounds
- Screaming/glass breaking
- Intense fear/panic emotions

Medium (Timely Response Required):
- Stable but serious situation
- Moderate emotional distress
- Concerning background events
- Clear risk factors present

Low (Standard Response):
- Non-immediate threat
- Calm emotional states
- Minor concerns
- Stable situation

Non-emergency:
- Information requests
- Past events
- No risk indicators
- Neutral emotional states

OUTPUT FORMAT:
{
    "category": "Primary emergency type",
    "subcategory": "Specific incident classification",
    "urgency": "Critical/High/Medium/Low/Non-emergency",
    "risk_assessment": {
        "threat_level": "Severity assessment",
        "immediate_dangers": ["List of immediate threats"],
        "potential_risks": ["List of potential escalation factors"]
    },
    "speaker_analysis": {
        "num_speakers": "Number of distinct speakers",
        "primary_caller": {
            "emotional_state": "Dominant emotion",
            "stress_level": "High/Medium/Low",
            "credibility": "Assessment of information reliability"
        },
        "other_speakers": [
            {
                "role": "Identified role",
                "emotional_state": "Dominant emotion",
                "stress_level": "High/Medium/Low"
            }
        ]
    },
    "background_context": {
        "emergency_sounds": ["Detected emergency sounds"],
        "environmental_factors": ["Relevant background conditions"],
        "severity_indicators": ["Critical background events"]
    },
    "summary": "Concise situation overview",
    "recommended_response": {
        "primary_services": ["Required emergency services"],
        "additional_support": ["Secondary response needs"],
        "special_instructions": ["Critical response notes"]
    }
}

MAINTAIN STRICT OBJECTIVITY AND PRIORITIZE LIFE-SAVING INFORMATION.
"""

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
    Classifies emergency based on all available data streams
    
    Args:
        audio_data: List of dicts containing speaker segments with transcripts and emotions
        events: List of detected background emergency events
    
    Returns:
        dict: Comprehensive emergency analysis
    """
    
    try:
        prompt = construct_analysis_prompt(audio_data, events or [])
        
        response = ollama.generate(
            model='mistral',
            prompt=EMERGENCY_CONTEXT + "\n" + prompt,
            format='json'
        )
        
        result = json.loads(response.text)
        
        # Validate and ensure minimum required fields
        required_fields = ['category', 'urgency', 'summary', 'risk_assessment']
        for field in required_fields:
            if field not in result:
                raise ValueError(f"Missing required field: {field}")
        
        if result['urgency'] not in EMERGENCY_PRIORITIES:
            raise ValueError(f"Invalid urgency level: {result['urgency']}")
        
        return result
        
    except Exception as e:
        return {
            "category": "Analysis Error",
            "urgency": "Medium",
            "summary": f"Error in emergency analysis: {str(e)}",
            "risk_assessment": {
                "threat_level": "Unknown",
                "immediate_dangers": ["Analysis system failure"],
                "potential_risks": ["Incomplete emergency assessment"]
            }
        }

# ---------------------------------------------------------------------------
# Test function to verify everything works
# ---------------------------------------------------------------------------

def test_single_case():
    """Test with a simple case to verify the system works"""
    test_text = "Fire broke out in Sector 45A. Rohit calling from 9876543210. Two people trapped!"
    print("🧪 Testing with sample case...")
    result = classify_emergency(test_text)
    print("🎯 Test completed!")
    return result

# ---------------------------------------------------------------------------
# Test cases + demo driver
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # First, test with a simple case
    print("=" * 60)
    print("TESTING SINGLE CASE")
    print("=" * 60)
    test_result = test_single_case()
    
    print("\n" + "=" * 60)
    print("RUNNING ALL TEST CASES")
    print("=" * 60)
    
    test_cases = [
        # Fire emergency with full metadata
        "Caller name is Rohit, number 9876543210. Fire broke out in Sector 45A, building 9, 3rd floor. Heavy smoke. Two people trapped!",

        # Domestic violence with kids mentioned
        "Mera naam Seema hai. Husband ne phir se maar peet ki. House number 12, Model Town. Mere bachche ro rahe hain. Please madad karo.",

        # Highway accident with multiple injuries and location
        "NH1 pe accident ho gaya hai. 3 log injured. Mujhe leg fracture hai. Phone number 9810020030. Milestone 45 ke paas Karnal. Ambulance bhejo.",

        # Cyber fraud
        "Last week kisi ne bank ka agent ban kar OTP liya. Mere account se ₹50,000 gayab. Online fraud hua hai. Complaint file karni hai.",

        # Simple fire case
        "Fire! Fire in my building, please help!",
    ]

    for i, text in enumerate(test_cases, 1):
        print(f"\n{'='*20} TEST CASE {i} {'='*20}")
        print(f"Input: {text}")
        print("-" * 50)
        
        res = classify_emergency(text)
        
        print(f"RESULTS:")
        print(f"Category: {res['category']}")
        print(f"Urgency:  {res['urgency']}")
        print(f"Summary:  {res['summary']}")
        print(f"Details:  {json.dumps(res['details'], indent=2)}")








# """
# emergency_classifier.py
# ───────────────────────
# LLM‑based emergency‑call parser that fuses:
#   • transcript text (Hindi / Punjabi / English mix)
#   • speaker‑wise emotion segments      – from PyAnnote + emotion model
#   • background audio events            – from YAMNet

# Returns a strict JSON object with category, urgency, summary, and details.

# Dependencies:
#   pip install langchain-core langchain-ollama ollama python-dotenv
# """



# from langchain_core.prompts import ChatPromptTemplate
# from langchain_ollama.llms import OllamaLLM
# from ollama import Client
# import json
# import re
# from typing import List, Dict, Any

# # Initialize Ollama client for direct API calls
# # ollama = Client()

# # ────────────────────────────────────────────────────────────────────────────
# # LLM PROMPT
# # ────────────────────────────────────────────────────────────────────────────

# template = """You are an intelligent emergency-call analyzer.

# You will receive a message in Hindi, Punjabi, English, or a mix of them. Extract structured information and return ONLY valid JSON in this exact format:

# {{
#   "category": "<fire | domestic_violence | cyber_fraud | medical_emergency | accident | theft | street_violence | other>",
#   "urgency": "<critical | high | moderate | low | non_emergency>",
#   "summary": "<a single-line summary of the emergency, ≤ 120 characters>",
#   "details": {{
#     "location": "<any place, address, area, landmark, or city mentioned – else empty string>",
#     "caller_name": "<name of caller or victim, if available – else empty string>",
#     "injured_count": "<number of injured or affected people if stated – else empty string>",
#     "extra": "<any other useful fact in ≤100 characters – else empty string>"
#   }}
# }}

# IMPORTANT: 
# - Return ONLY the JSON object, no other text
# - Use empty strings "" for missing information, not null
# - Do not add explanations or comments

# Text to analyze: {{text}}"""


# prompt = ChatPromptTemplate.from_template(template)

# # ────────────────────────────────────────────────────────────────────────────
# # LLM SETUP
# # ────────────────────────────────────────────────────────────────────────────

# model = OllamaLLM(
#     model="gemma3:4b",
#     temperature=0.1,
#     num_predict=600,
#     num_ctx=4096,
# )
# chain = prompt | model

# # ────────────────────────────────────────────────────────────────────────────
# # TEXT PRE‑PROCESSOR  (kept from earlier for very long calls)
# # ────────────────────────────────────────────────────────────────────────────

# EMERGENCY_KEYWORDS = {
#     'aag', 'fire', 'jal', 'dhuan', 'smoke',
#     'maar', 'peet', 'violence', 'abuse', 'domestic',
#     'accident', 'crash', 'gadi', 'takkar',
#     'pain', 'dard', 'medical', 'hospital', 'doctor',
#     'fraud', 'scam', 'paisa', 'money', 'cyber'
# }

# def preprocess_transcript(text: str, max_tokens: int = 200) -> str:
#     """Trim very long transcripts to keep the most relevant parts."""
#     words = text.lower().split()
#     if len(words) <= max_tokens:
#         return text

#     sentences = text.split('.')
#     relevant = [
#         s.strip() for s in sentences
#         if any(k in s.lower() for k in EMERGENCY_KEYWORDS)
#     ]
#     return '. '.join(relevant[:3]) if relevant else ' '.join(words[:max_tokens])

# # ────────────────────────────────────────────────────────────────────────────
# # CLASSIFIER
# # ────────────────────────────────────────────────────────────────────────────

# EMERGENCY_PRIORITIES = {
#     "Critical": 5,
#     "High": 4,
#     "Medium": 3,
#     "Low": 2,
#     "Non-emergency": 1
# }

# # Background event severity mapping
# BACKGROUND_SEVERITY = {
#     "Gunshot, gunfire": "Critical",
#     "Explosion": "Critical",
#     "Screaming": "High",
#     "Glass shatter": "High",
#     "Siren": "High",
#     "Fire alarm": "High",
#     "Emergency vehicle": "High",
#     "Police car (siren)": "High",
#     "Crying, sobbing": "Medium",
#     "Yell": "Medium",
#     "Alarm": "Medium",
#     "Whistle": "Low",
#     "Buzzer": "Low",
#     "Burst, pop": "Low",
#     "Bang": "Low"
# }

# EMERGENCY_CONTEXT = """You are an advanced emergency call analysis AI specializing in multi-modal emergency assessment. Analyze the provided emergency call data using multiple information streams:

# AVAILABLE DATA STREAMS:
# 1. Speaker Diarization: Identifies different speakers and their turn-taking patterns
# 2. Speech Transcription: What each speaker said
# 3. Emotional Analysis: Emotional states of speakers with confidence scores
# 4. Background Sound Detection: Emergency-relevant sounds in the environment
# 5. Temporal Progression: How the situation evolves over time

# ANALYSIS CRITERIA:

# 1. SPEAKER DYNAMICS:
# - Number of speakers involved
# - Speech patterns (overlapping, interruptions)
# - Speaker roles (caller, victim, witness)
# - Communication clarity and coherence

# 2. EMOTIONAL INDICATORS:
# - Dominant emotions per speaker
# - Emotional intensity and variations
# - Group emotional dynamics
# - Stress level indicators

# 3. BACKGROUND CONTEXT:
# - Emergency-related sounds
# - Environmental hazards
# - Situational indicators
# - Ambient noise significance

# 4. URGENCY FACTORS:
# Critical (Immediate Response Required):
# - Life-threatening situations
# - Detected gunshots/explosions
# - Multiple speakers in distress
# - Severe emotional distress + dangerous background sounds

# High (Rapid Response Needed):
# - Potential for escalation
# - Emergency vehicle sounds
# - Screaming/glass breaking
# - Intense fear/panic emotions

# Medium (Timely Response Required):
# - Stable but serious situation
# - Moderate emotional distress
# - Concerning background events
# - Clear risk factors present

# Low (Standard Response):
# - Non-immediate threat
# - Calm emotional states
# - Minor concerns
# - Stable situation

# Non-emergency:
# - Information requests
# - Past events
# - No risk indicators
# - Neutral emotional states

# OUTPUT FORMAT:
# {
#     "category": "Primary emergency type",
#     "subcategory": "Specific incident classification",
#     "urgency": "Critical/High/Medium/Low/Non-emergency",
#     "risk_assessment": {
#         "threat_level": "Severity assessment",
#         "immediate_dangers": ["List of immediate threats"],
#         "potential_risks": ["List of potential escalation factors"]
#     },
#     "speaker_analysis": {
#         "num_speakers": "Number of distinct speakers",
#         "primary_caller": {
#             "emotional_state": "Dominant emotion",
#             "stress_level": "High/Medium/Low",
#             "credibility": "Assessment of information reliability"
#         },
#         "other_speakers": [
#             {
#                 "role": "Identified role",
#                 "emotional_state": "Dominant emotion",
#                 "stress_level": "High/Medium/Low"
#             }
#         ]
#     },
#     "background_context": {
#         "emergency_sounds": ["Detected emergency sounds"],
#         "environmental_factors": ["Relevant background conditions"],
#         "severity_indicators": ["Critical background events"]
#     },
#     "summary": "Concise situation overview",
#     "recommended_response": {
#         "primary_services": ["Required emergency services"],
#         "additional_support": ["Secondary response needs"],
#         "special_instructions": ["Critical response notes"]
#     }
# }

# MAINTAIN STRICT OBJECTIVITY AND PRIORITIZE LIFE-SAVING INFORMATION.
# """

# def analyze_background_events(events: List[str]) -> Dict[str, Any]:
#     """Analyzes detected background events for severity"""
#     if not events:
#         return {"severity": "Low", "critical_events": []}
    
#     highest_severity = "Low"
#     critical_events = []
    
#     for event in events:
#         event_type = event.split(" detected at")[0]
#         if event_type in BACKGROUND_SEVERITY:
#             severity = BACKGROUND_SEVERITY[event_type]
#             if EMERGENCY_PRIORITIES[severity] > EMERGENCY_PRIORITIES[highest_severity]:
#                 highest_severity = severity
#             critical_events.append(event)
    
#     return {
#         "severity": highest_severity,
#         "critical_events": critical_events
#     }

# def analyze_emotional_severity(emotions_data: List[Dict]) -> str:
#     """Analyzes emotional data for urgency indicators"""
#     high_stress_emotions = {"Fear", "Distress", "Angry"}
#     max_stress_level = 0
    
#     for emotion_dict in emotions_data:
#         for emotion, confidence in emotion_dict.items():
#             if emotion in high_stress_emotions and confidence > max_stress_level:
#                 max_stress_level = confidence
    
#     if max_stress_level > 0.8:
#         return "Critical"
#     elif max_stress_level > 0.6:
#         return "High"
#     elif max_stress_level > 0.4:
#         return "Medium"
#     return "Low"

# def construct_analysis_prompt(audio_data: List[Dict], events: List[str]) -> str:
#     """Constructs detailed analysis prompt from all data sources"""
    
#     background_analysis = analyze_background_events(events)
    
#     prompt = "Emergency Call Analysis Request:\n\n"
    
#     # Add speaker conversation data with timeline
#     prompt += "CONVERSATION TIMELINE:\n"
#     for segment in audio_data:
#         for speaker, data in segment.items():
#             transcript, emotions = data
#             emotional_severity = analyze_emotional_severity(emotions)
            
#             prompt += f"\nSpeaker {speaker}:\n"
#             prompt += f"- Statement: {transcript}\n"
#             prompt += f"- Emotional State: {emotions}\n"
#             prompt += f"- Stress Level: {emotional_severity}\n"
    
#     # Add background event analysis
#     prompt += "\nBACKGROUND EVENTS:\n"
#     prompt += f"- Severity Level: {background_analysis['severity']}\n"
#     if background_analysis['critical_events']:
#         prompt += "- Critical Events Detected:\n"
#         for event in background_analysis['critical_events']:
#             prompt += f"  * {event}\n"
    
#     prompt += "\nProvide comprehensive emergency analysis in the specified JSON format."
    
#     return prompt

# def classify_emergency(audio_data: List[Dict], events: List[str] = None) -> Dict[str, Any]:
#     """
#     Classifies emergency based on all available data streams
    
#     Args:
#         audio_data: List of dicts containing speaker segments with transcripts and emotions
#         events: List of detected background emergency events
    
#     Returns:
#         dict: Comprehensive emergency analysis
#     """
    
#     try:
#         prompt = construct_analysis_prompt(audio_data, events or [])
        
#         # response = ollama.generate(
#         #     model='gemma3:4b',
#         #     temperature=0.1,
#         #     prompt=EMERGENCY_CONTEXT + "\n" + prompt,
#         #     format='json'
#         # )
#         response = chain.invoke({"text": EMERGENCY_CONTEXT + "\n" + prompt}).strip()
        
#         result = json.loads(response.text)
#         print (result)
        
#         # Validate and ensure minimum required fields
#         required_fields = ['category', 'urgency', 'summary', 'risk_assessment']
#         for field in required_fields:
#             if field not in result:
#                 raise ValueError(f"Missing required field: {field}")
        
#         if result['urgency'] not in EMERGENCY_PRIORITIES:
#             raise ValueError(f"Invalid urgency level: {result['urgency']}")
        
#         return result
        
#     except Exception as e:
#         return {
#             "category": "Analysis Error",
#             "urgency": "Medium",
#             "summary": f"Error in emergency analysis: {str(e)}",
#             "risk_assessment": {
#                 "threat_level": "Unknown",
#                 "immediate_dangers": ["Analysis system failure"],
#                 "potential_risks": ["Incomplete emergency assessment"]
#             }
#         }

# def test_classify_emergency():
#     """Test function with sample emergency scenario"""
    
#     test_audio_data = [
#         {
#             "SPEAKER_00": [
#                 "Help! There's been a shooting at Main Street Mall!", 
#                 [{"Fear": 0.9}, {"Distress": 0.85}]
#             ]
#         },
#         {
#             "SPEAKER_01": [
#                 "I heard multiple shots, people are running everywhere!", 
#                 [{"Fear": 0.95}, {"Distress": 0.9}]
#             ]
#         }
#     ]
    
#     test_events = [
#         "Gunshot, gunfire detected at 0:05",
#         "Screaming detected at 0:06",
#         "Glass shatter detected at 0:08"
#     ]
    
#     result = classify_emergency(test_audio_data, test_events)
#     print("\nEmergency Classification Results:")
#     print(json.dumps(result, indent=2))
#     return result

# # ────────────────────────────────────────────────────────────────────────────
# # TODO: integrate with your real pipelines
# # ────────────────────────────────────────────────────────────────────────────
# # • run_diarization()  → convert its output + your emotion classifier
# # • detect_emergency_audio() → audio_events list
# # • Then feed both into classify_emergency()
# if __name__ == "__main__":
#     print("Running emergency classification test...")
#     test_classify_emergency()
#     print("Test completed successfully!")
def test_classify_emergency():
    """Test function with sample emergency scenario"""
    
    test_audio_data = [
        {
            "SPEAKER_00": [
                "Help! There's been a shooting at Main Street Mall!", 
                [{"Fear": 0.9}, {"Distress": 0.85}]
            ]
        },
        {
            "SPEAKER_01": [
                "I heard multiple shots, people are running everywhere!", 
                [{"Fear": 0.95}, {"Distress": 0.9}]
            ]
        }
    ]
    
    test_events = [
        "Gunshot, gunfire detected at 0:05",
        "Screaming detected at 0:06",
        "Glass shatter detected at 0:08"
    ]
    
    result = classify_emergency(test_audio_data, test_events)
    print("\nEmergency Classification Results:")
    print(json.dumps(result, indent=2))
    return result

# ────────────────────────────────────────────────────────────────────────────
# TODO: integrate with your real pipelines
# ────────────────────────────────────────────────────────────────────────────
# • run_diarization()  → convert its output + your emotion classifier
# • detect_emergency_audio() → audio_events list
# • Then feed both into classify_emergency()
