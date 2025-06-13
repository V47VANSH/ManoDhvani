from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
import json
import re

# ---------------------------------------------------------------------------
# Improved Prompt – return strict JSON with category, urgency, summary, details
# ---------------------------------------------------------------------------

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

Text to analyze: {text}"""

# ---------------------------------------------------------------------------
# LangChain setup with increased token limit
# ---------------------------------------------------------------------------

prompt = ChatPromptTemplate.from_template(template)
model = OllamaLLM(
    model="gemma3:4b",
    temperature=0.1,  # Lower temperature for more consistent JSON
    num_predict=500,  # Increased from 120 to allow full JSON response
    num_ctx=4096,
)
chain = prompt | model

# ---------------------------------------------------------------------------
# Helper for long texts
# ---------------------------------------------------------------------------

def preprocess_text(text: str) -> str:
    emergency_keywords = {
        'aag', 'fire', 'jal', 'dhuan', 'smoke',
        'maar', 'peet', 'violence', 'abuse', 'domestic',
        'accident', 'crash', 'gadi', 'takkar',
        'pain', 'dard', 'medical', 'hospital', 'doctor',
        'fraud', 'scam', 'paisa', 'money', 'cyber'
    }

    words = text.lower().split()
    if len(words) <= 200:
        return text

    sentences = text.split('.')
    relevant = [s.strip() for s in sentences if any(k in s.lower() for k in emergency_keywords)]
    return '. '.join(relevant[:3]) if relevant else ' '.join(words[:200])

# ---------------------------------------------------------------------------
# Improved Core classifier with better error handling
# ---------------------------------------------------------------------------

def classify_emergency(text):
    """Classify emergency text into structured fields using LLM"""
    try:
        processed_text = preprocess_text(text)
        print(f"🔍 Processing text: {processed_text[:100]}...")
        
        # Get response from LLM
        response = chain.invoke({"text": processed_text}).strip()
        print(f"🤖 Raw LLM response:\n{response}\n")
        
        # Multiple JSON extraction strategies
        parsed_json = None
        
        # Strategy 1: Try to parse entire response as JSON
        try:
            parsed_json = json.loads(response)
            print("✅ Parsed entire response as JSON")
        except json.JSONDecodeError:
            pass
        
        # Strategy 2: Extract JSON from response using improved regex
        if not parsed_json:
            # This regex handles nested braces better
            json_patterns = [
                r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',  # Handle one level of nesting
                r'\{.*?\}',  # Simple fallback
            ]
            
            for pattern in json_patterns:
                json_match = re.search(pattern, response, re.DOTALL)
                if json_match:
                    try:
                        parsed_json = json.loads(json_match.group())
                        print(f"✅ Extracted JSON using pattern: {pattern}")
                        break
                    except json.JSONDecodeError:
                        continue
        
        # Strategy 3: Try to fix common JSON issues
        if not parsed_json and response:
            # Remove any text before first { and after last }
            cleaned = response
            first_brace = cleaned.find('{')
            last_brace = cleaned.rfind('}')
            if first_brace != -1 and last_brace != -1:
                cleaned = cleaned[first_brace:last_brace+1]
                try:
                    parsed_json = json.loads(cleaned)
                    print("✅ Parsed cleaned JSON")
                except json.JSONDecodeError:
                    pass
        
        if not parsed_json:
            print("❌ Could not extract valid JSON from response")
            raise ValueError("No valid JSON found in LLM response")
        
        print(f"📊 Extracted JSON: {json.dumps(parsed_json, indent=2)}")
        
        # Validate and structure the response
        result = {
            "category": str(parsed_json.get("category", "other")).lower().strip(),
            "urgency": str(parsed_json.get("urgency", "moderate")).lower().strip(),
            "summary": str(parsed_json.get("summary", "")).strip(),
            "details": {}
        }
        
        # Handle details section
        details_raw = parsed_json.get("details", {})
        if isinstance(details_raw, dict):
            result["details"] = {
                "location": str(details_raw.get("location", "")).strip(),
                "caller_name": str(details_raw.get("caller_name", "")).strip(),
                "injured_count": str(details_raw.get("injured_count", "")).strip(),
                "extra": str(details_raw.get("extra", "")).strip()
            }
        else:
            # Fallback: try to extract from main object
            result["details"] = {
                "location": str(parsed_json.get("location", "")).strip(),
                "caller_name": str(parsed_json.get("caller_name", "")).strip(),
                "injured_count": str(parsed_json.get("injured_count", "")).strip(),
                "extra": str(parsed_json.get("extra", "")).strip()
            }
        
        # Validate categories and urgencies
        valid_categories = [
            "fire", "domestic_violence", "cyber_fraud", "medical_emergency", 
            "accident", "theft", "street_violence", "other"
        ]
        valid_urgencies = ["critical", "high", "moderate", "low", "non_emergency"]
        
        if result["category"] not in valid_categories:
            print(f"⚠️ Invalid category '{result['category']}', mapping to 'other'")
            result["category"] = "other"
            
        if result["urgency"] not in valid_urgencies:
            print(f"⚠️ Invalid urgency '{result['urgency']}', defaulting to 'moderate'")
            result["urgency"] = "moderate"
        
        print(f"✅ Final structured result: {json.dumps(result, indent=2)}")
        return result

    except Exception as e:
        print(f"❌ Error in classification: {str(e)}")
        print(f"📝 Full error details: {type(e).__name__}: {e}")
        
        return {
            "category": "error",
            "urgency": "moderate",
            "summary": f"Classification failed: {str(e)[:50]}",
            "details": {
                "location": "",
                "caller_name": "",
                "contact_number": "",
                "injured_count": "",
                "extra": f"Processing error: {str(e)[:80]}"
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