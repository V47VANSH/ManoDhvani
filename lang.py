from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
import json

template = """You are an emergency response classifier. Analyze the following text and provide TWO classifications:

1. CATEGORY - Classify into ONE of these categories:
   - "fire" - Fire incidents, burning, smoke, flames
   - "domestic_violence" - Family violence, abuse, beating, harassment at home
   - "cyber_fraud" - Online scams, financial fraud, identity theft
   - "medical_emergency" - Health issues, injuries, accidents requiring medical help
   - "accident" - Traffic accidents, workplace accidents, falls
   - "other" - Any emergency not fitting above categories

2. URGENCY - Classify urgency level:
   - "urgent" - Immediate life-threatening situations, active violence, fires, severe medical emergencies
   - "normal" - Serious situations requiring prompt response but not immediately life-threatening
   - "non_urgent" - Issues that need attention but can wait for standard response times

Text to classify: "{text}"

Instructions:
- Consider the text may be in Hindi, Punjabi, or mixed languages
- Focus on the emergency nature and urgency indicators
- Provide response in exact format below

Response format:
CATEGORY: category_name
URGENCY: urgency_level

Classification:"""



prompt = ChatPromptTemplate.from_template(template)
model = OllamaLLM(
    model="mistral",
    temperature=0.1,  # Low temperature for consistent classification
    num_predict=100,   # Increased for longer responses
    num_ctx=4096      # Increased context window for long inputs
)
chain = prompt | model

def preprocess_text(text):
    """Preprocess long text to focus on key emergency indicators"""
    # Truncate very long texts while preserving important keywords
    emergency_keywords = [
        'aag', 'fire', 'jal', 'dhuan', 'smoke',
        'maar', 'peet', 'violence', 'abuse', 'domestic',
        'accident', 'crash', 'gadi', 'takkar',
        'pain', 'dard', 'medical', 'hospital', 'doctor',
        'fraud', 'scam', 'paisa', 'money', 'cyber'
    ]
    
    words = text.lower().split()
    if len(words) > 200:  # If text is very long
        # Keep sentences with emergency keywords
        sentences = text.split('.')
        relevant_sentences = []
        for sentence in sentences:
            if any(keyword in sentence.lower() for keyword in emergency_keywords):
                relevant_sentences.append(sentence.strip())
        
        if relevant_sentences:
            return '. '.join(relevant_sentences[:3])  # Take first 3 relevant sentences
        else:
            return ' '.join(words[:200])  # Fallback to first 200 words
    
    return text

def classify_emergency(text):
    """Classify emergency text with error handling and preprocessing"""
    try:
        processed_text = preprocess_text(text)
        response = chain.invoke({"text": processed_text})
        
        # Parse the response to extract category and urgency
        lines = response.strip().split('\n')
        category = "unknown"
        urgency = "normal"
        
        for line in lines:
            line = line.strip().lower()
            if line.startswith('category:'):
                category = line.replace('category:', '').strip()
            elif line.startswith('urgency:'):
                urgency = line.replace('urgency:', '').strip()
        
        return {"category": category, "urgency": urgency}
    except Exception as e:
        print(f"Error in classification: {e}")
        return {"category": "error:classification_failed", "urgency": "normal"}

# Test cases including long paragraph
test_cases = [
    "pati ne bahut maar peet ki ghar ch",
    "aag lag gayi ghar mein",
    "accident ho gaya highway pe",
    "chest pain ho raha hai",
    """Main aaj subah office ja raha tha jab mujhe phone aaya. Mere ghar mein kuch problem ho gayi thi. 
    Jab main ghar pahuncha to dekha ki mere pati ne mujhe bahut maar peet ki hai aur ab wo gusse mein hai. 
    Bachche dar gaye hain aur main help chahti hun. Please koi police bhejo ya kuch karo. 
    Situation bahut serious hai aur main dar gayi hun. Pati ne mujhe threaten kiya hai ki wo aur bhi 
    violence karega agar main kisi ko bataungi. Main safe nahi feel kar rahi."""
]

print("Emergency Classification Results:")
print("=" * 50)
for i, test_text in enumerate(test_cases, 1):
    result = classify_emergency(test_text)
    print(f"{i}. Text: '{test_text[:60]}{'...' if len(test_text) > 60 else ''}'")
    print(f"   Category: {result['category']}")
    print(f"   Urgency: {result['urgency']}")
    print()
