from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
import json

template = """You are an emergency response classifier. Analyze the following text and provide TWO classifications and a single line summery of case:

1. CATEGORY - Classify into ONE of these categories:
   - "fire" - Fire incidents, burning, smoke, flames
   - "domestic_violence" - Family violence, abuse, beating, harassment at home
   - "cyber_fraud" - Online scams, financial fraud, identity theft
   - "medical_emergency" - Health issues, injuries, accidents requiring medical help
   - "accident" - Traffic accidents, workplace accidents, falls
   - "theft" - Theft, robbery, burglary
   - "stree_violence" - Riots,General violence, assaults not fitting other categories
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
Single line summery of case

Classification:"""



prompt = ChatPromptTemplate.from_template(template)
model = OllamaLLM(
    model="gemma3:4b",
    temperature=0.3,  # Low temperature for consistent classification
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
        # return {"category": "error:classification_failed", "urgency": "normal"}
        return response
if __name__ == "__main__":
    # Test cases including long paragraph
    test_cases = [
        # Original test cases
        "pati ne bahut maar peet ki ghar ch",
        "aag lag gayi ghar mein",
        "accident ho gaya highway pe",
        "chest pain ho raha hai",
        """Main aaj subah office ja raha tha jab mujhe phone aaya. Mere ghar mein kuch problem ho gayi thi. 
        Jab main ghar pahuncha to dekha ki mere pati ne mujhe bahut maar peet ki hai aur ab wo gusse mein hai. 
        Bachche dar gaye hain aur main help chahti hun. Please koi police bhejo ya kuch karo. 
        Situation bahut serious hai aur main dar gayi hun. Pati ne mujhe threaten kiya hai ki wo aur bhi 
        violence karega agar main kisi ko bataungi. Main safe nahi feel kar rahi.""",
        
        # Short emergency phrases
        "help fire",
        "aag",
        "chori",
        "accident",
        "dard",
        "maar peet",
        "fraud call",
        "bleeding",
        
        # Medium length scenarios
        "Mera ghar pe fire lag gayi hai. Smoke everywhere. Please fire brigade bhejo urgent",
        "Someone stole my bike from parking. Thief dekha maine but wo bhag gaya",
        "Car accident hua hai GT road pe. Two cars crashed. Medical help chahiye",
        "Chest mein bahut pain hai. Heart attack lagta hai. Hospital jana hai turant",
        "Online fraud hua hai. Bank account se paisa chala gaya. Credit card misuse",
        
        # Longer detailed scenarios
        """Namaste, main ek emergency report karna chahti hun. Kal raat mere husband ne mujhe bahut mara hai. 
        Wo daaru pee ke ghar aaya tha aur choti si baat pe gussa ho gaya. Mere face pe marks aa gaye hain 
        aur shoulder mein bhi pain hai. Bachche bahut dar gaye the aur ro rahe the. Maine kisi ko nahi bataya 
        tha lekin ab main dar gayi hun kyunki wo kehta hai agar police ko bataya to aur bhi maarega. 
        Please mujhe help karo. Main safe nahi hun ghar mein.""",
        
        """Emergency hai boss. Main truck driver hun aur abhi highway pe accident ho gaya hai. 
        Meri truck aur ek car mein takkar ho gayi hai. Car wale log injured hain, blood aa raha hai unka. 
        Ek aadmi behosh hai aur ek aurat ro rahi hai. Mujhe bhi leg mein chot aayi hai but main thik hun. 
        Location hai NH-1 pe, Delhi ke paas milestone 45. Please ambulance aur police bhejo jaldi. 
        Traffic jam bhi ho raha hai yahan. Situation serious hai.""",
        
        """Main financial fraud ka victim hun. Last week mujhe phone aaya tha ek person ne kaha 
        bank se call kar raha hai. Usne mera OTP manga aur main de diya kyunki wo bank employee 
        laga. Phir usne mere account se 50,000 rupees transfer kar diye. Maine bank ko call kiya 
        to pata chala ki ye fraud tha. Account block kar diya hai but paisa recover nahi hua. 
        Police complaint file karni hai aur cyber crime report banana hai. Phone number bhi hai 
        us fraud caller ka. Please help karo paisa wapas dilwane mein.""",
        
        # Mixed language examples
        "Fire emergency - ghar mein aag lag gayi. Dhuan bahut hai",
        "Medical emergency hai yaar. Mom ko heart problem ho raha",
        "Robbery hua hai mere shop mein. Thieves ne sab kuch loot liya",
        
        # Non-urgent examples
        "Mere dog ko vet ke paas le jana hai. Wo thoda sick lag raha hai",
        "Electricity bill ka problem hai. Connection cut ho gaya hai",
        "Paani ki supply band hai 2 din se. Municipal office mein complaint karni hai"
    ]

    print("Emergency Classification Results:")
    print("=" * 50)
    for i, test_text in enumerate(test_cases, 1):
        result = classify_emergency(test_text)
        print(f"{i}. Text: '{test_text[:60]}{'...' if len(test_text) > 60 else ''}'")
        print(f"   Category: {result['category']}")
        print(f"   Urgency: {result['urgency']}")
        print()
