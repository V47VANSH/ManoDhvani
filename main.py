from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import tempfile
import os
import json
from datetime import datetime

# Import your existing modules
try:
    from whisper_transcriber import transcribe_audio
    from components.emotion_classifier import classify_emotion
    from components.urgency_classifier import classify_urgency
    from NLP.nlp_analysis import calculate_urgency
    from components.log_manager import save_to_log, get_logs
except ImportError as e:
    print(f"Warning: Could not import some modules: {e}")
    # Mock functions for development
    def transcribe_audio(path): return "Sample transcript text"
    def classify_emotion(audio_bytes, filename): return ("Distressed", 0.87, {"Distressed": 0.87, "Anxious": 0.13})
    def classify_urgency(text): return "Medical Emergency"
    def calculate_urgency(text): return (85.2, "High")
    def save_to_log(*args): pass
    def get_logs(): return []

app = FastAPI(title="Emergency Call Analyzer API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Emergency Call Analyzer API", "status": "running"}

@app.post("/analyze")
async def analyze_audio(audio: UploadFile = File(...)):
    """Analyze uploaded audio file for emotion, urgency, and transcription."""
    
    if not audio.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail="File must be an audio file")
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            audio_bytes = await audio.read()
            tmp_file.write(audio_bytes)
            temp_audio_path = tmp_file.name
        
        # Process audio
        transcript = transcribe_audio(temp_audio_path)
        emotion, confidence, emotion_probs = classify_emotion(audio_bytes, filename=audio.filename)
        category = classify_urgency(transcript)
        percentage, urgency_level = calculate_urgency(transcript)
        
        # Save to log
        save_to_log(
            audio.filename,
            emotion, confidence,
            urgency_level, category, percentage,
            transcript
        )
        
        # Clean up temporary file
        os.unlink(temp_audio_path)
        
        return {
            "filename": audio.filename,
            "transcript": transcript,
            "emotion": emotion,
            "confidence": confidence,
            "emotion_probs": emotion_probs,
            "category": category,
            "urgency_level": urgency_level,
            "percentage": percentage,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        # Clean up temporary file if it exists
        if 'temp_audio_path' in locals():
            try:
                os.unlink(temp_audio_path)
            except:
                pass
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

@app.get("/logs")
async def get_analysis_logs():
    """Get all analysis logs."""
    try:
        logs = get_logs()
        return {"logs": logs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching logs: {str(e)}")

@app.get("/test")
async def test_connection():
    """Test API connectivity and system status."""
    return {
        "status": "OK",
        "timestamp": datetime.now().isoformat(),
        "message": "API is working correctly"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
