# from fastapi import FastAPI, File, UploadFile, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# import uvicorn
# import tempfile
# import os
# import json
# from datetime import datetime

# # Import your existing modules
# try:
#     from whisper_transcriber import transcribe_audio
#     from components.emotion_classifier import classify_emotion
#     from components.urgency_classifier import classify_urgency
#     from NLP.nlp_analysis import calculate_urgency
#     from components.log_manager import save_to_log, get_logs
# except ImportError as e:
#     print(f"Warning: Could not import some modules: {e}")
#     # Mock functions for development
#     def transcribe_audio(path): return "Sample transcript text"
#     def classify_emotion(audio_bytes, filename): return ("Distressed", 0.87, {"Distressed": 0.87, "Anxious": 0.13})
#     def classify_urgency(text): return "Medical Emergency"
#     def calculate_urgency(text): return (85.2, "High")
#     def save_to_log(*args): pass
#     def get_logs(): return []

# app = FastAPI(title="Emergency Call Analyzer API", version="1.0.0")

# # Add CORS middleware
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# @app.get("/")
# async def root():
#     return {"message": "Emergency Call Analyzer API", "status": "running"}

# @app.post("/analyze")
# async def analyze_audio(audio: UploadFile = File(...)):
#     """Analyze uploaded audio file for emotion, urgency, and transcription."""
    
#     if not audio.content_type.startswith('audio/'):
#         raise HTTPException(status_code=400, detail="File must be an audio file")
    
#     try:
#         # Save uploaded file temporarily
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
#             audio_bytes = await audio.read()
#             tmp_file.write(audio_bytes)
#             temp_audio_path = tmp_file.name
        
#         # Process audio
#         transcript = transcribe_audio(temp_audio_path)
#         emotion, confidence, emotion_probs = classify_emotion(audio_bytes, filename=audio.filename)
#         category = classify_urgency(transcript)
#         percentage, urgency_level = calculate_urgency(transcript)
        
#         # Save to log
#         save_to_log(
#             audio.filename,
#             emotion, confidence,
#             urgency_level, category, percentage,
#             transcript
#         )
        
#         # Clean up temporary file
#         os.unlink(temp_audio_path)
        
#         return {
#             "filename": audio.filename,
#             "transcript": transcript,
#             "emotion": emotion,
#             "confidence": confidence,
#             "emotion_probs": emotion_probs,
#             "category": category,
#             "urgency_level": urgency_level,
#             "percentage": percentage,
#             "timestamp": datetime.now().isoformat()
#         }
        
#     except Exception as e:
#         # Clean up temporary file if it exists
#         if 'temp_audio_path' in locals():
#             try:
#                 os.unlink(temp_audio_path)
#             except:
#                 pass
#         raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

# @app.get("/logs")
# async def get_analysis_logs():
#     """Get all analysis logs."""
#     try:
#         logs = get_logs()
#         return {"logs": logs}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Error fetching logs: {str(e)}")

# @app.get("/test")
# async def test_connection():
#     """Test API connectivity and system status."""
#     return {
#         "status": "OK",
#         "timestamp": datetime.now().isoformat(),
#         "message": "API is working correctly"
#     }

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)
from fastapi import FastAPI, Request, WebSocket, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import asyncio
import json
from datetime import datetime
from typing import Dict, List, Optional
import logging
from pydantic import BaseModel
import os
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream
import websockets
import base64
import wave
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Twilio Live Call Handler", version="1.0.0")

# CORS middleware for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://your-nextjs-domain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Twilio configuration
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")

twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

# In-memory storage for active calls (use Redis/database in production)
active_calls: Dict[str, dict] = {}
call_recordings: Dict[str, dict] = {}

# Pydantic models
class CallEvent(BaseModel):
    call_sid: str
    event_type: str
    timestamp: datetime
    data: Optional[dict] = None

class CallSummary(BaseModel):
    call_sid: str
    from_number: str
    to_number: str
    duration: Optional[int] = None
    recording_url: Optional[str] = None
    transcription: Optional[str] = None
    events: List[CallEvent] = []

# Event chain processor
class CallEventChain:
    def __init__(self, call_sid: str):
        self.call_sid = call_sid
        self.events = []
    
    async def trigger_event_chain(self):
        """Main event chain that triggers when call connects"""
        try:
            # Event 1: Log call start
            await self.log_event("call_connected", {"message": "Call connected successfully"})
            
            # Event 2: Start transcription service
            await self.start_transcription_service()
            
            # Event 3: Initialize audio buffer
            await self.initialize_audio_buffer()
            
            # Event 4: Set up real-time processing
            await self.setup_realtime_processing()
            
            # Event 5: Custom business logic (modify as needed)
            await self.custom_business_logic()
            
        except Exception as e:
            logger.error(f"Error in event chain for call {self.call_sid}: {str(e)}")
    
    async def log_event(self, event_type: str, data: dict):
        event = CallEvent(
            call_sid=self.call_sid,
            event_type=event_type,
            timestamp=datetime.utcnow(),
            data=data
        )
        self.events.append(event)
        logger.info(f"Event logged: {event_type} for call {self.call_sid}")
    
    async def start_transcription_service(self):
        """Initialize transcription for the call"""
        await self.log_event("transcription_started", {"service": "speech_to_text"})
        # Initialize your preferred transcription service here
        # (Google Speech-to-Text, AWS Transcribe, Azure Speech, etc.)
    
    async def initialize_audio_buffer(self):
        """Set up audio buffer for processing"""
        if self.call_sid not in active_calls:
            active_calls[self.call_sid] = {
                "audio_buffer": [],
                "transcription_buffer": "",
                "start_time": datetime.utcnow(),
                "status": "active"
            }
        await self.log_event("audio_buffer_initialized", {"buffer_size": 0})
    
    async def setup_realtime_processing(self):
        """Configure real-time audio processing"""
        await self.log_event("realtime_processing_started", {"processor": "live_audio"})
        # Set up your real-time processing pipeline here
    
    async def custom_business_logic(self):
        """Add your custom business logic here"""
        await self.log_event("custom_logic_executed", {"action": "business_rules_applied"})
        # Add your specific business logic

# Twilio webhook endpoints
@app.api_route("/voice", methods=["GET", "POST"])
async def voice(request: Request):
    """Respond to incoming phone calls with a 'Hello world' message"""
    # Start our TwiML response
    resp = VoiceResponse()
    
    # Read a message aloud to the caller
    resp.say("Hello world!")
    
    return Response(content=str(resp), media_type="application/xml")

@app.post("/webhook/voice")
async def handle_incoming_call(request: Request):
    """Handle incoming Twilio voice calls"""
    try:
        form_data = await request.form()
        call_sid = form_data.get("CallSid")
        from_number = form_data.get("From")
        to_number = form_data.get("To")
        
        logger.info(f"Incoming call: {call_sid} from {from_number} to {to_number}")
        
        # Create TwiML response
        response = VoiceResponse()
        
        # Start with greeting message
        response.say("Please record your message. Your call may be recorded for quality purposes.", voice="alice")
        
        # Start recording
        response.record(
            timeout=30,
            finish_on_key="#",
            action=f"/webhook/recording/{call_sid}",
            recording_status_callback=f"/webhook/recording-status/{call_sid}",
            transcribe=True,
            transcribe_callback=f"/webhook/transcription/{call_sid}"
        )
        
        # Set up media stream for real-time audio
        # connect = Connect()
        # stream = Stream(url=f"wss://your-domain.com/websocket/media/{call_sid}")
        # connect.append(stream)
        # response.append(connect)
        
        # Initialize event chain
        # event_chain = CallEventChain(call_sid)
        # asyncio.create_task(event_chain.trigger_event_chain())
        
        return Response(content=str(response), media_type="application/xml")
        
    except Exception as e:
        logger.error(f"Error handling incoming call: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")
    

# @app.post("/testlive")
# async def test_live_call(request: Request):
#     """Test live call handling"""
#     try:
#         form_data = await request.form()





















@app.post("/webhook/recording/{call_sid}")
async def handle_recording_complete(call_sid: str, request: Request):
    """Handle recording completion"""
    try:
        form_data = await request.form()
        recording_url = form_data.get("RecordingUrl")
        recording_duration = form_data.get("RecordingDuration")
        
        # Store recording details
        if call_sid not in call_recordings:
            call_recordings[call_sid] = {}
        
        call_recordings[call_sid].update({
            "recording_url": recording_url,
            "duration": int(recording_duration) if recording_duration else 0,
            "completed_at": datetime.utcnow()
        })
        
        logger.info(f"Recording completed for call {call_sid}: {recording_url}")
        
        # Continue with call or hang up
        response = VoiceResponse()
        response.say("Thank you for your message. Goodbye!", voice="alice")
        response.hangup()
        
        return Response(content=str(response), media_type="application/xml")
        
    except Exception as e:
        logger.error(f"Error handling recording completion: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/webhook/recording-status/{call_sid}")
async def handle_recording_status(call_sid: str, request: Request):
    """Handle recording status updates"""
    try:
        form_data = await request.form()
        recording_status = form_data.get("RecordingStatus")
        
        logger.info(f"Recording status for call {call_sid}: {recording_status}")
        
        if recording_status == "completed":
            # Trigger post-call processing
            asyncio.create_task(process_completed_call(call_sid))
        
        return {"status": "ok"}
        
    except Exception as e:
        logger.error(f"Error handling recording status: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/webhook/transcription/{call_sid}")
async def handle_transcription(call_sid: str, request: Request):
    """Handle transcription results"""
    try:
        form_data = await request.form()
        transcription_text = form_data.get("TranscriptionText")
        
        if call_sid in call_recordings:
            call_recordings[call_sid]["transcription"] = transcription_text
        
        logger.info(f"Transcription completed for call {call_sid}")
        
        return {"status": "ok"}
        
    except Exception as e:
        logger.error(f"Error handling transcription: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

# WebSocket for real-time audio streaming
@app.websocket("/websocket/media/{call_sid}")
async def websocket_media_stream(websocket: WebSocket, call_sid: str):
    """Handle real-time audio streaming via WebSocket"""
    await websocket.accept()
    logger.info(f"WebSocket connected for call {call_sid}")
    
    try:
        while True:
            # Receive audio data from Twilio
            data = await websocket.receive_text()
            audio_data = json.loads(data)
            
            if audio_data.get("event") == "media":
                # Process real-time audio
                await process_realtime_audio(call_sid, audio_data["media"]["payload"])
            elif audio_data.get("event") == "start":
                logger.info(f"Media stream started for call {call_sid}")
            elif audio_data.get("event") == "stop":
                logger.info(f"Media stream stopped for call {call_sid}")
                break
                
    except Exception as e:
        logger.error(f"WebSocket error for call {call_sid}: {str(e)}")
    finally:
        await websocket.close()

async def process_realtime_audio(call_sid: str, audio_payload: str):
    """Process real-time audio data"""
    try:
        # Decode base64 audio data
        audio_data = base64.b64decode(audio_payload)
        
        # Add to audio buffer
        if call_sid in active_calls:
            active_calls[call_sid]["audio_buffer"].append(audio_data)
        
        # Process audio for transcription, sentiment analysis, etc.
        # This is where you'd integrate with your real-time processing services
        await process_audio_chunk(call_sid, audio_data)
        
    except Exception as e:
        logger.error(f"Error processing real-time audio for call {call_sid}: {str(e)}")

async def process_audio_chunk(call_sid: str, audio_chunk: bytes):
    """Process individual audio chunks for real-time analysis"""
    # Implement your real-time audio processing here
    # Examples:
    # - Real-time transcription
    # - Sentiment analysis
    # - Keyword detection
    # - Voice activity detection
    pass

async def process_completed_call(call_sid: str):
    """Process call after completion"""
    try:
        # Compile call data
        call_data = call_recordings.get(call_sid, {})
        active_call_data = active_calls.get(call_sid, {})
        
        # Save complete audio recording
        if "audio_buffer" in active_call_data:
            await save_complete_audio_recording(call_sid, active_call_data["audio_buffer"])
        
        # Clean up active call data
        if call_sid in active_calls:
            del active_calls[call_sid]
        
        logger.info(f"Call processing completed for {call_sid}")
        
    except Exception as e:
        logger.error(f"Error processing completed call {call_sid}: {str(e)}")

async def save_complete_audio_recording(call_sid: str, audio_buffer: List[bytes]):
    """Save the complete audio recording"""
    try:
        # Combine all audio chunks
        complete_audio = b''.join(audio_buffer)
        
        # Save to file (implement your storage solution)
        filename = f"recordings/{call_sid}_{datetime.utcnow().isoformat()}.wav"
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # Convert to WAV format (adjust based on your needs)
        with wave.open(filename, 'wb') as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(8000)  # 8kHz (Twilio's default)
            wav_file.writeframes(complete_audio)
        
        # Update call recording data
        if call_sid in call_recordings:
            call_recordings[call_sid]["local_audio_file"] = filename
        
        logger.info(f"Audio recording saved: {filename}")
        
    except Exception as e:
        logger.error(f"Error saving audio recording for call {call_sid}: {str(e)}")

# API endpoints for frontend
@app.get("/api/calls")
async def get_all_calls():
    """Get all call recordings and data"""
    return {"calls": call_recordings}

@app.get("/api/calls/{call_sid}")
async def get_call_details(call_sid: str):
    """Get details for a specific call"""
    if call_sid not in call_recordings:
        raise HTTPException(status_code=404, detail="Call not found")
    
    return {"call": call_recordings[call_sid]}

@app.get("/api/calls/{call_sid}/audio")
async def get_call_audio(call_sid: str):
    """Get audio file for a specific call"""
    if call_sid not in call_recordings:
        raise HTTPException(status_code=404, detail="Call not found")
    
    call_data = call_recordings[call_sid]
    if "local_audio_file" not in call_data:
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    # Return file path or URL (implement based on your storage solution)
    return {"audio_url": call_data["local_audio_file"]}

@app.post("/api/calls/initiate")
async def initiate_outbound_call(phone_number: str):
    """Initiate an outbound call"""
    try:
        call = twilio_client.calls.create(
            to=phone_number,
            from_=TWILIO_PHONE_NUMBER,
            url="https://your-domain.com/webhook/voice"
        )
        
        return {"call_sid": call.sid, "status": "initiated"}
        
    except Exception as e:
        logger.error(f"Error initiating outbound call: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to initiate call")

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.utcnow()}

if __name__ == "__main__":
    # Ensure recordings directory exists
    os.makedirs("recordings", exist_ok=True)
    
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )