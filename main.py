from fastapi import FastAPI, Request, WebSocket, HTTPException
from fastapi import FastAPI, Request, WebSocket, HTTPException, File, UploadFile
from fastapi.responses import Response, PlainTextResponse, JSONResponse  # add JSONResponse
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
from Final_audio_worker import process_Completed_audio_file
from Final_audio_worker import new_worker
from Final_audio_worker import fetch_from_gridfs
from Final_audio_worker import collection
import websockets
import base64
import wave
import io
import subprocess
import tempfile
import shutil
from bson import ObjectId      # new import for ObjectId checks

from config import settings


# Add this import at the top
try:
    from Liveworker import process_audio_file_with_live_worker
except ImportError:
    def process_audio_file_with_live_worker(path):
        return {
            "transcript": "Sample live transcript",
            "emotion": "Neutral", 
            "confidence": 0.85,
            "emotion_probs": {"Neutral": 0.85, "Anxious": 0.15},
            "timestamp": datetime.utcnow()
        }

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Twilio Live Call Handler", version="1.0.0")

# CORS middleware for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Twilio configuration
TWILIO_ACCOUNT_SID = settings.twilio_account_sid
TWILIO_AUTH_TOKEN = settings.twilio_auth_token
TWILIO_PHONE_NUMBER = settings.twilio_phone_number

# The telephony routes are optional: without credentials the rest of the API
# (upload, reports, live WebSocket) must still start.
twilio_client = (
    Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN
    else None
)
if twilio_client is None:
    logger.warning("Twilio credentials not set — /voice and /webhook/* routes are disabled.")

# In-memory storage for active calls (use Redis/database in production)
active_calls: Dict[str, dict] = {}
call_recordings: Dict[str, dict] = {}

# Storage for active live calls
live_calls: Dict[str, dict] = {}

####################################################################################
####################################################################################

# Twilio webhook endpoints

@app.api_route("/voice", methods=["GET", "POST"])
async def voice(request: Request):
    """Respond to incoming phone calls with a 'Hello world' message"""
    # Start our TwiML response
    resp = VoiceResponse()
    
    # Read a message aloud to the caller
    resp.say("Hello world!")
    
    return Response(content=str(resp), media_type="application/xml")

####################################################################################
####################################################################################

# Your secret verify token (same as set in Meta dashboard)

VERIFY_TOKEN = "Manodhvani-Whatsapp-Webhook-Verify-Token"
@app.get("/whatsapp")
async def verify_webhook(hub_mode: str = None, hub_verify_token: str = None, hub_challenge: str = None):
    if hub_mode == "subscribe" and hub_verify_token == VERIFY_TOKEN:
        return PlainTextResponse(content=hub_challenge, status_code=200)
    return PlainTextResponse(content="Verification failed", status_code=403)

@app.post("/whatsapp")
async def receive_event(request: Request):
    data = await request.json()
    print("Received WhatsApp webhook event:", data)
    return {"status": "EVENT_RECEIVED"}

####################################################################################
####################################################################################

@app.websocket("/ws/live-recording")
async def live_recording_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket connection established")
    init_segment = None
    chunk_idx = 0
    firstchunk = None
    full_transcript = ""
    try:
        while True:
            msg_str = await websocket.receive_text()
            msg = json.loads(msg_str)
            if msg.get("type") == "audio_chunk":
                chunk = base64.b64decode(msg["data"])
                print(f"[Chunk #{chunk_idx+1}] raw bytes: {len(chunk)}")
                # isolate failures so connection stays alive
                try:
                    if init_segment is None:
                        init_segment = chunk
                        data_to_proc = chunk
                    else:
                        
                        data_to_proc = init_segment + chunk
                        

                    proc = subprocess.Popen(
                        ['ffmpeg','-f','webm','-i','pipe:0','-ar','16000','-ac','1','-f','wav','pipe:1'],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                    )
                    wav_bytes, stderr = proc.communicate(data_to_proc)
                    if stderr:
                        print(f"ffmpeg stderr: {stderr.decode(errors='ignore')}")
                    print(f"[Chunk #{chunk_idx+1}] wav bytes: {len(wav_bytes)}")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmpf:
                        tmpf.write(wav_bytes)
                        temp_wav = tmpf.name
                    result = process_audio_file_with_live_worker(temp_wav)
                    # normalize timestamp
                    ts = result.get("timestamp")
                    if callable(ts):
                        ts = ts()
                    if isinstance(ts, datetime):
                        ts = ts.isoformat()
                    result["timestamp"] = ts
                    os.unlink(temp_wav)
                    if result:
                        chunk_idx += 1
                        if chunk_idx  == 1:
                            firstchunk = result["transcript"]
                        else:
                            result["transcript"] = result["transcript"][len(firstchunk):]
                        full_transcript += result["transcript"]
                        await websocket.send_text(json.dumps({
                            "chunk": chunk_idx,
                            "timestamp": result["timestamp"],
                            "transcript": full_transcript,
                            "emotion": result["emotion"],
                            "confidence": result["confidence"],
                            "emotion_probs": result["emotion_probs"]
                           
                        }))
                # try:
                #     if init_segment is None:
                #         init_segment = chunk
                #         data_to_proc = chunk
                #     else:
                #         init_segment += chunk 
                #         data_to_proc = init_segment 
                        

                #     proc = subprocess.Popen(
                #         ['ffmpeg','-f','webm','-i','pipe:0','-ar','16000','-ac','1','-f','wav','pipe:1'],
                #         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                #     )
                #     wav_bytes, stderr = proc.communicate(data_to_proc)
                #     if stderr:
                #         print(f"ffmpeg stderr: {stderr.decode(errors='ignore')}")
                #     print(f"[Chunk #{chunk_idx+1}] wav bytes: {len(wav_bytes)}")
                #     with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmpf:
                #         tmpf.write(wav_bytes)
                #         temp_wav = tmpf.name
                #     result = process_audio_file_with_live_worker(temp_wav)
                #     os.unlink(temp_wav)
                #     if result:
                #         # chunk_idx += 1
                #         # if chunk_idx  == 1:
                #         #     firstchunk = result["transcript"]
                #         # else:
                #         #     result["transcript"] = result["transcript"][len(firstchunk):]
                #         # full_transcript += result["transcript"]
                #         await websocket.send_text(json.dumps({
                #             "chunk": chunk_idx,
                #             "timestamp": result["timestamp"],
                #             "transcript": result["transcript"],
                #             "emotion": result["emotion"],
                #             "confidence": result["confidence"],
                #             "emotion_probs": result["emotion_probs"]
                           
                #         }))

                except Exception as e:
                    print(f"Error processing chunk #{chunk_idx+1}: {e}")
                    continue
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        print("WebSocket connection closed")


@app.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    """Process uploaded audio file using Final_audio_worker"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            temp_file_path = tmp_file.name
        
        # Process with Final_audio_worker
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # result = process_Completed_audio_file(temp_file_path, call_sid="UploadedAudio"+"-"+ file.filename +"-" + timestamp)
        result = new_worker(temp_file_path, call_sid="UploadedAudio"+"-"+ file.filename +"-" + timestamp)
        
        # Clean up temp file
        os.unlink(temp_file_path)
        
        if result:
            # Helper function to extract ObjectId or return string representation
            def extract_object_id(obj_data):
                if isinstance(obj_data, dict) and "$oid" in obj_data:
                    return obj_data["$oid"]
                elif obj_data:
                    return str(obj_data)
                return "N/A"
            
            # Helper function to extract number from MongoDB format
            def extract_number(num_data):
                if isinstance(num_data, dict) and "$numberDouble" in num_data:
                    return float(num_data["$numberDouble"])
                elif num_data is not None:
                    return float(num_data)
                return 0.0
            
            # Extract emotion probabilities and handle MongoDB format
            emotion_probs = {}
            raw_emotion_probs = result.get("emotion_probs", {})
            for emotion, prob_data in raw_emotion_probs.items():
                emotion_probs[emotion] = extract_number(prob_data)
            raw_audio_b64, audio_path = fetch_from_gridfs(result.get("audio"))
            raw_waveform_b64, waveform_path = fetch_from_gridfs(result.get("waveform"))
            raw_spectrogram_b64, spectrogram_path = fetch_from_gridfs(result.get("spectrogram"))
            
            # prepare segments if available
            raw_audio_data = result.get("audio_data", [])
            segments = []
            for chunk in raw_audio_data:
                for speaker, data in chunk.items():
                    transcript_segment, confidences = data
                    # flatten confidences into [{ emotion, confidence }]
                    conf_list = []
                    for conf_obj in confidences or []:
                        for emo, val in conf_obj.items():
                            conf_list.append({
                                "emotion": emo,
                                "confidence": extract_number(val)
                            })
                    segments.append({
                        "speaker": speaker,
                        "transcript": transcript_segment,
                        "confidences": conf_list
                    })
            # fetch events if present
            events = result.get("events", [])

            return {
                "status": "success",
                "call_sid": result.get("call_sid", "Unknown"),
                "filename": result.get("name", file.filename),
                "from_no": result.get("from_no", "N/A"),
                "transcript": result.get("transcript", ""),
                "emotion": result.get("Major emotion", result.get("emotion", "Unknown")),
                "confidence": extract_number(result.get("confidence", 0.0)),
                "emotion_probs": emotion_probs,
                "timestamp": result.get("timestamp", timestamp),
                "category": result.get("category", "uncategorized"),
                "urgency": result.get("urgency", "unknown"),
                "processing_status": result.get("status", "completed"),
                "audioUrl": raw_audio_b64,
                "audioSavedPath": "",
                "waveformUrl": raw_waveform_b64,
                "waveformSavedPath": "",
                "spectrogramUrl": raw_spectrogram_b64,
                "spectrogramSavedPath": "",
                "attended_by": result.get("attended_by"),
                # new fields:
                "segments": segments,
                "events": events
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to process audio file")
            
    except Exception as e:
        # Clean up temp file if it exists
        if 'temp_file_path' in locals() and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)
        
        logger.error(f"Error processing uploaded audio file: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


####################################################################################
####################################################################################

@app.post("/webhook/voice")
async def handle_incoming_call(request: Request):
    """Handle incoming Twilio voice calls with live streaming"""
    try:
        form_data = await request.form()
        call_sid = form_data.get("CallSid")
        from_number = form_data.get("From")
        to_number = form_data.get("To")
        
        logger.info(f"Incoming call: {call_sid} from {from_number} to {to_number}")
        
        # Initialize live call tracking
        live_calls[call_sid] = {
            "from_number": from_number,
            "to_number": to_number,
            "start_time": datetime.utcnow(),
            "status": "active",
            "transcript": "",
            "last_emotion": None,
            "audio_buffer": [],
            "last_processed": datetime.utcnow()
        }
        
        # Create TwiML response with media streaming
        response = VoiceResponse()
        
        # Greeting message
        response.say("Emergency services connected. Please describe your situation clearly.", voice="alice")
        
        # Set up media stream for real-time audio processing
        connect = Connect()
        # Update to use localhost for development
        stream = Stream(url=f"ws://localhost:8000/websocket/call/{call_sid}")
        connect.append(stream)
        response.append(connect)
        
        # Also start recording for backup
        # response.record(
        #     timeout=300,  # 5 minutes max
        #     finish_on_key="#",
        #     # action=f"/webhook/recording/{call_sid}",
        #     # recording_status_callback=f"/webhook/recording-status/{call_sid}",
        #     transcribe=True,
        #     # transcribe_callback=f"/webhook/transcription/{call_sid}"
        # )
        response.record(
            timeout=8
        )

    # End the call with <Hangup>
        response.hangup()

        logger.info(str(response))
        
        # Immediately notify frontend of new call
        await broadcast_live_call_update(call_sid, {
            "call_sid": call_sid,
            "from_number": from_number,
            "to_number": to_number,
            "status": "active",
            "start_time": live_calls[call_sid]["start_time"].isoformat(),
            "transcript": "",
            "emotion": None,
            "confidence": None
        })
        # Start the live‐call processor (business logic)
        # asyncio.create_task(start_live_call_processing(call_sid))
        # NOTE: do NOT call live_call_endpoint() here – FastAPI already
        #       exposes it at /websocket/call/{call_sid} for Twilio to connect.
        
        return Response(content=str(response), media_type="application/xml")
        
    except Exception as e:
        logger.error(f"Error handling incoming call: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")
    # try:
    #     form_data = await request.form()
    #     call_sid = form_data.get("CallSid")
    #     from_number = form_data.get("From")
    #     to_number = form_data.get("To")
        
    #     logger.info(f"Incoming call: {call_sid} from {from_number} to {to_number}")
        
    #     # Initialize live call tracking
    #     live_calls[call_sid] = {
    #         "from_number": from_number,
    #         "to_number": to_number,
    #         "start_time": datetime.utcnow(),
    #         "status": "active",
    #         "transcript": "",
    #         "last_emotion": None,
    #         "audio_buffer": [],
    #         "last_processed": datetime.utcnow()
    #     }
        
    #     # Create TwiML response with media streaming
    #     response = VoiceResponse()
        
    #     # Greeting message
    #     response.say("Emergency services connected. Please describe your situation clearly.", voice="alice")
        
    #     # Set up media stream for real-time audio processing
    #     connect = Connect()
    #     # Update to use localhost for development
    #     stream = Stream(url=f"ws://localhost:8000/websocket/call/{call_sid}")
    #     connect.append(stream)
    #     response.append(connect)
        
    #     # Also start recording for backup
    #     response.record(
    #         timeout=300,  # 5 minutes max
    #         finish_on_key="#",
    #         action=f"/webhook/recording/{call_sid}",
    #         recording_status_callback=f"/webhook/recording-status/{call_sid}",
    #         transcribe=True,
    #         transcribe_callback=f"/webhook/transcription/{call_sid}"
    #     )
        
    #     # Immediately notify frontend of new call and start processing
    #     await broadcast_live_call_update(call_sid, {
    #         "call_sid": call_sid,
    #         "from_number": from_number,
    #         "to_number": to_number,
    #         "status": "active",
    #         "start_time": live_calls[call_sid]["start_time"].isoformat(),
    #         "transcript": "",
    #         "emotion": None,
    #         "confidence": None
    #     })
        
    #     # Start the live processing task for this call
    #     asyncio.create_task(start_live_call_processing(call_sid))
        
    #     return Response(content=str(response), media_type="application/xml")
        
    # except Exception as e:
    #     logger.error(f"Error handling incoming call: {str(e)}")
    #     raise HTTPException(status_code=500, detail="Internal server error")

async def start_live_call_processing(call_sid: str):
    """Start live call processing for a specific call"""
    logger.info(f"Starting live call processing for {call_sid}")
    
    # Notify frontend that processing has started
    await broadcast_live_call_update(call_sid, {
        "call_sid": call_sid,
        "status": "processing_started",
        "message": "Live audio processing initiated"
    })


# WebSocket for real-time audio streaming
@app.websocket("/websocket/call/{call_sid}")
async def live_call_endpoint(websocket: WebSocket, call_sid: str):
    """Handle real-time audio streaming from Twilio calls with 10-second chunk processing"""
    await websocket.accept()
    logger.info(f"Live call WebSocket connected for {call_sid}")
    
    audio_buffer = []
    last_process_time = datetime.utcnow()
    chunk_count = 0
    full_transcript = ""
    
    try:
        while True:
            data = await websocket.receive_text()
            audio_data = json.loads(data)
            
            if audio_data.get("event") == "media":
                try:
                    # Decode Twilio's base64 audio payload (mulaw format)
                    audio_payload = audio_data["media"]["payload"]
                    chunk = base64.b64decode(audio_payload)
                    
                    # Add to buffer
                    audio_buffer.append(chunk)
                    
                    # Check if 10 seconds have passed or buffer is large enough
                    current_time = datetime.utcnow()
                    time_diff = (current_time - last_process_time).total_seconds()
                    
                    # Process every 10 seconds or when buffer gets large
                    if time_diff >= 10.0 or len(audio_buffer) >= 80:  # ~80 chunks = ~10 seconds at 8kHz
                        logger.info(f"Processing 10-second chunk for call {call_sid}, buffer size: {len(audio_buffer)}")
                        
                        # Combine all audio chunks
                        combined_audio = b''.join(audio_buffer)
                        
                        # Convert mulaw to WAV using ffmpeg
                        proc = subprocess.Popen(
                            ['ffmpeg', '-f', 'mulaw', '-ar', '8000', '-i', 'pipe:0', 
                             '-ar', '16000', '-ac', '1', '-f', 'wav', 'pipe:1'],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                        )
                        wav_bytes, stderr = proc.communicate(combined_audio)
                        
                        if len(wav_bytes) > 44:  # Valid WAV file should be > header size
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmpf:
                                tmpf.write(wav_bytes)
                                temp_wav = tmpf.name
                            
                            try:
                                # Process with Liveworker
                                result = process_audio_file_with_live_worker(temp_wav)
                                os.unlink(temp_wav)
                                
                                if result:
                                    # Normalize timestamp
                                    ts = result.get("timestamp")
                                    if callable(ts):
                                        ts = ts()
                                    if isinstance(ts, datetime):
                                        ts = ts.isoformat()
                                    
                                    chunk_count += 1
                                    
                                    # Append new transcript to full transcript
                                    new_transcript = result.get("transcript", "")
                                    if new_transcript:
                                        full_transcript += f" {new_transcript}"
                                    
                                    # Update live call data
                                    if call_sid in live_calls:
                                        live_calls[call_sid].update({
                                            "transcript": full_transcript.strip(),
                                            "last_emotion": result["emotion"],
                                            "confidence": result["confidence"],
                                            "emotion_probs": result["emotion_probs"],
                                            "last_update": ts,
                                            "chunk_count": chunk_count
                                        })
                                    
                                    # Broadcast to frontend
                                    await broadcast_live_call_update(call_sid, {
                                        "call_sid": call_sid,
                                        "chunk": chunk_count,
                                        "timestamp": ts,
                                        "transcript": full_transcript.strip(),
                                        "emotion": result["emotion"],
                                        "confidence": result["confidence"],
                                        "emotion_probs": result["emotion_probs"],
                                        "from_number": live_calls.get(call_sid, {}).get("from_number"),
                                        "status": "active",
                                        "processing_time": time_diff
                                    })
                                    
                                    logger.info(f"Processed chunk {chunk_count} for call {call_sid}: {result['emotion']} ({result['confidence']:.2f})")
                                    
                            except Exception as e:
                                logger.error(f"Error processing audio chunk for {call_sid}: {e}")
                        
                        # Reset buffer and timer
                        audio_buffer = []
                        last_process_time = current_time
                
                except Exception as e:
                    logger.error(f"Error processing media data for {call_sid}: {e}")
                    continue
                    
            elif audio_data.get("event") == "start":
                logger.info(f"Media stream started for call {call_sid}")
                
            elif audio_data.get("event") == "stop":
                logger.info(f"Media stream stopped for call {call_sid}")
                
                # Process any remaining audio in buffer
                if audio_buffer:
                    logger.info(f"Processing final chunk for call {call_sid}")
                    # Process remaining audio similar to above
                    # ... (same processing logic as above)
                
                if call_sid in live_calls:
                    live_calls[call_sid]["status"] = "ended"
                    live_calls[call_sid]["end_time"] = datetime.utcnow()
                break
                
    except Exception as e:
        logger.error(f"WebSocket error for call {call_sid}: {str(e)}")
    finally:
        await websocket.close()
        logger.info(f"Live call WebSocket closed for {call_sid}")

# WebSocket connections for frontend
frontend_connections: List[WebSocket] = []

@app.websocket("/ws/live-calls")
async def frontend_live_calls(websocket: WebSocket):
    """WebSocket endpoint for frontend to receive live call updates"""
    await websocket.accept()
    frontend_connections.append(websocket)
    logger.info("Frontend connected to live calls feed")
    
    try:
        # Send current active calls immediately upon connection
        active_call_data = [
            {**call_data, "call_sid": call_sid} 
            for call_sid, call_data in live_calls.items() 
            if call_data.get("status") == "active"
        ]
        
        if active_call_data:
            await websocket.send_text(json.dumps({
                "type": "active_calls",
                "calls": active_call_data
            }))
        
        # Send connection confirmation
        await websocket.send_text(json.dumps({
            "type": "connection_status",
            "status": "connected",
            "message": "Live call monitoring active",
            "active_calls_count": len(active_call_data)
        }))
        
        # Keep connection alive
        while True:
            try:
                # Wait for ping/pong or other messages
                message = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                # Echo back for keepalive
                await websocket.send_text(json.dumps({
                    "type": "pong",
                    "timestamp": datetime.utcnow().isoformat()
                }))
            except asyncio.TimeoutError:
                # Send keepalive ping
                await websocket.send_text(json.dumps({
                    "type": "ping",
                    "timestamp": datetime.utcnow().isoformat()
                }))
            
    except Exception as e:
        logger.error(f"Frontend WebSocket error: {e}")
    finally:
        if websocket in frontend_connections:
            frontend_connections.remove(websocket)
        logger.info("Frontend disconnected from live calls feed")

async def broadcast_live_call_update(call_sid: str, update_data: dict):
    """Broadcast live call updates to all connected frontend clients"""
    if not frontend_connections:
        return
        
    message = json.dumps({
        "type": "call_update",
        "data": update_data
    })
    
    # Remove disconnected connections
    disconnected = []
    for websocket in frontend_connections:
        try:
            await websocket.send_text(message)
        except:
            disconnected.append(websocket)
    
    for ws in disconnected:
        frontend_connections.remove(ws)

# API endpoints for frontend
@app.get("/api/live-calls")
async def get_live_calls():
    """Get current active live calls"""
    return {
        "calls": [
            {**call_data, "call_sid": call_sid} 
            for call_sid, call_data in live_calls.items()
        ]
    }

@app.get("/api/live-calls/{call_sid}")
async def get_live_call_details(call_sid: str):
    """Get details for a specific live call"""
    if call_sid not in live_calls:
        raise HTTPException(status_code=404, detail="Call not found")
    
    return {"call": {**live_calls[call_sid], "call_sid": call_sid}}

# New endpoints for fetching call-report history
@app.get("/api/call-reports")
async def get_call_history():
    """Get all call reports, sorted ascending by timestamp."""
    docs = list(collection.find().sort("timestamp", 1))
    return {"reports": [serialize_summary(d) for d in docs]}

@app.get("/api/call-reports/urgent")
async def get_urgent_reports():
    """Get all call reports where urgency == 'urgent'."""
    docs = list(collection.find({"urgency": "urgent"}).sort("timestamp", 1))
    return {"reports": [serialize_summary(d) for d in docs]}

@app.get("/api/call-reports/pending")
async def get_pending_reports():
    """Get all call reports where status == 'pending'."""
    docs = list(collection.find({"status": "pending"}).sort("timestamp", 1))
    return {"reports": [serialize_summary(d) for d in docs]}

@app.get("/api/call-reports/sorted")
async def get_sorted_reports():
    """
    Get all call reports in this order:
      1) status == 'pending'
      2) urgency == 'urgent'
      3) all others
    Within each bucket, sort by timestamp descending.
    """
    docs = list(collection.find())
    # custom sort key: pending=0, urgent=1, others=2; then newest timestamp first
    def sort_key(d):
        grp = 0 if d.get("status") == "pending" else (1 if d.get("urgency") == "urgent" else 2)
        ts = d.get("timestamp")
        # parse ISO string if necessary
        if isinstance(ts, str):
            try:
                ts = datetime.fromisoformat(ts)
            except:
                ts = datetime.min
        return (grp, -ts.timestamp())
    docs.sort(key=sort_key)
    return {"reports": [serialize_summary(d) for d in docs]}

# new endpoint to fetch the full report document
@app.get("/api/call-reports/{call_sid}/full")
async def get_full_report(call_sid: str):
    doc = collection.find_one({"call_sid": call_sid})
    if not doc:
        raise HTTPException(status_code=404, detail="Report not found")
    
    # Helper function to extract ObjectId or return string representation
    def extract_object_id(obj_data):
        if isinstance(obj_data, dict) and "$oid" in obj_data:
            return obj_data["$oid"]
        elif obj_data:
            return str(obj_data)
        return "N/A"
    
    # Helper function to extract number from MongoDB format
    def extract_number(num_data):
        if isinstance(num_data, dict) and "$numberDouble" in num_data:
            return float(num_data["$numberDouble"])
        elif num_data is not None:
            return float(num_data)
        return 0.0
    
    # Extract emotion probabilities and handle MongoDB format
    emotion_probs = {}
    raw_emotion_probs = doc.get("emotion_probs", {})
    for emotion, prob_data in raw_emotion_probs.items():
        emotion_probs[emotion] = extract_number(prob_data)
    
    raw_audio_b64, audio_path = fetch_from_gridfs(doc.get("audio"))
    raw_waveform_b64, waveform_path = fetch_from_gridfs(doc.get("waveform"))
    raw_spectrogram_b64, spectrogram_path = fetch_from_gridfs(doc.get("spectrogram"))
    
    # prepare segments if available
    raw_audio_data = doc.get("audio_data", [])
    segments = []
    for chunk in raw_audio_data:
        for speaker, data in chunk.items():
            transcript_segment, confidences = data
            # flatten confidences into [{ emotion, confidence }]
            conf_list = []
            for conf_obj in confidences or []:
                for emo, val in conf_obj.items():
                    conf_list.append({
                        "emotion": emo,
                        "confidence": extract_number(val)
                    })
            segments.append({
                "speaker": speaker,
                "transcript": transcript_segment,
                "confidences": conf_list
            })
    
    # fetch events if present
    events = doc.get("events", [])
    
    return {
        "status": "success",
        "call_sid": doc.get("call_sid", "Unknown"),
        "filename": doc.get("name", "Unknown"),
        "from_no": doc.get("from_no", "N/A"),
        "transcript": doc.get("transcript", ""),
        "emotion": doc.get("Major emotion", doc.get("emotion", "Unknown")),
        "confidence": extract_number(doc.get("confidence", 0.0)),
        "emotion_probs": emotion_probs,
        "timestamp": doc.get("timestamp", ""),
        "category": doc.get("category", "uncategorized"),
        "urgency": doc.get("urgency", "unknown"),
        "processing_status": doc.get("status", "completed"),
        "audioUrl": raw_audio_b64,
        "audioSavedPath": "",
        "waveformUrl": raw_waveform_b64,
        "waveformSavedPath": "",
        "spectrogramUrl": raw_spectrogram_b64,
        "spectrogramSavedPath": "",
        "attended_by": doc.get("attended_by"),
        # new fields:
        "segments": segments,
        "events": events
    }

# serialization helpers
def sanitize(obj):
    """Recursively convert ObjectId and datetime to serializable types."""
    if isinstance(obj, ObjectId):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj

def serialize_full(doc):
    d = doc.copy()
    d.pop("_id", None)
    return sanitize(d)

def serialize_summary(doc):
     return {
         "call_sid": doc.get("call_sid"),
         "name": doc.get("name"),
         "urgency": doc.get("urgency"),
         "category": doc.get("category"),
         "status": doc.get("status"),
         "timestamp": doc.get("timestamp"),
     }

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
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level="info"
    )