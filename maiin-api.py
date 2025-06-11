from fastapi import FastAPI, Request, WebSocket, HTTPException, File, UploadFile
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
import tempfile
import shutil
import subprocess
import librosa
from Liveworker import process_audio_file_with_live_worker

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

# @app.post("/testlive")
# async def test_live_call(request: Request):
#     """Test live call handling"""
    
# @app.post("/audio upload")
# async def test_live_call(request: Request):
#     """Test live call handling"""

@app.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    """Process uploaded audio file using Liveworker"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            temp_file_path = tmp_file.name
        
        # Process with Liveworker
        result = process_audio_file_with_live_worker(temp_file_path)
        
        # Clean up temp file
        os.unlink(temp_file_path)
        
        if result:
            return {
                "status": "success",
                "filename": file.filename,
                "transcript": result["transcript"],
                "emotion": result["emotion"],
                "confidence": result["confidence"],
                "emotion_probs": result["emotion_probs"],
                "timestamp": result["timestamp"]
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to process audio file")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.websocket("/ws/live-recording")
async def live_recording_endpoint(websocket: WebSocket):
    """Handle live audio streaming and processing"""
    await websocket.accept()
    print("WebSocket connection established")
    
    try:
        while True:
            try:
                # Receive audio chunk from frontend with timeout
                message = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                data = json.loads(message)
                
                if data.get("type") == "audio_chunk":
                    # Process audio chunk in background to avoid blocking
                    asyncio.create_task(process_audio_chunk(websocket, data))
                elif data.get("type") == "ping":
                    # Respond to ping to keep connection alive
                    await websocket.send_text(json.dumps({"type": "pong"}))
                    
            except asyncio.TimeoutError:
                # Send keepalive ping
                try:
                    await websocket.send_text(json.dumps({"type": "ping"}))
                except:
                    break
            except Exception as e:
                print(f"Error receiving message: {e}")
                break
                
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        print("WebSocket connection closed")

async def process_audio_chunk(websocket: WebSocket, data: dict):
    """Process audio chunk asynchronously"""
    try:
        # Decode base64 audio data
        audio_data = base64.b64decode(data["data"])
        audio_format = data.get("format", "audio/wav")  # default to wav

        # Skip processing if audio chunk is too small
        if len(audio_data) < 1000:
            return

        # Send ack to frontend
        try:
            await websocket.send_text(json.dumps({
                "type": "audio_received",
                "size": len(audio_data)
            }))
        except Exception as e:
            print(f"Could not send audio_received: {e}")

        temp_wav = None

        try:
            if audio_format == "audio/wav":
                # Save incoming audio to temp wav file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_input_file:
                    tmp_input_file.write(audio_data)
                    temp_wav = tmp_input_file.name
            else:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Live transcription only supported for audio/wav chunks. Please use a browser that supports audio/wav for MediaRecorder.",
                    "timestamp": datetime.utcnow().isoformat()
                }))
                return

            # Process with Liveworker
            processing_result = process_audio_file_with_live_worker(temp_wav)

            if processing_result and processing_result["transcript"].strip():
                response = {
                    "type": "transcription_result",
                    "transcript": processing_result["transcript"],
                    "emotion": processing_result["emotion"],
                    "confidence": processing_result["confidence"],
                    "timestamp": datetime.utcnow().isoformat()
                }
                if websocket.client_state.name == "CONNECTED":
                    await websocket.send_text(json.dumps(response))

        except Exception as e:
            print(f"Audio processing error: {e}")
        finally:
            # Clean up temporary files
            if temp_wav and os.path.exists(temp_wav):
                try:
                    os.unlink(temp_wav)
                except (PermissionError, OSError) as e:
                    print(f"Warning: Could not delete {temp_wav}: {e}")

    except Exception as e:
        print(f"Chunk processing error: {e}")
        if websocket.client_state.name == "CONNECTED":
            try:
                error_response = {
                    "type": "error",
                    "message": f"Processing error: {str(e)}",
                    "timestamp": datetime.utcnow().isoformat()
                }
                await websocket.send_text(json.dumps(error_response))
            except:
                pass

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Twilio Live Call Handler API", "status": "running"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

