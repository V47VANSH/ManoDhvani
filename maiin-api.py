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
        # normalize timestamp
        ts = result.get("timestamp")
        if callable(ts):
            ts = ts()
        if isinstance(ts, datetime):
            ts = ts.isoformat()
        result["timestamp"] = ts
        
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

