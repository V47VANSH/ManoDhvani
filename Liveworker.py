import whisper
import pyaudio
from whisper_transcriber import transcribe_audio
from whisper_transcriber import convert_audio_to_array
from components.emotion_classifier import classify_emotion
from emotion_classipfication import prediction_classification
import numpy as np
import tempfile
import wave
import json
import os
from datetime import datetime
import speech_recognition as sr
from pydub import AudioSegment
from test_final import predict_emotion

from config import settings

recognizer = sr.Recognizer()
# text = recognizer.recognize_google(audio)

# Load Whisper model (only when needed)
_model = None

def get_whisper_model():
    global _model
    if _model is None:
        _model = whisper.load_model(settings.whisper_model)
    return _model

# Audio stream config
CHUNK = 4096  # Number of audio frames per buffer
FORMAT = pyaudio.paInt16  # 16-bit audio
CHANNELS = 1  # Mono
RATE = 16000  # Whisper model prefers 16000 Hz

def start_live_recording():
    """Start live recording - only call this when you want to run the live recording"""
    # Initialize pyaudio
    p = pyaudio.PyAudio()

    # Open audio stream
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)

    print("🎤 Listening... Press Ctrl+C to stop.")

    try:
        while True:
            frames = []
            for _ in range(int(RATE / CHUNK * 5)):  # 2-second chunks
                data = stream.read(CHUNK)
                frames.append(data)

            # Save chunk to temporary WAV file with proper handling
            temp_file = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
                    temp_file_path = tmpfile.name
                
                # Create wave file properly
                with wave.open(temp_file_path, 'wb') as wf:
                    wf.setnchannels(CHANNELS)
                    wf.setsampwidth(p.get_sample_size(FORMAT))
                    wf.setframerate(RATE)
                    wf.writeframes(b''.join(frames))

                # Transcribe audio
                # model = get_whisper_model()
                # transcripted_text = model.transcribe(temp_file)
                transcripted_text = transcribe_audio(temp_file_path)
                print("📝 Transcript:", transcripted_text)
                
                # Convert frames to audio bytes for emotion classification
                audio_bytes = b''.join(frames)
                emotion, confidence, emotion_probs = classify_emotion(audio_bytes, filename=None)
                # emotion, confidence, emotion_probs = prediction_classification(temp_file_path)
                print("😊 Emotion:", emotion, f"({confidence:.2f})")
                
            finally:
                # Clean up temp file
                if temp_file and os.path.exists(temp_file):
                    try:
                        os.unlink(temp_file)
                    except (PermissionError, OSError):
                        pass

    except KeyboardInterrupt:
        print("🛑 Stopped.")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        # Transcribe
        model = get_whisper_model()
        transcripted_text = model.transcribe(temp_file)

        # Emotion analysis
        audio_bytes = b''.join(frames)
        emotion, confidence, emotion_probs = classify_emotion(audio_bytes, filename=None)

        return {
            "transcript": transcripted_text["text"],
            "emotion": emotion,
            "confidence": confidence,
            "emotion_probs": emotion_probs
        }

    # finally:
    #     if temp_file and os.path.exists(temp_file):
    #         try:
    #             os.unlink(temp_file)
    #         except Exception:
    #             pass


def process_audio_file_with_live_worker(audio_file_path: str, call_sid: str = None):
    """Process audio file using live worker functionality"""
    try:
        print(f"Starting to process audio file: {audio_file_path}")
        
        # Validate file exists and has content
        if not os.path.exists(audio_file_path):
            print(f"Audio file not found: {audio_file_path}")
            return None
            
        file_size = os.path.getsize(audio_file_path)
        print(f"Audio file size: {file_size} bytes")
        
        if file_size < 1000:  # Less than 1KB
            print(f"Audio file too small: {file_size} bytes")
            return None
        
        # Transcribe audio with error handling and optimized settings
        try:
            print("Calling transcribe_audio...")
            # ensure WAV format for recognizer
            # tmp_wav = None
            # if not audio_file_path.lower().endswith(".wav"):
            #     tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            #     tmp_wav = tmp.name
            #     tmp.close()
            #     AudioSegment.from_file(audio_file_path).export(tmp_wav, format="wav")
            #     src = tmp_wav
            # else:
            #     src = audio_file_path

            # with sr.AudioFile(src) as source:
            #     audio_data = recognizer.record(source)
            # transcript_text = recognizer.recognize_google(audio_data)
            y , sr = convert_audio_to_array(audio_file_path)
            transcript_text = transcribe_audio(y , sr)
            # transcript_text = "hello world"  # Placeholder for actual transcription logi
            print(f"Transcription completed. Result: '{transcript_text}'")

            # cleanup temp WAV
            # if tmp_wav and os.path.exists(tmp_wav):
            #     try: os.unlink(tmp_wav)
            #     except: pass

            if not transcript_text.strip():
                print("Transcript is empty or whitespace only")
                return None
                
        except Exception as e:
            print(f"Transcription error: {str(e)}")
            return None
        
        # Read audio file for emotion classification with proper error handling
        try:
            print("Starting emotion classification...")
            with open(audio_file_path, 'rb') as f:
                audio_bytes = f.read()
            
            # Classify emotion
            # emotion, confidence, emotion_probs = classify_emotion(audio_bytes, filename=os.path.basename(audio_file_path))
            # y , sr = convert_audio_to_array(audio_file_path)
            # emotion, confidence, emotion_probs = prediction_classification(y , sr)
            emotion, confidence, emotion_probs = predict_emotion(audio_file_path)
            print(f"Emotion classification completed: {emotion} ({confidence})")
            
        except Exception as e:
            print(f"Emotion classification error: {str(e)}")
            emotion = "neutral"
            confidence = 0.5
            emotion_probs = {"neutral": 0.5}
        
        result = {
            "timestamp": datetime.now,
            "call_sid": call_sid,
            "transcript": transcript_text,
            "emotion": emotion,
            "confidence": confidence,
            "emotion_probs": emotion_probs,
            "audio_file": audio_file_path
        }
        
        print(f"Returning result: {result}")
        return result
        
    except Exception as e:
        print(f"Error processing audio file: {str(e)}")
        import traceback
        traceback.print_exc()
        return None
def new_function(y , sr):
    """Placeholder for new functionality"""
    # print("This is a placeholder function for future enhancements.")
    transcript_text = transcribe_audio(y , sr)
    emotion, confidence, emotion_probs = prediction_classification(y , sr)
    print(f"Emotion classification completed: {emotion} ({confidence})")
    result = {
            "timestamp": datetime.now,
            # "call_sid": call_sid,
            "transcript": transcript_text,
            "emotion": emotion,
            "confidence": confidence,
            "emotion_probs": emotion_probs,
            # "audio_file": audio_file_path
        }
        
    print(f"Returning result: {result}")
    return result

def save_live_worker_result(result: dict, output_dir: str = "results"):
    """Save live worker result to file"""
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        call_sid = result.get("call_sid", "unknown")
        filename = f"{output_dir}/{call_sid}_live_analysis.json"
        
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"✅ Results saved to: {filename}")
        return filename
        
    except Exception as e:
        print(f"Error saving results: {str(e)}")
        return None

# Only run the live recording if this file is executed directly
if __name__ == "__main__":
    start_live_recording()