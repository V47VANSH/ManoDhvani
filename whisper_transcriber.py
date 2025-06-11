import whisper
from utils.setup_ffmpeg import ensure_ffmpeg
import librosa
import numpy as np

ensure_ffmpeg()

model = whisper.load_model("medium")

def transcribe_audio(file_path):
    try:
        # Load audio and check for silence
        audio, sr = librosa.load(file_path, sr=16000)
        
        # Check if audio has sufficient energy (not silence)
        rms = np.sqrt(np.mean(audio**2))
        print(f"Audio RMS energy: {rms}")
        
        # Reduced threshold for silence detection
        if rms < 0.001:  # Much lower threshold
            print("Audio appears to be silence, skipping transcription")
            return ""
        
        # Check duration
        duration = len(audio) / sr
        print(f"Audio duration: {duration} seconds")
        
        # Process even very short audio
        if duration < 0.1:  # Less than 0.1 seconds
            print("Audio too short for transcription")
            return ""
        
        result = model.transcribe(file_path, fp16=False, language="en")
        transcript = result['text'].strip()
        
        print(f"Transcription result: '{transcript}'")
        
        # Reduced filtering - only filter obvious artifacts
        silence_indicators = ["Thank you.", "Thanks for watching!", "Bye."]
        if transcript in silence_indicators:
            print("Detected silence transcription artifact, returning empty")
            return ""
            
        return transcript
        
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""
