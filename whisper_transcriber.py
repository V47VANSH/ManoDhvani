import whisper
from utils.setup_ffmpeg import ensure_ffmpeg
import librosa
import numpy as np
import speech_recognition as sr
recognizer = sr.Recognizer()
import tempfile
from pydub import AudioSegment
import os


ensure_ffmpeg()

model = whisper.load_model("tiny.en")    # much faster, English-only

def transcribe_audio(file_path):
    # try:
    #     # Load audio and check for silence
    #     audio, sr = librosa.load(file_path, sr=16000)
        
    #     # Check if audio has sufficient energy (not silence)
    #     rms = np.sqrt(np.mean(audio**2))
    #     print(f"Audio RMS energy: {rms}")
        
    #     # Reduced threshold for silence detection
    #     if rms < 0.001:  # Much lower threshold
    #         print("Audio appears to be silence, skipping transcription")
    #         return ""
        
    #     # Check duration
    #     duration = len(audio) / sr
    #     print(f"Audio duration: {duration} seconds")
        
    #     # Process even very short audio
    #     if duration < 0.1:  # Less than 0.1 seconds
    #         print("Audio too short for transcription")
    #         return ""
        
    #     result = model.transcribe(file_path, fp16=False, language="en")
    #     transcript = result['text'].strip()
        
    #     print(f"Transcription result: '{transcript}'")
        
    #     # Reduced filtering - only filter obvious artifacts
    #     silence_indicators = ["Thank you.", "Thanks for watching!", "Bye."]
    #     if transcript in silence_indicators:
    #         print("Detected silence transcription artifact, returning empty")
    #         return ""
            
    #     return transcript
        tmp_wav = None
        if not file_path.lower().endswith(".wav"):
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_wav = tmp.name
            tmp.close()
            AudioSegment.from_file(file_path).export(tmp_wav, format="wav")
            src = tmp_wav
        else:
            src = file_path

        with sr.AudioFile(src) as source:
            audio_data = recognizer.record(source)
        try:
            transcript_text = recognizer.recognize_google(audio_data)
        except sr.UnknownValueError:
            print("Google Speech Recognition could not understand audio")
            transcript_text = ""
        except sr.RequestError as e:
            print(f"Could not request results from Google Speech Recognition service; {e}")
            transcript_text = ""
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try: os.unlink(tmp_wav)
                except: pass
        return transcript_text.strip()
        
    # except Exception as e:
    #     print(f"Transcription error: {e}")
    #     return ""
