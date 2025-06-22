import whisper
from utils.setup_ffmpeg import ensure_ffmpeg
import librosa
import numpy as np
import speech_recognition as speech_rec
recognizer = speech_rec.Recognizer()
import tempfile
from pydub import AudioSegment
import os
import soundfile as sf

ensure_ffmpeg()

# model = whisper.load_model("large")
def load_raw_pcm_fast(filepath, sample_rate=16000, dtype=np.int16, channels=1, normalize=True):
    # Load raw PCM data
    raw_data = np.fromfile(filepath, dtype=dtype)

    # If stereo, reshape
    if channels == 2:
        raw_data = raw_data.reshape(-1, 2).T  # Shape (2, N)
    else:
        raw_data = raw_data.astype(np.float32) if normalize else raw_data

    # Normalize if int-based and requested
    if normalize and np.issubdtype(dtype, np.integer):
        max_val = np.iinfo(dtype).max
        raw_data = raw_data.astype(np.float32) / max_val

    return raw_data, sample_rate
def convert_audio_to_array(audio_path):
    """
    Convert any audio file to numpy array format using librosa
    Args:
        audio_path: path to audio file (webm, mp3, wav, etc.)
    Returns:
        tuple: (y, sr) - audio data as numpy array and sample rate
    """
    try:
        # librosa.load() supports more formats and handles resampling
        y, sr = librosa.load(audio_path, sr=None)  # sr=None preserves original sample rate
        return y, sr
    except Exception as e:
        print(f"Error loading audio file: {e}")
        return None, None

def transcribe_audio(y, sr):
    """
    Transcribe audio from numpy array data
    Args:
        y: audio data as numpy array
        sr: sample rate
    Returns:
        transcript text as string
    """
    try:
        # Create temporary wav file from audio data
        tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_wav_path = tmp_wav.name
        tmp_wav.close()
        
        # Write audio data to temporary file using soundfile (librosa.output.write_wav is deprecated)
        sf.write(tmp_wav_path, y, sr)
        
        # Use speech recognition on the temporary file
        with speech_rec.AudioFile(tmp_wav_path) as source:
            audio_data = recognizer.record(source)
        
        try:
            transcript_text = recognizer.recognize_google(audio_data)
        except speech_rec.UnknownValueError:
            print("Google Speech Recognition could not understand audio")
            transcript_text = ""
        except speech_rec.RequestError as e:
            print(f"Could not request results from Google Speech Recognition service; {e}")
            transcript_text = ""
        
        return transcript_text.strip()
        
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""
    finally:
        # Clean up temporary file
        if 'tmp_wav_path' in locals() and os.path.exists(tmp_wav_path):
            try: 
                os.unlink(tmp_wav_path)
            except: 
                pass
###########################################################################
###########################################################################

# ensure_ffmpeg()

# model = whisper.load_model("base")

# def transcribe_audio(file_path):
#     # try:
#     #     # Load audio and check for silence
#     #     audio, sr = librosa.load(file_path, sr=16000)
        
#     #     # Check if audio has sufficient energy (not silence)
#     #     rms = np.sqrt(np.mean(audio**2))
#     #     print(f"Audio RMS energy: {rms}")
        
#     #     # Reduced threshold for silence detection
#     #     if rms < 0.001:  # Much lower threshold
#     #         print("Audio appears to be silence, skipping transcription")
#     #         return ""
        
#     #     # Check duration
#     #     duration = len(audio) / sr
#     #     print(f"Audio duration: {duration} seconds")
        
#     #     # Process even very short audio
#     #     if duration < 0.1:  # Less than 0.1 seconds
#     #         print("Audio too short for transcription")
#     #         return ""
        
#     #     result = model.transcribe(file_path, fp16=False, language="en")
#     #     transcript = result['text'].strip()
        
#     #     print(f"Transcription result: '{transcript}'")
        
#     #     # Reduced filtering - only filter obvious artifacts
#     #     silence_indicators = ["Thank you.", "Thanks for watching!", "Bye."]
#     #     if transcript in silence_indicators:
#     #         print("Detected silence transcription artifact, returning empty")
#     #         return ""
            
#     #     return transcript
#         tmp_wav = None
#         if not file_path.lower().endswith(".wav"):
#             tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
#             tmp_wav = tmp.name
#             tmp.close()
#             AudioSegment.from_file(file_path).export(tmp_wav, format="wav")
#             src = tmp_wav
#         else:
#             src = file_path

#         with sr.AudioFile(src) as source:
#             audio_data = recognizer.record(source)
#         try:
#             transcript_text = recognizer.recognize_google(audio_data)
#         except sr.UnknownValueError:
#             print("Google Speech Recognition could not understand audio")
#             transcript_text = ""
#         except sr.RequestError as e:
#             print(f"Could not request results from Google Speech Recognition service; {e}")
#             transcript_text = ""
#         finally:
#             if tmp_wav and os.path.exists(tmp_wav):
#                 try: os.unlink(tmp_wav)
#                 except: pass
#         return transcript_text.strip()
        
#     # except Exception as e:
#     #     print(f"Transcription error: {e}")
#     #     return ""


# deepkey=""

# def transcribe_audio(y, sr):
#     """
#     Transcribe audio from numpy array data using Deepgram
#     Args:
#         y: audio data as numpy array
#         sr: sample rate
#     Returns:
#         transcript text as string
#     """
#     import tempfile
#     import soundfile as sf
    
#     try:
#         # Create temporary wav file from audio data
#         tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
#         tmp_wav_path = tmp_wav.name
#         tmp_wav.close()
        
#         # Write audio data to temporary file
#         sf.write(tmp_wav_path, y, sr)
        
#         # Use Deepgram to transcribe the temporary file
#         deepgram = DeepgramClient(deepkey)
#         with open(tmp_wav_path, "rb") as file:
#             buffer_data = file.read()
        
#         payload: FileSource = {
#             "buffer": buffer_data,
#         }
        
#         options = PrerecordedOptions(
#             model="nova-3",
#             smart_format=True,
#         )
        
#         response = deepgram.listen.rest.v("1").transcribe_file(payload, options)
#         print(f"Deepgram response: {response}")
#         print(f"Response type: {response.results.channels[0]}")
#         transcript = response.results.channels[0].alternatives[0].transcript
        
#         return transcript.strip()
        
#     except Exception as e:
#         print(f"Transcription error: {e}")
#         return ""
#     finally:
#         # Clean up temporary file
#         if 'tmp_wav_path' in locals() and os.path.exists(tmp_wav_path):
#             try: 
#                 os.unlink(tmp_wav_path)
#             except: 
#                 pass

# def convert_audio_to_array(audio_path):
#     AUDIO_FILE = audio_path
#     deepgram = DeepgramClient(deepkey)
#     with open(AUDIO_FILE, "rb") as file:
#         buffer_data = file.read()
#     payload: FileSource = {
#         "buffer": buffer_data,
#     }
#     #STEP 2: Configure Deepgram options for audio analysis
#     options = PrerecordedOptions(
#         model="nova-3",
#         smart_format=True,
#     )
#     # STEP 3: Call the transcribe_file method with the text payload and options
#     response = deepgram.listen.rest.v("1").transcribe_file(payload, options)
    
    
#     # Extract the transcript from the response
#     transcript = response.results.channels[0].alternatives[0].transcript
#     return transcript

   

# if __name__ == "__main__":
#     logging.basicConfig(level=logging.INFO)
#     verboselogs.install()
#     logging.getLogger("deepgram").setLevel(logging.DEBUG)

#     # Example usage
#     audio_path = "audio_files/sample_audio.mp4"  # Replace with your audio file path
#     transcript = convert_audio_to_array(audio_path)
#     print(f"Transcript: {transcript}")