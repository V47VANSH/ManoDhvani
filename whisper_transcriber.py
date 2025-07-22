import whisper
from utils.setup_ffmpeg import ensure_ffmpeg
import librosa
import numpy as np
import torch

from config import settings

ensure_ffmpeg()

# Whisper wants 16 kHz mono float32; it resamples internally otherwise.
WHISPER_SAMPLE_RATE = 16000

_model = None


def get_whisper_model():
    """Load the Whisper model once, on first use.

    Loading at import time would cost a few hundred MB and several seconds in
    every process that touches this module, including the Streamlit reruns.
    """
    global _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Whisper '{settings.whisper_model}' on {device}")
        _model = whisper.load_model(settings.whisper_model, device=device)
    return _model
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

def transcribe_audio(y, sr, language=None):
    """
    Transcribe audio from numpy array data with local Whisper.
    Args:
        y: audio data as numpy array
        sr: sample rate
        language: ISO code to force, or None to let Whisper detect it
    Returns:
        transcript text as string
    """
    if y is None or len(y) == 0:
        return ""

    try:
        audio = np.asarray(y, dtype=np.float32)

        # Mix down to mono — Whisper takes a 1-D waveform.
        if audio.ndim > 1:
            audio = audio.mean(axis=0 if audio.shape[0] < audio.shape[1] else 1)

        if sr != WHISPER_SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=WHISPER_SAMPLE_RATE)

        # A diarized segment can be a fraction of a second; Whisper pads to 30 s
        # anyway, but anything below one frame is not worth a forward pass.
        if len(audio) < WHISPER_SAMPLE_RATE // 10:
            return ""

        result = get_whisper_model().transcribe(
            audio,
            language=language,
            fp16=torch.cuda.is_available(),
        )
        return result["text"].strip()

    except Exception as e:
        print(f"Transcription error: {e}")
        return ""
