import numpy as np

# Hotfix for broken np.NAN in pyannote on Python 3.12
if not hasattr(np, 'NAN'):
    np.NAN = np.nan

from dotenv import load_dotenv
from pyannote.audio import Pipeline
import os, sys, json, torch
import librosa
import soundfile as sf
import tempfile

load_dotenv()  # Load environment variables from .env file

def run_diarization(audio_path: str, min_duration: float = 0.2, save_to_file: bool = True):
    """
    Runs speaker diarization on the given audio file and returns speaker segments.

    Args:
        audio_path (str): Path to the audio file.
        min_duration (float): Minimum segment duration (in seconds) to include.
        save_to_file (bool): Whether to save the result to diarization_output.json.

    Returns:
        list: List of speaker segments as dictionaries.
    """

    hf_token = os.getenv("HF_TOKEN")  # Ensure your .env file has HF_TOKEN=
    if not hf_token:
        raise RuntimeError("HF_TOKEN env‑var not set. Set it in your .env file or pass it directly.")

    # Load pipeline and send to CUDA if available
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not download model. Did you accept access on the model page?\n{e}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(device)

    # Preprocess audio to fix tensor size issues
    try:
        # Load audio with librosa and resample to 16kHz (expected by pyannote)
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        # Ensure minimum length (avoid very short audio causing issues)
        min_samples = 16000  # 1 second at 16kHz
        if len(audio) < min_samples:
            audio = np.pad(audio, (0, min_samples - len(audio)), mode='constant')
        
        # Save preprocessed audio to temporary file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            sf.write(tmp_file.name, audio, 16000)
            processed_audio_path = tmp_file.name
            
    except Exception as e:
        raise RuntimeError(f"Error preprocessing audio: {e}")

    print(f"Processing {audio_path} on {device} …")
    
    try:
        diar = pipeline(processed_audio_path)
    except Exception as e:
        raise RuntimeError(f"Error during diarization: {e}")
    finally:
        # Clean up temporary file
        if 'processed_audio_path' in locals():
            os.unlink(processed_audio_path)

    segments = []
    for t, _, spk in diar.itertracks(yield_label=True):
        duration = t.end - t.start
        if duration >= min_duration:
            segments.append({
                "speaker": spk,
                "start": round(t.start, 2),
                "end": round(t.end, 2)
            })

    if save_to_file:
        with open("diarization_output.json", "w") as f:
            json.dump(segments, f, indent=2)

    return segments


# Optional CLI usage for testing
if __name__ == "__main__":
    audio_path = sys.argv[1] if len(sys.argv) > 1 else "audio_files/vansh_ishita_me.opus"
    results = run_diarization(audio_path)
    print(json.dumps(results, indent=2))
