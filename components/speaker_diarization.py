import json, tempfile, os
from typing import List, Dict
import numpy as np
# Hotfix: NumPy 1.26+ removed `np.NAN`, but pyannote expects it
if not hasattr(np, 'NAN'):
    np.NAN = np.nan

import torch, librosa, soundfile as sf
from pyannote.audio import Pipeline
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
HF_TOKEN = os.getenv("hf_token")          # put HF_TOKEN=xxxx in .env

# one‑time load (cached by Streamlit)
@st.cache_resource
def _load_pipeline():
    pl = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                  use_auth_token=HF_TOKEN)
    pl.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return pl

def get_speaker_segments(audio_path: str,
                         min_dur: float = .2) -> List[Dict]:
    """Returns [{speaker,start,end}]."""
    # resample to 16 kHz mono (required)
    audio, _ = librosa.load(audio_path, sr=16000, mono=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio, 16000)
        tmp_path = tmp.name
    diar = _load_pipeline()(tmp_path)
    os.unlink(tmp_path)

    segs = []
    for t, _, spk in diar.itertracks(yield_label=True):
        if (t.end - t.start) >= min_dur:
            segs.append(
                {"speaker": spk,
                 "start": round(t.start, 2),
                 "end": round(t.end, 2)}
            )
    return segs
