"""
components/background_voices.py
────────────────────────────────
Quick YAMNet inference → top-N background events.

Works with ANY common audio format (wav, mp3, flac, m4a, ogg, …).

Dependencies
------------
tensorflow          >= 2.13
tensorflow_hub      >= 0.15
librosa             >= 0.10   (uses ffmpeg under the hood)
streamlit           >= 1.30
"""

from __future__ import annotations

import os, tempfile
from pathlib import Path
from typing import List, Dict

import numpy as np
import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import librosa

# ────────────────────────────────────────────────────────────
#  YAMNet model + class map
# ────────────────────────────────────────────────────────────
_YAM_URL   = "https://tfhub.dev/google/yamnet/1"
_LABEL_URL = ("https://raw.githubusercontent.com/audeering/audonnx/main/"
              "resources/yamnet/labels.txt")

@st.cache_resource(show_spinner="Loading YAMNet …")
def _load_yamnet():
    return hub.load(_YAM_URL)

@st.cache_resource
def _load_labels() -> List[str]:
    here = Path(__file__).resolve().parent
    label_file = here / "yamnet_label_list.txt"
    if not label_file.exists():
        import requests, textwrap
        txt = requests.get(_LABEL_URL, timeout=15).text
        label_file.write_text(textwrap.dedent(txt).strip(), encoding="utf-8")
    return [l.strip() for l in label_file.read_text("utf-8").splitlines()]

# ────────────────────────────────────────────────────────────
#  Public helper
# ────────────────────────────────────────────────────────────
def detect_background_sounds(audio_bytes: bytes,
                             threshold: float = 0.30,
                             top_k: int = 5) -> List[Dict]:
    """
    Returns up to `top_k` background events:
    [{'label': str, 'confidence': float}, …]
    """

    # --- Decode ANY audio to 16 kHz mono float32 ---------------------------
    with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    waveform, sr = librosa.load(tmp_path, sr=16000, mono=True)
    os.unlink(tmp_path)                       # cleanup temp file
    waveform = waveform.astype(np.float32)

    # --- Forward through YAMNet -------------------------------------------
    yamnet  = _load_yamnet()
    scores, _, _ = yamnet(waveform)
    mean_scores = tf.reduce_mean(scores, axis=0).numpy()

    labels = _load_labels()

    events = [
        {"label": labels[i], "confidence": float(c)}
        for i, c in enumerate(mean_scores) if c >= threshold
    ]

    # sort & return top-k
    return sorted(events, key=lambda d: d["confidence"], reverse=True)[:top_k]
