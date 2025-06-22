"""
components/background_voices.py
────────────────────────────────
Real‑time background‑sound detection via Google YAMNet.

• Works with any common audio format (wav, mp3, flac, m4a, ogg, …).
• Returns top‑k events with confidence scores.
• Uses *max* aggregation by default so short, loud events (sirens, gunshots)
  are not averaged away.
• Lower default threshold (0.15) tuned on real AudioSet scores.
• Compatible with the Streamlit *app.py* dashboard.

Dependencies
------------
TensorFlow ≥ 2.13, tensorflow‑hub ≥ 0.15, librosa ≥ 0.10 (needs ffmpeg),
streamlit ≥ 1.30.
"""

from __future__ import annotations

import os
import tempfile
import textwrap
from pathlib import Path
from typing import List, Dict, Literal

import numpy as np
import requests
import tensorflow as tf
import tensorflow_hub as hub
import librosa
import streamlit as st

# ────────────────────────────────────────────────────────────
#  Constants & helpers
# ────────────────────────────────────────────────────────────
_YAM_URL   = "https://tfhub.dev/google/yamnet/1"
_LABEL_TXT = "https://raw.githubusercontent.com/audeering/audonnx/main/resources/yamnet/labels.txt"
_LABEL_CSV = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"

@st.cache_resource(show_spinner="🔊 Loading YAMNet model …")
def _load_yamnet():
    return hub.load(_YAM_URL)

@st.cache_resource(show_spinner="📁 Loading YAMNet label map …")
def _load_labels() -> List[str]:
    """Return list of 521 AudioSet labels (cached locally)."""
    here = Path(__file__).resolve().parent
    fn   = here / "yamnet_label_list.txt"

    if not fn.exists():
        try:
            txt = requests.get(_LABEL_TXT, timeout=10).text
        except Exception:
            csv = requests.get(_LABEL_CSV, timeout=10).text
            lines = csv.strip().splitlines()[1:]
            txt = "\n".join([ln.split(",")[2] for ln in lines])
        fn.write_text(textwrap.dedent(txt).strip(), encoding="utf-8")

    return [l.strip() for l in fn.read_text("utf-8").splitlines()]

# ────────────────────────────────────────────────────────────
#  Core function
# ────────────────────────────────────────────────────────────

def detect_background_sounds(
    audio_bytes: bytes,
    *,
    threshold: float = 0.15,
    top_k: int = 5,
    aggregation: Literal["max", "mean", "median"] = "max",
    whitelist: List[str] | None = None,
) -> List[Dict]:
    """Return a list[{label, confidence}] of salient background events.

    Parameters
    ----------
    audio_bytes : raw audio file contents.
    threshold   : drop events whose confidence < threshold *after* aggregation.
    top_k       : keep at most this many events.
    aggregation : statistic over frame‑scores ("max" | "mean" | "median").
    whitelist   : if provided, only events whose label is in this list survive.
    """
    # 1. decode to 16‑kHz mono
    with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    waveform, _ = librosa.load(tmp_path, sr=16000, mono=True)
    os.unlink(tmp_path)
    waveform = waveform.astype(np.float32)

    # 2. inference
    yam = _load_yamnet()
    frame_scores, _, _ = yam(waveform)  # shape (frames, 521)
    fs = frame_scores.numpy()

    # 3. aggregate
    if aggregation == "max":
        agg = fs.max(axis=0)
    elif aggregation == "median":
        agg = np.median(fs, axis=0)
    else:
        agg = fs.mean(axis=0)

    labels = _load_labels()

    # 4. rank & filter
    best_idx = agg.argsort()[-top_k:][::-1]  # top‑k indices high→low
    events: List[Dict] = []
    for idx in best_idx:
        if idx >= len(labels):
            continue
        conf = float(agg[idx])
        if conf < threshold:
            continue
        label = labels[idx].strip()
        if not label or label.lower() == "unknown" or label.startswith("404"):
            continue  # Skip garbage labels

        llo = label.lower()
        if "siren" in llo:
            label = "Siren"
        elif "baby cry" in llo:
            label = "Baby Crying"

        events.append({"label": label, "confidence": conf})

    if whitelist is not None:
        events = [e for e in events if e["label"] in whitelist]

    return events

# ────────────────────────────────────────────────────────────
#  Emergency‑preset wrapper
# ────────────────────────────────────────────────────────────
EMERGENCY_EVENTS = {
    "Gunshot, gunfire", "Explosion", "Scream", "Baby Crying", "Siren",
    "Ambulance (siren)", "Police car (siren)", "Fire engine, fire truck (siren)",
}

def detect_emergency_background_sounds(audio_bytes: bytes, **kw) -> List[Dict]:
    return detect_background_sounds(audio_bytes, whitelist=list(EMERGENCY_EVENTS), **kw)
