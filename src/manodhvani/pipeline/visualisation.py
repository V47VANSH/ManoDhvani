"""Render the waveform and spectrogram stored alongside a report."""

from __future__ import annotations

import io

import matplotlib

# Chosen before pyplot is imported: the API renders these on worker threads with
# no display, and the default interactive backend is not thread-safe.
matplotlib.use("Agg")

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from manodhvani.utils.audio import to_mono

FIGSIZE = (10, 3)


def render_waveform(y: np.ndarray, sr: int) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    try:
        librosa.display.waveshow(y, sr=sr, ax=ax)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        return _to_png(fig)
    finally:
        plt.close(fig)


def render_spectrogram(y: np.ndarray, sr: int) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    try:
        spectrogram = librosa.amplitude_to_db(np.abs(librosa.stft(y)))
        image = librosa.display.specshow(
            spectrogram, sr=sr, x_axis="time", y_axis="hz", ax=ax, cmap="magma"
        )
        fig.colorbar(image, ax=ax, format="%+2.0f dB")
        return _to_png(fig)
    finally:
        plt.close(fig)


def visualise_audio(y: np.ndarray, sr: int) -> tuple[io.BytesIO, io.BytesIO]:
    """Return (waveform_png, spectrogram_png) for the whole recording."""
    y = to_mono(y)
    return render_waveform(y, sr), render_spectrogram(y, sr)


def _to_png(fig) -> io.BytesIO:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    buffer.seek(0)
    return buffer
