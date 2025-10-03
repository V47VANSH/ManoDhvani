"""Streamlit dashboard for analysing a single recording.

Where the API stores reports for a dispatcher queue, this is the inspection
view: it shows the intermediate output of every stage — waveform, per-speaker
transcript and emotion, background events — which is what you want when you are
deciding whether a stage is behaving.

    uv run streamlit run app.py
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import streamlit as st

from manodhvani.dashboard.components.audio_visualiser import visualise_audio
from manodhvani.dashboard.components.background_voices import detect_background_sounds
from manodhvani.dashboard.components.emotion_classifier import classify_emotion
from manodhvani.dashboard.components.log_manager import display_log, save_to_log
from manodhvani.dashboard.components.speaker_diarization import get_speaker_segments
from manodhvani.dashboard.components.urgency_classifier import classify_urgency
from manodhvani.dashboard.components.whisper_transcriber_streamlit import transcribe_audio_file
from manodhvani.utils.audio import slice_audio_ffmpeg
from manodhvani.utils.ffmpeg import ensure_ffmpeg

logger = logging.getLogger(__name__)

UPLOAD_TYPES = ["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus"]


def analyse(tmp_path: str, audio_bytes: bytes) -> dict:
    """Run every stage, letting each one fail without losing the others."""
    results: dict = {"warnings": []}

    with st.spinner("Running speaker diarization..."):
        results["segments"] = _stage(results, "diarization", [], get_speaker_segments, tmp_path)

    with st.spinner("Transcribing (Whisper)..."):
        results["transcript"] = _stage(
            results, "transcription", "", transcribe_audio_file, tmp_path
        )

    with st.spinner("Detecting background sounds..."):
        results["background"] = detect_background_sounds(audio_bytes)

    with st.spinner("Classifying each speaker turn..."):
        results["per_speaker"] = _per_speaker(tmp_path, results["segments"])

    context = {
        "full_transcript": results["transcript"],
        "speaker_segments": results["per_speaker"],
        "background": results["background"],
    }

    with st.spinner("Classifying overall emotion..."):
        emotion, confidence, probabilities = _stage(
            results, "emotion", ("unknown", 0.0, {}), classify_emotion, audio_bytes
        )
    results["emotion"] = emotion
    results["confidence"] = confidence
    results["probabilities"] = probabilities

    with st.spinner("Assessing urgency (LLM)..."):
        category, level, urgency_confidence = _stage(
            results, "urgency", ("other", "moderate", 0.0), classify_urgency, context
        )
    results["category"] = category
    results["urgency"] = level
    results["urgency_confidence"] = urgency_confidence
    return results


def _per_speaker(tmp_path: str, segments: list[dict]) -> list[dict]:
    """Transcribe and classify each diarized turn."""
    out = []
    for segment in segments:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as handle:
            slice_path = Path(handle.name)
        try:
            slice_audio_ffmpeg(tmp_path, str(slice_path), segment["start"], segment["end"])
            text = transcribe_audio_file(str(slice_path))
            emotion, confidence, _ = classify_emotion(slice_path.read_bytes())
        except Exception:
            logger.exception("Could not analyse segment %s", segment)
            text, emotion, confidence = "", "unknown", 0.0
        finally:
            slice_path.unlink(missing_ok=True)

        out.append({**segment, "text": text, "emotion": emotion, "confidence": confidence})
    return out


def _stage(results: dict, name: str, fallback, func, *args):
    try:
        return func(*args)
    except Exception as exc:
        logger.exception("Stage %r failed", name)
        results["warnings"].append(f"{name}: {exc}")
        return fallback


def render(results: dict) -> None:
    if results["warnings"]:
        listed = "\n".join(f"- {warning}" for warning in results["warnings"])
        st.warning(f"Some stages did not complete:\n\n{listed}")

    transcript_tab, speakers_tab, background_tab, urgency_tab = st.tabs(
        ["Transcript", "Speakers", "Background", "Urgency"]
    )

    with transcript_tab:
        st.subheader("Full transcript")
        st.write(results["transcript"] or "_No speech detected._")

    with speakers_tab:
        st.subheader("Speaker-wise analysis")
        if not results["per_speaker"]:
            st.write("No speaker segments were produced.")
        for row in results["per_speaker"]:
            title = f"{row['speaker']}  [{row['start']:.1f}s - {row['end']:.1f}s]"
            with st.expander(title):
                st.write(row["text"] or "_(no speech)_")
                st.info(f"Emotion: **{row['emotion']}** ({row['confidence']:.2f})")

    with background_tab:
        st.subheader("Detected background sounds")
        if results["background"]:
            for event in results["background"]:
                st.write(
                    f"- {event['label']} ({event['confidence']:.2f}) at {event['start_time']:.1f}s"
                )
        else:
            st.write("No significant background events detected.")

    with urgency_tab:
        st.subheader("Urgency assessment")
        left, right = st.columns(2)
        left.metric("Category", results["category"])
        left.metric("Urgency", results["urgency"])
        right.metric("Model confidence (%)", f"{results['urgency_confidence']:.1f}")
        # Read with .get() because the distress heuristic can return a label
        # that is not the argmax of the probability vector.
        probability = results["probabilities"].get(results["emotion"], results["confidence"])
        right.metric(
            "Overall emotion",
            results["emotion"],
            f"{results['confidence']:.2f} (p={probability:.2f})",
        )


def main() -> None:
    st.set_page_config(page_title="Emergency Call Analyzer", layout="wide")
    st.title("Emergency Call Analyzer")
    ensure_ffmpeg()

    with st.sidebar:
        st.header("Upload audio")
        uploaded = st.file_uploader("Choose an audio file", type=UPLOAD_TYPES)
        st.markdown("---")
        st.header("Past logs")
        display_log()

    if not uploaded:
        st.info("Upload an audio file to start the analysis.")
        return

    audio_bytes = uploaded.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = Path(tmp.name)

    try:
        st.audio(audio_bytes)
        visualise_audio(audio_bytes)

        results = analyse(str(tmp_path), audio_bytes)
        render(results)

        save_to_log(
            uploaded.name,
            results["emotion"],
            results["confidence"],
            results["urgency"],
            results["category"],
            results["urgency_confidence"],
            results["transcript"],
        )
    finally:
        # The upload used to be left in the system temp directory on every run.
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
