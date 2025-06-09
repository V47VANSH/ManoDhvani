import streamlit as st
from components.audio_input import audio_input_section
from whisper_transcriber import transcribe_audio
from components.emotion_classifier import classify_emotion
from components.urgency_classifier import classify_urgency
from NLP.nlp_analysis import calculate_urgency
from components.log_manager import display_log, save_to_log
import tempfile
from utils.setup_ffmpeg import ensure_ffmpeg
import os

ensure_ffmpeg()

def main():
    st.set_page_config(page_title="Emergency Call Analyzer", layout="wide")
    st.title("🚨 Emergency Call Analyzer")

    st.sidebar.header("Upload or Record Audio")

    if st.checkbox("Show Debug Info"):
        st.write("**Session State:**")
        st.json(dict(st.session_state))

    audio_file, audio_bytes = audio_input_section()

    if audio_bytes:
        st.success("🎵 Audio received! Processing...")

        status_placeholder = st.empty()
        status_placeholder.info("Processing audio...")

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_bytes)
                temp_audio_path = tmp_file.name

            filename = audio_file if isinstance(audio_file, str) else (
                audio_file.name if audio_file is not None else "recorded_audio"
            )

            with st.spinner('Processing audio...'):
                transcripted_text = transcribe_audio(temp_audio_path)
                emotion, confidence, emotion_probs = classify_emotion(audio_bytes, filename=filename)

                st.subheader("🤖 Emotion Detected:")
                st.write(f"**{emotion}** ({confidence:.2f} confidence)")
                st.bar_chart(emotion_probs)

                st.subheader("📄 Transcript")
                st.text(transcripted_text)

                st.subheader("⚡ Emergency Insights")
                category = classify_urgency(transcripted_text)
                st.write(f"**Emergency Category:** {category}")
                percentage, urgency_level = calculate_urgency(transcripted_text)
                st.write(f"🚨 Urgency Level: {urgency_level} ({percentage:.2f}%)")

                save_to_log(
                    filename,
                    emotion, confidence,
                    urgency_level, category, percentage,
                    transcripted_text
                )

            os.unlink(temp_audio_path)
            status_placeholder.empty()
            st.success("✅ Processing completed!")

        except Exception as e:
            st.error(f"❌ Error processing audio: {str(e)}")
            status_placeholder.empty()

    else:
        st.info("Either upload or record audio to proceed.")

    st.sidebar.markdown("---")
    st.sidebar.header("📃 Past Logs")
    display_log()

if __name__ == "__main__":
    main()
