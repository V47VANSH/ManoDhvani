# test_background.py
import streamlit as st
from background_voices import detect_background_sounds
import io

st.title("Emergency Sound Detection")

uploaded_file = st.file_uploader(
    "Upload emergency call audio", 
    type=["wav", "mp3", "ogg", "flac"]
)

if uploaded_file:
    audio_bytes = uploaded_file.read()
    
    # Display audio player
    st.audio(audio_bytes, format="audio/wav")
    
    # Detect sounds
    with st.spinner("Analyzing for emergency sounds..."):
        sounds = detect_background_sounds(audio_bytes)
    
    # Display results
    if sounds:
        st.subheader("Detected Emergency Sounds")
        for sound in sounds:
            st.write(f"""
            - **{sound['label']}**  
              🕒 {sound['start_time']:.1f}s to {sound['start_time']+sound['duration']:.1f}s  
              🔍 Confidence: {sound['confidence']:.0%}
            """)
        
        # Timeline visualization
        st.subheader("Timeline")
        for sound in sounds:
            start = sound['start_time']
            end = start + sound['duration']
            st.progress(sound['confidence'], 
                        text=f"{start:.1f}s-{end:.1f}s: {sound['label']}")
    else:
        st.info("No emergency sounds detected above confidence threshold")