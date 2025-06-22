import tempfile
import numpy as np
import librosa
import soundfile as sf
from tensorflow.keras.models import load_model

def classify_emotion(audio_bytes: bytes, filename: str | None = None):
    model = load_model('ravdess_final_model.h5')
    emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise', 'calm']

    def extract_features(y, sr, max_len=130):
        if sr != 22050:
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr = 22050
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=120)
        if mfccs.shape[1] < max_len:
            mfccs = np.pad(mfccs, ((0, 0), (0, max_len - mfccs.shape[1])), mode='constant')
        else:
            mfccs = mfccs[:, :max_len]
        return mfccs.T

    # 🔽 Fix: Save to temp file and load via librosa
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    y, sr = librosa.load(tmp_path, sr=None)
    features = extract_features(y, sr)
    features = np.expand_dims(features, axis=0)

    preds = model.predict(features)[0]
    top_index = np.argmax(preds)
    top_emotion = emotion_labels[top_index].capitalize()
    confidence = float(preds[top_index])
    emotion_probs = {label.capitalize(): float(prob) for label, prob in zip(emotion_labels, preds)}

    return top_emotion, confidence, emotion_probs
