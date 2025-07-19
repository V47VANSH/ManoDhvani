import numpy as np
import matplotlib.pyplot as plt
import librosa
from tensorflow.keras.models import load_model
from sklearn.preprocessing import OneHotEncoder

from config import settings

# ========== Emotion Classes ==========

emotions = ['angry', 'disgust', 'fearful', 'happy', 'neutral', 'sad']

# ========== Load Trained Model ==========
model = load_model(settings.model_path("ravdess_cremad_focal_bilstm.h5"), compile=False)

# ========== OneHotEncoder for Labels ==========
encoder = OneHotEncoder(sparse_output=False)
encoder.fit(np.array(emotions).reshape(-1, 1))

# ========== Feature Extraction ==========
def extract_features(file_path, max_len=173):
    y, sr = librosa.load(file_path, sr=22050, duration=3, offset=0.5)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    pitch, _ = librosa.piptrack(y=y, sr=sr)
    pitch = np.mean(pitch, axis=0, keepdims=True)

    combined = np.vstack([mfcc, delta, delta2, mel[:40], chroma[:40], pitch[:40]])
    if combined.shape[1] < max_len:
        combined = np.pad(combined, ((0, 0), (0, max_len - combined.shape[1])), mode='constant')
    else:
        combined = combined[:, :max_len]

    return combined.T

# ========== Predict and Plot ==========
def predict_emotion(audio_path):
    print(f"Processing audio file: {audio_path}")
    features = extract_features(audio_path)
    features = np.expand_dims(features, axis=0)

    prediction = model.predict(features)
    predicted_emotion = encoder.inverse_transform(prediction)[0][0]

    print(f"Predicted Emotion: {predicted_emotion}")

    percentages_values = prediction.flatten()
    percentages = {emotion: float(percentage) for emotion, percentage in zip(emotions, percentages_values)}
    # confidence as percentage of the top predicted emotion
    confidence = float(max(percentages_values))
    
    return predicted_emotion, confidence, percentages

# ========== Example Usage ==========
# Replace with your actual audio file path
# audio_file_path = "/kaggle/input/anger11/WhatsApp Ptt 2025-06-11 at 8.25.14 PM.wav"
# predict_emotion(audio_file_path)