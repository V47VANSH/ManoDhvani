import numpy as np
import librosa
from tensorflow.keras.models import load_model

from config import settings

# Load your trained model
def prediction_classification(y, sr):
    """
    Predict emotion from audio data
    Args:
        y: audio data as numpy array
        sr: sample rate
    Returns:
        top_emotion, confidence, emotion_probs
    """
    model = load_model(settings.model_path('ravdess_final_model.h5'))

    # ✅ Update: Emotion labels list must match output shape (8 classes here)
    emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise', 'calm']

    # Feature extraction function (130 timesteps × 120 MFCCs)
    def extract_features(y, sr, max_len=130):
        # Resample to expected sample rate if needed
        if sr != 22050:
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr = 22050
            
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=120)  # 120 features
        if mfccs.shape[1] < max_len:
            pad_width = max_len - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfccs = mfccs[:, :max_len]
        return mfccs.T  # Shape: (130, 120)

    # Extract features and reshape
    features = extract_features(y, sr)
    features = np.expand_dims(features, axis=0)  # Shape: (1, 130, 120)

    # Predict
    predictions = model.predict(features)

    # --- replace prints with JSON output ---
    import json
    preds = predictions[0]
    top_index = np.argmax(preds)
    top_emotion = emotion_labels[top_index].capitalize()
    confidence = float(preds[top_index])
    emotion_probs = {
        label.capitalize(): float(prob)
        for label, prob in zip(emotion_labels, preds)
    }

    result = {
        "top_emotion": top_emotion,
        "confidence": confidence,
        "emotion_probs": emotion_probs
    }

    # print(json.dumps(result, indent=4))
    return result["top_emotion"], result["confidence"], result["emotion_probs"]

# def prediction_classification(file_path):
        
#     model = load_model('ravdess_final_model.h5')

#     # ✅ Update: Emotion labels list must match output shape (8 classes here)
#     emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise', 'calm']

#     # Feature extraction function (130 timesteps × 120 MFCCs)
#     def extract_features(file_path, max_len=130):
#         audio, sr = librosa.load(file_path, sr=22050)
#         mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=120)  # 120 features
#         if mfccs.shape[1] < max_len:
#             pad_width = max_len - mfccs.shape[1]
#             mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
#         else:
#             mfccs = mfccs[:, :max_len]
#         return mfccs.T  # Shape: (130, 120)

#     # Path to your test audio file
#     test_file = file_path  # e.g., 'test.wav'

#     # Extract features and reshape
#     features = extract_features(test_file)
#     features = np.expand_dims(features, axis=0)  # Shape: (1, 130, 120)

#     # Predict
#     predictions = model.predict(features)

#     # --- replace prints with JSON output ---
#     import json
#     preds = predictions[0]
#     top_index = np.argmax(preds)
#     top_emotion = emotion_labels[top_index].capitalize()
#     confidence = float(preds[top_index])
#     emotion_probs = {
#         label.capitalize(): float(prob)
#         for label, prob in zip(emotion_labels, preds)
#     }

#     result = {
#         "top_emotion": top_emotion,
#         "confidence": confidence,
#         "emotion_probs": emotion_probs
#     }

#     # print(json.dumps(result, indent=4))
#     return result["top_emotion"], result["confidence"], result["emotion_probs"]