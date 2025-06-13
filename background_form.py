import tensorflow_hub as hub
import tensorflow as tf
import librosa
import numpy as np
import csv
import os

# Load model once
yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")

# Load label map once
class_map_path = tf.keras.utils.get_file(
    'yamnet_class_map.csv',
    'https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv'
)
class_names = []
with open(class_map_path) as csv_file:
    reader = csv.reader(csv_file)
    next(reader)
    for row in reader:
        class_names.append(row[2])

# Define emergency labels
EMERGENCY_LABELS = {
    "Gunshot, gunfire", "Screaming", "Siren", "Fire alarm", "Alarm",
    "Explosion", "Crying, sobbing", "Emergency vehicle", "Police car (siren)",
    "Glass shatter", "Whistle", "Yell", "Buzzer", "Burst, pop", "Bang"
}

def detect_emergency_audio(audio_path: str, confidence_threshold: float = 0.1):
    """
    Analyze an audio file using YAMNet and print emergency-related events with timestamps.

    Args:
        audio_path (str): Path to audio file (.wav, .mp3, etc.)
        confidence_threshold (float): Minimum score to consider a prediction
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file '{audio_path}' not found.")

    waveform, sr = librosa.load(audio_path, sr=16000)
    frame_len = int(0.96 * sr)
    hop_len = int(0.48 * sr)
    num_frames = (len(waveform) - frame_len) // hop_len + 1

    print(f"\n🔍 Processing {num_frames} frames from '{audio_path}'...\n")

    for i in range(num_frames):
        start = i * hop_len
        end = start + frame_len
        frame = waveform[start:end]

        if len(frame) < frame_len:
            break

        scores, _, _ = yamnet_model(frame)
        scores = scores.numpy().squeeze()
        top_index = np.argmax(scores)
        top_label = class_names[top_index]
        top_score = scores[top_index]

        if top_label in EMERGENCY_LABELS and top_score >= confidence_threshold:
            timestamp = round(start / sr, 2)
            print(f"🚨 [{timestamp:>6}s] {top_label}: {top_score:.2f}")
