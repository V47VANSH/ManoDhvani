import tensorflow_hub as hub
import tensorflow as tf
import librosa
import numpy as np
import csv

# ===== Load model & emergency tags =====
yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")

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

EMERGENCY_LABELS = {
    "Gunshot, gunfire", "Screaming", "Siren", "Fire alarm", "Alarm",
    "Explosion", "Crying, sobbing", "Emergency vehicle", "Police car (siren)",
    "Glass shatter", "Whistle", "Yell", "Buzzer", "Burst, pop", "Bang"
}

# ===== Load audio =====
audio_path = "UV_Finalfinal.mp3"  # Change to your file
waveform, sr = librosa.load(audio_path, sr=16000)

# ===== Frame setup (YAMNet default: 0.96s, 0.48s hop) =====
frame_len = int(0.96 * sr)
hop_len = int(0.48 * sr)
num_frames = (len(waveform) - frame_len) // hop_len + 1

print(f"🔍 Processing {num_frames} frames from '{audio_path}'")

# ===== Analyze frame-by-frame =====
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

    # Print only emergency matches
    if top_label in EMERGENCY_LABELS and top_score > 0.1:
        timestamp = round(start / sr, 2)
        print(f"🚨 [{timestamp:>6}s] {top_label}: {top_score:.2f}")
